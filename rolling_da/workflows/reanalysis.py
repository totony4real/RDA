from functools import partial

import torch
import polars

from rolling_da.assimilation import (
    atomic_torch_save,
    check_retired_groups,
    ensemble_latent_diagnostics,
    latent_truth,
    load_config,
    parameter,
)
from rolling_da.cobalt import InvalidWorkflow, TaskContext, TaskSpec
from rolling_da.reanalysis import reanalysis
from rolling_da.utils import RUN_DIR, experiment_alt_id_to_dict
from rolling_da.workflows.decode_trajectory import task as decode_trajectory_task


def run(context: TaskContext, *, member_id: int) -> None:
    context.require_gpus('Reanalysis')

    reanalysis(
        context,
        accelerator=context.accelerator,
        devices=context.devices,
        num_nodes=context.num_nodes,
        member_id=member_id,
    )


def add_arguments(parser) -> None:
    parser.add_argument(
        '--decode-reanalysis-trajectory',
        action='store_true',
        help='Decode reanalyses and compute physical-space diagnostics',
    )


def build(experiment, decode_reanalysis_trajectory=False, **kwargs) -> TaskSpec:
    try:
        experiment_parameters = experiment_alt_id_to_dict(experiment.alt_id)
        check_retired_groups(experiment_parameters)
        ensemble_size = parameter(experiment_parameters, 'denoiser_inference', 'ensemble_size', int)
    except ValueError as exc:
        raise InvalidWorkflow(
            'Reanalysis requires denoiser_inference->ensemble_size.',
        ) from exc
    if ensemble_size < 1:
        raise InvalidWorkflow('denoiser_inference->ensemble_size must be at least 1')

    member_sample_tasks = []
    for member_id in range(ensemble_size):
        name = f'reanalysis_{member_id}'
        member_sample_tasks.append(TaskSpec(
            name=name,
            function=partial(run, member_id=member_id),
            skip=(RUN_DIR/experiment.alt_id/name/'trajectories.pt').is_file(),
        ))
    sink = TaskSpec(
        name='reanalysis',
        function=reanalysis_aggregation,
        dependencies=tuple(member_sample_tasks),
        skip=(RUN_DIR/experiment.alt_id/'reanalysis'/'trajectories.pt').is_file(),
    )
    if decode_reanalysis_trajectory:
        sink = decode_trajectory_task(sink)
    return sink


def reanalysis_aggregation(context: TaskContext):
    dependency_dirs = sorted(context.dependency_dirs.values())
    members = [
        torch.load(output_dir/'trajectories.pt', map_location='cpu', weights_only=True)
        for output_dir in dependency_dirs
    ]
    member_ids = torch.cat([member['member_ids'] for member in members])
    order = member_ids.argsort()
    member_ids = member_ids[order]
    if not torch.equal(member_ids, torch.arange(len(member_ids))):
        raise RuntimeError(f'Reanalysis members are not each present once: {member_ids.tolist()}')
    trajectories = torch.cat([member['analyses'] for member in members])[order]
    # Every member shares timestamps and masks (Invariant 2); link the first member's.
    context.output_dir.mkdir(parents=True, exist_ok=True)
    for artifact_name in ('station_mask.pt', 'satellite_mask.pt', 'timestamps.pt'):
        artifact_path = context.output_dir/artifact_name
        source = dependency_dirs[0]/artifact_name
        if artifact_path.is_symlink() or artifact_path.exists():
            artifact_path.unlink()
        if source.exists():
            artifact_path.symlink_to(source, target_is_directory=False)

    to_group_by = ['datetime', 'step', 'time_index']
    member_metrics = {
    }
    runtime_metrics = ['sampling_time_s']
    columns_present = polars.scan_csv(dependency_dirs[0]/'metrics.csv').collect_schema().names()
    metrics = (
        polars.scan_csv([output_dir/'metrics.csv' for output_dir in dependency_dirs], include_file_paths='file_path')
        .group_by(to_group_by)
        .agg(
            *[polars.mean(c).alias(cr) for c, cr in member_metrics.items() if c in columns_present],
            *[f(c).alias(f'{c}_{f.__name__}') for f in (polars.min, polars.mean, polars.max) for c in runtime_metrics if c in columns_present],
        )
        .sort('time_index')
        .collect()
    )
    # Score the ensemble against the latent truth, reloaded as the members read it.
    truth, truth_dates = latent_truth(
        load_config(context.experiment.alt_id, 'Reanalysis'), trajectories.shape[1],
    )
    timestamps = torch.load(dependency_dirs[0]/'timestamps.pt', map_location='cpu', weights_only=True)
    if not torch.equal(truth_dates, timestamps.to(truth_dates)):
        raise RuntimeError('Reloaded latent truth dates differ from the reanalysis timestamps')
    truth = truth.to(trajectories.dtype)
    ensemble_scores = polars.DataFrame([
        {'time_index': frame_index, **ensemble_latent_diagnostics(trajectories[:, frame_index], truth[frame_index])}
        for frame_index in range(len(truth))
    ]).cast({'time_index': metrics.schema['time_index']})
    metrics = metrics.join(ensemble_scores, on='time_index', how='left')
    metrics.write_csv(context.output_dir/'metrics.csv')
    # Written last: its presence marks the aggregation complete.
    atomic_torch_save(
        {'member_ids': member_ids, 'analyses': trajectories},
        context.output_dir/'trajectories.pt',
    )

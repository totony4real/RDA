"""Tune the soft mask on the validation split.

``kriging_<k>`` (one per start date in ``soft_mask_tuning->tuning_first_datetimes``)
scores every kriging candidate; ``kriging`` chooses one and writes ``kriging.json``;
``sigma_<k>`` scores every mask width with that kriging; the sink,
``soft_mask_tuning``, ranks the widths and writes ``result.json``. Per-date tasks
run on one GPU each (the scheduler's ``--gpus-per-task 1`` keeps the others free for
other dates) and resume from their checkpoints.
"""
from functools import partial

from rolling_da import soft_mask_tuning
from rolling_da.cobalt import InvalidWorkflow, TaskContext, TaskSpec
from rolling_da.utils import RUN_DIR, experiment_alt_id_to_dict


def run_kriging(context: TaskContext, *, first_datetime) -> None:
    # Observation noise depends on the device; validation runs draw it on a GPU.
    context.require_gpus('Soft-mask tuning stage 1 (observations as validation runs draw them)')
    soft_mask_tuning.kriging_task(context, first_datetime)


def run_sigma(context: TaskContext, *, first_datetime) -> None:
    context.require_gpus('Soft-mask tuning stage 2 (the autoencoder)')
    soft_mask_tuning.sigma_task(context, first_datetime)


def build(experiment, **kwargs) -> TaskSpec:
    try:
        tuning = soft_mask_tuning.check_experiment(experiment_alt_id_to_dict(experiment.alt_id))
    except ValueError as exc:
        raise InvalidWorkflow(str(exc)) from exc
    run_dir = RUN_DIR/experiment.alt_id
    kriging_tasks = tuple(
        TaskSpec(
            name=f'kriging_{index}',
            function=partial(run_kriging, first_datetime=first_datetime),
            skip=(run_dir/f'kriging_{index}'/soft_mask_tuning.KRIGING_SCORES).is_file(),
        )
        for index, first_datetime in enumerate(tuning.first_datetimes)
    )
    kriging = TaskSpec(
        name='kriging',
        function=soft_mask_tuning.kriging_sink,
        dependencies=kriging_tasks,
        skip=(run_dir/'kriging'/soft_mask_tuning.KRIGING_RESULT).is_file(),
    )
    sigma_tasks = tuple(
        TaskSpec(
            name=f'sigma_{index}',
            function=partial(run_sigma, first_datetime=first_datetime),
            dependencies=(kriging,),
            skip=(run_dir/f'sigma_{index}'/soft_mask_tuning.SIGMA_SCORES).is_file(),
        )
        for index, first_datetime in enumerate(tuning.first_datetimes)
    )
    return TaskSpec(
        name='soft_mask_tuning',
        function=soft_mask_tuning.sigma_sink,
        dependencies=(*sigma_tasks, kriging),
        skip=(run_dir/'soft_mask_tuning'/soft_mask_tuning.RESULT).is_file(),
    )

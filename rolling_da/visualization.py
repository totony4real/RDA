import csv
import datetime
import math
from pathlib import Path
import json
import pickle

from django.conf import settings
import numpy as np
import polars as pl
import torch
import xarray as xr

from rolling_da.prob_path import configure_prob_path
from rolling_da.utils import RUN_DIR, experiment_alt_id_to_dict
import rolling_da.utils
from rolling_da.cobalt import (
    InvalidWorkflow,
    TASK_NAME_PATTERN,
    WORKFLOW_MANIFEST_FILENAME,
    parse_workflow_manifest,
)


MAX_METRIC_POINTS = 1500


class ArtifactError(Exception):
    pass


def experiment_dir(experiment):
     run_dir = Path(getattr(settings, 'ROLLING_DA_RUN_DIR', RUN_DIR))
     return run_dir/experiment.alt_id


def task_dir(experiment, task_name):
    if not isinstance(task_name, str) or not TASK_NAME_PATTERN.fullmatch(task_name):
        raise ArtifactError(f'Invalid workflow task name: {task_name!r}.')
    return experiment_dir(experiment)/task_name


def train_dir(experiment):
    return task_dir(experiment, 'train')


def load_workflow_manifest(experiment):
    path = experiment_dir(experiment)/WORKFLOW_MANIFEST_FILENAME
    try:
        data = json.loads(path.read_text())
        return parse_workflow_manifest(data, expected_alt_id=experiment.alt_id)
    except FileNotFoundError as exc:
        raise ArtifactError(
            'The workflow manifest does not exist. Resubmit the experiment to create it.'
        ) from exc
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, InvalidWorkflow) as exc:
        raise ArtifactError(f'Could not load the workflow manifest: {exc}') from exc


def artifact_signature(path):
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat.st_mtime_ns, stat.st_size


def _downsample(points, limit=MAX_METRIC_POINTS):
    if len(points) <= limit:
        return points
    indices = np.linspace(0, len(points) - 1, limit, dtype=int)
    return [points[index] for index in indices]


def load_metrics(path):
    if not path.exists():
        return {'training': [], 'validation': []}

    series = {}
    try:
        with path.open(newline='') as metrics_file:
            for row in csv.DictReader(metrics_file):
                try:
                    step = int(float(row.get('step', '')))
                except (TypeError, ValueError):
                    continue
                try:
                    epoch = float(row.get('epoch', ''))
                except (TypeError, ValueError):
                    epoch = None
                if epoch is not None and not math.isfinite(epoch):
                    epoch = None
                for name, value in row.items():
                    if name in {'step', 'epoch'} or value in {None, ''}:
                        continue
                    try:
                        numeric_value = float(value)
                    except ValueError:
                        continue
                    if math.isfinite(numeric_value):
                        series.setdefault(name, []).append([step, epoch, numeric_value])
    except (OSError, csv.Error) as exc:
        raise ArtifactError(f'Could not read metrics: {exc}') from exc

    result = {'training': [], 'validation': []}
    for name, points in series.items():
        phase = 'validation' if name.startswith('val_') else 'training'
        result[phase].append({'name': name, 'points': _downsample(points)})
    for values in result.values():
        values.sort(key=lambda item: (item['name'] != 'loss', item['name']))
    return result


def load_learning_rate_finder(path):
    if not path.exists():
        raise ArtifactError('The learning rate finder results have not been written yet.')

    try:
        results = pl.read_csv(path)
        missing_columns = {'learning_rate', 'loss'} - set(results.columns)
        if missing_columns:
            raise ArtifactError(
                'The learning rate finder results are missing columns: '
                f'{", ".join(sorted(missing_columns))}.'
            )
        results = (
            results
            .select(
                pl.col('learning_rate').cast(pl.Float64),
                pl.col('loss').cast(pl.Float64),
            )
            .filter(
                pl.col('learning_rate').is_finite()
                & (pl.col('learning_rate') > 0)
                & pl.col('loss').is_finite()
            )
        )
    except ArtifactError:
        raise
    except (OSError, pl.exceptions.PolarsError) as exc:
        raise ArtifactError(
            f'Could not read the learning rate finder results: {exc}'
        ) from exc

    if results.is_empty():
        raise ArtifactError(
            'The learning rate finder results contain no finite positive learning rates and losses.'
        )
    return results.to_dict(as_series=False)


def _load_training_loss_sample(path):
    if not path.exists():
        raise ArtifactError('The training loss sample has not been written yet.')
    job_script = path.parent/'job.sh'
    if (
        job_script.exists()
        and artifact_signature(path)[0] <= artifact_signature(job_script)[0]
    ):
        raise ArtifactError('The current training run has not written a training loss sample yet.')
    try:
        artifact = torch.load(path, map_location='cpu', weights_only=True)
    except (OSError, RuntimeError, EOFError, pickle.UnpicklingError) as exc:
        raise ArtifactError(f'Could not read the training loss sample: {exc}') from exc

    try:
        x = artifact['x']
        xt = artifact['xt']
        xhat = artifact['xhat']
        t = artifact['t']
        t_global = artifact['t_global']
    except (KeyError, TypeError) as exc:
        raise ArtifactError(
            'The training loss sample is missing x, xt, xhat, t, or t_global.'
        ) from exc
    dates = artifact.get('datetime')
    tensors = (x, xt, xhat, t, t_global)
    if not all(isinstance(value, torch.Tensor) for value in tensors):
        raise ArtifactError('The training loss sample contains a non-tensor value.')
    if dates is not None and not isinstance(dates, torch.Tensor):
        raise ArtifactError('The training loss sample contains a non-tensor datetime value.')
    if x.ndim != 5 or x.shape[0] != 1:
        raise ArtifactError(f'Unexpected training sample shape: {tuple(x.shape)}.')
    if xt.shape != x.shape or xhat.shape != x.shape:
        raise ArtifactError(
            f'x, xt, and xhat shapes do not match: '
            f'{tuple(x.shape)}, {tuple(xt.shape)}, {tuple(xhat.shape)}.'
        )
    if t.shape != x.shape[:2]:
        raise ArtifactError(f'Unexpected t shape: {tuple(t.shape)}.')
    if t_global.shape != x.shape[:1]:
        raise ArtifactError(f'Unexpected t_global shape: {tuple(t_global.shape)}.')
    if dates is not None and (
        dates.ndim != 3
        or dates.shape[:2] != x.shape[:2]
        or dates.shape[2] != 4
    ):
        raise ArtifactError(f'Unexpected training sample datetime shape: {tuple(dates.shape)}.')
    if not all(torch.isfinite(value).all() for value in (x, xt, xhat, t, t_global)):
        raise ArtifactError('The training loss sample contains non-finite values.')
    sample = {
        'x': x[0].float(),
        'xt': xt[0].float(),
        'xhat': xhat[0].float(),
        't': t[0].float(),
        't_global': float(t_global[0]),
    }
    if dates is not None:
        sample['datetime'] = dates[0].to(torch.int64)
    return sample


def inference_workflow(experiment):
    workflow = load_workflow_manifest(experiment).workflow
    if workflow not in {'filter', 'reanalysis'}:
        raise ArtifactError(
            f'Experiment {experiment.alt_id} uses unsupported workflow {workflow!r}.'
        )
    return workflow


def _load_inference_trajectory(experiment):
    workflow = inference_workflow(experiment)
    directory = task_dir(experiment, workflow)
    trajectory_path = directory/'trajectories.pt'
    timestamp_path = directory/'timestamps.pt'
    if not trajectory_path.exists() or not timestamp_path.exists():
        raise ArtifactError(
            f'Experiment {experiment.alt_id} has not written trajectory artifacts yet.'
        )
    job_script = directory/'job.sh'
    if job_script.exists() and any(
        artifact_signature(path)[0] <= artifact_signature(job_script)[0]
        for path in (trajectory_path, timestamp_path)
    ):
        raise ArtifactError(
            f'Experiment {experiment.alt_id} has not written current trajectory artifacts yet.'
        )

    try:
        artifact = torch.load(
            trajectory_path, map_location='cpu', weights_only=True
        )
        member_ids = artifact['member_ids']
        trajectories = artifact['analyses']
        timestamps = torch.load(
            timestamp_path, map_location='cpu', weights_only=True
        )
    except (KeyError, TypeError) as exc:
        raise ArtifactError(
            f'Experiment {experiment.alt_id} trajectory artifact has an invalid schema.'
        ) from exc
    except (OSError, RuntimeError, EOFError, pickle.UnpicklingError) as exc:
        raise ArtifactError(
            f'Could not read experiment {experiment.alt_id} trajectories: {exc}'
        ) from exc

    if not all(
        isinstance(value, torch.Tensor)
        for value in (member_ids, trajectories, timestamps)
    ):
        raise ArtifactError(
            f'Experiment {experiment.alt_id} trajectory artifact contains a non-tensor value.'
        )
    if trajectories.ndim != 5 or any(size < 1 for size in trajectories.shape):
        raise ArtifactError(
            f'Unexpected trajectory shape for {experiment.alt_id}: '
            f'{tuple(trajectories.shape)}.'
        )
    if member_ids.ndim != 1 or member_ids.shape[0] != trajectories.shape[0]:
        raise ArtifactError(
            f'Experiment {experiment.alt_id} member IDs do not match its trajectories.'
        )
    integer_dtypes = {
        torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64,
    }
    if member_ids.dtype not in integer_dtypes or (member_ids < 0).any():
        raise ArtifactError(
            f'Experiment {experiment.alt_id} member IDs must be nonnegative integers.'
        )
    if len(torch.unique(member_ids)) != len(member_ids):
        raise ArtifactError(
            f'Experiment {experiment.alt_id} contains duplicate member IDs.'
        )
    if timestamps.ndim != 2 or timestamps.shape != (trajectories.shape[1], 4):
        raise ArtifactError(
            f'Experiment {experiment.alt_id} timestamps do not match its trajectories.'
        )
    if timestamps.dtype not in integer_dtypes:
        raise ArtifactError(
            f'Experiment {experiment.alt_id} timestamps must be integers.'
        )
    if not torch.isfinite(trajectories).all():
        raise ArtifactError(
            f'Experiment {experiment.alt_id} trajectories contain non-finite values.'
        )
    try:
        parsed_timestamps = [
            datetime.datetime(*values, tzinfo=datetime.UTC)
            for values in timestamps.tolist()
        ]
    except (TypeError, ValueError) as exc:
        raise ArtifactError(
            f'Experiment {experiment.alt_id} contains an invalid timestamp.'
        ) from exc
    if any(
        later <= earlier
        for earlier, later in zip(parsed_timestamps, parsed_timestamps[1:])
    ):
        raise ArtifactError(
            f'Experiment {experiment.alt_id} timestamps must be strictly increasing.'
        )
    return {
        'workflow': workflow,
        'member_ids': member_ids.to(torch.int64),
        'trajectories': trajectories.float(),
        'timestamps': timestamps.to(torch.int64),
        'parsed_timestamps': parsed_timestamps,
    }


def _inference_source(experiment, workflow):
    try:
        parameters = experiment_alt_id_to_dict(experiment.alt_id)
        denoiser_parameters = experiment_alt_id_to_dict(
            parameters['denoiser_checkpoint']['training_experiment_alt_id']
        )
        dataset_parameters = denoiser_parameters['dataset_window']
        autoencoder_parameters = experiment_alt_id_to_dict(
            parameters['autoencoder_checkpoint']['training_experiment_alt_id']
        )
        latent_noise_level = float(autoencoder_parameters['autoencoder']['autoencoder_latent_noise_level'])
        frame_count = int(dataset_parameters['frame_count'])
        rolling_frames = denoiser_parameters.get('rolling_diffusion_frames')
        clean_frame_count = (
            int(rolling_frames['clean_frame_frac'] * frame_count)
            if rolling_frames is not None
            else 0
        )
        source_paths = {
            k: rolling_da.utils.saved_dataset_file_path(parameters['dataset_sources'][f'{k}_dataset_alt_id'])
            for k in ('latent_era5', 'latent_statistics')
        }
    except (KeyError, TypeError, ValueError) as exc:
        raise ArtifactError(
            f'Experiment {experiment.alt_id} has incomplete inference source parameters.'
        ) from exc
    return {
        'latent_path': source_paths['latent_era5'],
        'statistics_path': source_paths['latent_statistics'],
        'latent_noise_level': latent_noise_level,
        'frame_count': frame_count,
        'clean_frame_count': clean_frame_count,
    }


def _load_latent_ground_truth(source, timestamps, expected_shape):
    latent_path = source['latent_path']
    statistics_path = source['statistics_path']
    try:
        statistics = pl.read_csv(statistics_path)
        mean = statistics['mean'].to_numpy().astype(np.float32)
        latent_std = statistics['std'].to_numpy().astype(np.float32)
        effective_std = np.sqrt(
            latent_std**2 + source['latent_noise_level']**2
        )
        with xr.open_dataset(
            latent_path, engine='h5netcdf', phony_dims='sort'
        ) as dataset:
            dates = np.asarray(dataset['dates'].values)
            latent = dataset['latents']
            indices = []
            for timestamp in timestamps.tolist():
                matches = np.nonzero((dates == timestamp).all(axis=1))[0]
                if len(matches) != 1:
                    raise ArtifactError(
                        f'Expected one latent ground-truth frame at {timestamp}, '
                        f'found {len(matches)}.'
                    )
                indices.append(matches.item())
            values = np.asarray(
                latent.isel({latent.dims[0]: indices}).values,
                dtype=np.float32,
            )
    except ArtifactError:
        raise
    except (
        OSError,
        KeyError,
        ValueError,
        IndexError,
        pl.exceptions.PolarsError,
    ) as exc:
        raise ArtifactError(f'Could not read latent ground truth: {exc}') from exc

    expected_flat_shape = (
        len(timestamps), expected_shape[0] * expected_shape[1], expected_shape[2]
    )
    if values.shape != expected_flat_shape:
        raise ArtifactError(
            f'Latent ground-truth shape {values.shape} does not match trajectories.'
        )
    if mean.shape != (expected_shape[2],) or latent_std.shape != mean.shape:
        raise ArtifactError('Latent statistics do not match trajectory channels.')
    if (
        not np.isfinite(mean).all()
        or not np.isfinite(effective_std).all()
        or (effective_std <= 0).any()
    ):
        raise ArtifactError('Latent statistics contain invalid values.')
    normalized = (values - mean) / effective_std
    if not np.isfinite(normalized).all():
        raise ArtifactError('Normalized latent ground truth contains non-finite values.')
    return normalized.reshape(len(timestamps), *expected_shape)


def _robust_limits(values):
    values = values[np.isfinite(values)]
    if not values.size:
        return -1.0, 1.0, -1.0, 1.0
    full_min = float(values.min())
    full_max = float(values.max())
    low, high = (float(value) for value in np.percentile(values, [2, 98]))
    if low == high:
        padding = max(abs(low) * 0.01, 1e-6)
        low -= padding
        high += padding
        full_min = low
        full_max = high
    return low, high, full_min, full_max


def _symmetric_extent(values):
    magnitude = np.abs(values[np.isfinite(values)])
    if not magnitude.size:
        return 1.0, 1.0
    extent = float(np.percentile(magnitude, 98))
    ceiling = float(magnitude.max())
    if extent == 0:
        extent = 1e-6
    return extent, max(ceiling, extent)


def _frame_statistics(prediction, target):
    error = prediction - target
    rmse = float(np.sqrt(np.mean(error ** 2)))
    target_centered = target.ravel() - target.mean()
    prediction_centered = prediction.ravel() - prediction.mean()
    denominator = np.linalg.norm(target_centered) * np.linalg.norm(
        prediction_centered
    )
    correlation = (
        float(np.dot(target_centered, prediction_centered) / denominator)
        if denominator
        else None
    )
    return rmse, correlation


def load_rollout_comparison(
    experiments,
    channel=0,
    trajectory_choices=None,
):
    experiments = list(experiments)
    if not experiments:
        raise ArtifactError('Select at least one experiment to compare.')

    trajectory_choices = trajectory_choices or {}
    loaded = []
    expected_shape = None
    expected_timestamps = None
    expected_source = None
    for experiment in experiments:
        result = _load_inference_trajectory(experiment)
        source = _inference_source(experiment, result['workflow'])
        shape = tuple(result['trajectories'].shape[1:])
        if expected_shape is None:
            expected_shape = shape
            expected_timestamps = result['timestamps']
            expected_source = {
                key: source[key]
                for key in (
                    'latent_path', 'statistics_path', 'latent_noise_level'
                )
            }
        elif shape != expected_shape:
            raise ArtifactError(
                'Selected experiments must have matching trajectory shapes.'
            )
        elif not torch.equal(result['timestamps'], expected_timestamps):
            raise ArtifactError(
                'Selected experiments must have identical timestamps.'
            )
        elif any(
            source[key] != expected_source[key]
            for key in expected_source
        ):
            raise ArtifactError(
                'Selected experiments must use the same latent source and normalization.'
            )
        loaded.append((experiment, result, source))

    rollout_frame_count, height, width, channel_count = expected_shape
    if not 0 <= channel < channel_count:
        raise ArtifactError(
            f'Channel {channel} is outside the valid range 0-{channel_count - 1}.'
        )

    ground_truth = _load_latent_ground_truth(
        loaded[0][2], expected_timestamps, (height, width, channel_count)
    )
    target = ground_truth[..., channel]
    predictions = []
    selections = []
    for experiment, result, _ in loaded:
        choice = trajectory_choices.get(
            str(experiment.pk), trajectory_choices.get(experiment.pk, 'mean')
        )
        if choice == 'mean':
            prediction = result['trajectories'].mean(dim=0)
        else:
            try:
                member_id = int(choice)
            except (TypeError, ValueError) as exc:
                raise ArtifactError(
                    f'Invalid trajectory selection for {experiment.alt_id}.'
                ) from exc
            matches = torch.nonzero(
                result['member_ids'] == member_id, as_tuple=False
            ).flatten()
            if len(matches) != 1:
                raise ArtifactError(
                    f'Experiment {experiment.alt_id} has no member {member_id}.'
                )
            prediction = result['trajectories'][matches.item()]
            choice = str(member_id)
        predictions.append(prediction[..., channel].numpy())
        selections.append(str(choice))

    field_values = np.concatenate(
        [target.ravel(), *(prediction.ravel() for prediction in predictions)]
    )
    errors = np.concatenate([
        (prediction - target).ravel() for prediction in predictions
    ])
    color_min, color_max, full_min, full_max = _robust_limits(field_values)
    error_extent, full_error_extent = _symmetric_extent(errors)

    models = []
    for (
        (experiment, result, source),
        prediction,
        selection,
    ) in zip(loaded, predictions, selections, strict=True):
        statistics = [
            _frame_statistics(prediction[index], target[index])
            for index in range(rollout_frame_count)
        ]
        phases = [
            'initialized' if index == 0 else 'analysis'
            for index in range(rollout_frame_count)
        ]
        models.append({
            'id': str(experiment.pk),
            'label': f'{experiment.alt_id} {result["workflow"]}',
            'workflow': result['workflow'],
            'selection': selection,
            'member_ids': result['member_ids'].tolist(),
            'values': prediction.tolist(),
            'frames': [
                {'rmse': rmse, 'correlation': correlation, 'phase': phase}
                for (rmse, correlation), phase in zip(
                    statistics, phases, strict=True
                )
            ],
        })

    return {
        'channel': channel,
        'channel_count': channel_count,
        'shape': [height, width],
        'start_datetime': loaded[0][1]['parsed_timestamps'][0].isoformat(),
        'end_datetime': loaded[0][1]['parsed_timestamps'][-1].isoformat(),
        'frames': [
            {
                'index': index,
                'datetime': timestamp.isoformat(),
            }
            for index, timestamp in enumerate(
                loaded[0][1]['parsed_timestamps']
            )
        ],
        'ground_truth': target.tolist(),
        'models': models,
        'limits': {
            'color_min': color_min,
            'color_max': color_max,
            'full_min': full_min,
            'full_max': full_max,
            'error_extent': error_extent,
            'full_error_extent': full_error_extent,
        },
    }


def _noise_scale(experiment, t):
    parameters = experiment_alt_id_to_dict(experiment.alt_id)
    with torch.no_grad():
        noise_scale = configure_prob_path(parameters).noise_level(t).float()
    if noise_scale.shape != t.shape or not torch.isfinite(noise_scale).all():
        raise ArtifactError(
            f'Unexpected probability-path noise scale shape: {tuple(noise_scale.shape)}.'
        )
    return noise_scale


def load_reel(experiment, channel):
    sample = _load_training_loss_sample(
        train_dir(experiment)/'training_loss_sample.pt'
    )
    x = sample['x']
    xt = sample['xt']
    xhat = sample['xhat']
    dates = sample.get('datetime')
    noise_scale = _noise_scale(experiment, sample['t'])
    # Frames are (T, H, W, C).
    channel_count = x.shape[-1]
    if not 0 <= channel < channel_count:
        raise ArtifactError(
            f'Channel {channel} is outside the valid range 0-{channel_count - 1}.'
        )

    x_channel = x[..., channel].numpy()
    xt_channel = xt[..., channel].numpy()
    xhat_channel = xhat[..., channel].numpy()
    error = xhat_channel - x_channel
    color_min, color_max, full_min, full_max = _robust_limits(x_channel)
    finite_target_magnitude = np.abs(x_channel[np.isfinite(x_channel)])
    error_extent = (
        float(np.percentile(finite_target_magnitude, 98))
        if finite_target_magnitude.size
        else 1.0
    )
    if error_extent == 0:
        error_extent = 1e-6

    frames = []
    for index in range(x.shape[0]):
        x_flat = x_channel[index].ravel()
        xhat_flat = xhat_channel[index].ravel()
        x_centered = x_flat - x_flat.mean()
        xhat_centered = xhat_flat - xhat_flat.mean()
        denominator = np.linalg.norm(x_centered) * np.linalg.norm(xhat_centered)
        correlation = (
            float(np.dot(x_centered, xhat_centered) / denominator)
            if denominator
            else None
        )
        frame = {
            'index': index,
            't': float(sample['t'][index]),
            'noise_scale': float(noise_scale[index]),
            'rmse': float(np.sqrt(np.mean(error[index] ** 2))),
            'correlation': correlation,
        }
        if dates is not None:
            date = dates[index].tolist()
            frame['datetime'] = (
                f'{date[0]:04d}-{date[1]:02d}-{date[2]:02d} '
                f'{date[3]:02d}:00 UTC'
            )
        else:
            frame['datetime'] = f'Frame {index}'
        frames.append(frame)

    return {
        'channel': channel,
        'channel_count': channel_count,
        'shape': [x.shape[1], x.shape[2]],
        't_global': sample['t_global'],
        'x': x_channel.tolist(),
        'xt': xt_channel.tolist(),
        'xhat': xhat_channel.tolist(),
        'frames': frames,
        'limits': {
            'color_min': color_min,
            'color_max': color_max,
            'full_min': full_min,
            'full_max': full_max,
            'error_extent': error_extent,
            'full_error_extent': (
                max(float(finite_target_magnitude.max()), error_extent)
                if finite_target_magnitude.size
                else 1.0
            ),
        },
    }

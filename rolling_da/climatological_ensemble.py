"""Score climatology as an ensemble forecast: the same dates in every training year.

Member ``k`` of the ensemble is the latent ERA5 trajectory that starts at the target's
month, day and hour in the ``k``-th training year that holds a complete one
(``dataset_window->train_start`` to ``train_end``, both inclusive; February 29 starts
exist only in leap years). Trajectories have ``denoiser_inference->inference_frame_count``
frames, ``dataset_window->window_stride`` samples apart, and are normalized as the latent
data module normalizes them, so ``decode_trajectory`` decodes and scores them like any
sampled ensemble and its CRPS is the fair ensemble CRPS of the assimilation methods.

:mod:`rolling_da.climatological_forecast` scores the one-member mean climatology instead.
"""
import datetime
from pathlib import Path

import numpy as np
import polars
import torch
import xarray as xr
from einops import rearrange

import rolling_da.utils
from rolling_da.assimilation import check_retired_groups


def _datetime(value):
    if isinstance(value, datetime.datetime):
        return value
    return datetime.datetime.fromisoformat(str(value).replace('Z', '+00:00'))


def _date_tuple(value):
    return value.year, value.month, value.day, value.hour


def climatological_ensemble(alt_id, output_dir):
    """Write the climatological ensemble's latent trajectories.

    Parameters
    ----------
    alt_id : str
        Experiment identifier.
    output_dir : path-like
        Directory receiving ``trajectories.pt`` (``member_ids`` and ``analyses``,
        ``(member, time, height, width, channel)``) and ``timestamps.pt``
        (``(time, 4)`` target dates), as the assimilation methods write them.

    Raises
    ------
    ValueError
        If the parameters or data are inconsistent, or no training year holds a
        complete trajectory.
    """
    parameters = rolling_da.utils.experiment_alt_id_to_dict(alt_id)
    check_retired_groups(parameters)
    inference = parameters['denoiser_inference']
    frame_count = inference['inference_frame_count']
    if type(frame_count) is not int or frame_count < 1:
        raise ValueError('inference_frame_count must be a positive integer')

    window = parameters['dataset_window']
    stride = window['window_stride']
    if type(stride) is not int or stride < 1:
        raise ValueError('window_stride must be a positive integer')
    training_start = _datetime(window['train_start'])
    training_end = _datetime(window['train_end'])
    if training_start > training_end:
        raise ValueError('train_start must not be later than train_end')
    target_start = _datetime(inference['first_datetime'])

    latent_path = rolling_da.utils.saved_dataset_file_path(
        parameters['dataset_sources']['latent_era5_dataset_alt_id'],
    )
    statistics_path = rolling_da.utils.saved_dataset_file_path(
        parameters['dataset_sources']['latent_statistics_dataset_alt_id'],
    )
    autoencoder_parameters = rolling_da.utils.experiment_alt_id_to_dict(
        parameters['autoencoder_checkpoint']['training_experiment_alt_id'],
    )
    latent_noise_level = autoencoder_parameters['autoencoder'][
        'autoencoder_latent_noise_level'
    ]
    statistics = polars.read_csv(statistics_path)
    latent_mean = torch.tensor(statistics['mean'].to_numpy())
    latent_std = torch.tensor(statistics['std'].to_numpy())
    latent_effective_std = (latent_std.square() + latent_noise_level**2).sqrt()
    if not torch.isfinite(latent_effective_std).all() or (latent_effective_std <= 0).any():
        raise ValueError('Latent statistics contain invalid standard deviations')

    with xr.open_dataset(latent_path, engine='h5netcdf', phony_dims='sort') as data:
        dates = np.asarray(data['dates'].values)
        if dates.ndim != 2 or dates.shape[1] != 4:
            raise ValueError('Latent dataset dates must have shape (time, 4)')
        if data['latents'].ndim != 3 or data['latents'].shape[1] != 16 * 32:
            raise ValueError('Latents must have shape (time, 512, channel)')
        if data['latents'].shape[2] != len(latent_mean):
            raise ValueError('Latent statistics do not match latent channel count')

        date_indices = {tuple(date.tolist()): index for index, date in enumerate(dates)}
        try:
            target_index = date_indices[_date_tuple(target_start)]
        except KeyError as exc:
            raise ValueError(
                f'Latent dataset does not contain target start datetime {target_start}',
            ) from exc
        target_indices = target_index + np.arange(frame_count) * stride
        if target_indices[-1] >= len(dates):
            raise ValueError('Latent dataset does not contain the complete target horizon')
        target_dates = torch.as_tensor(dates[target_indices], dtype=torch.int64)

        member_indices = []
        for year in range(training_start.year, training_end.year + 1):
            try:
                candidate_start = target_start.replace(year=year)
            except ValueError:
                continue  # February 29 is unavailable in non-leap training years.
            candidate_index = date_indices.get(_date_tuple(candidate_start))
            if candidate_index is None:
                continue
            indices = candidate_index + np.arange(frame_count) * stride
            if indices[-1] >= len(dates):
                continue
            candidate_dates = [
                datetime.datetime(*date.tolist(), tzinfo=training_start.tzinfo)
                for date in dates[indices]
            ]
            if candidate_dates[0] < training_start or candidate_dates[-1] > training_end:
                continue
            member_indices.append(indices)

        if not member_indices:
            raise ValueError('No complete climatological trajectories exist in the training period')
        time_dimension = data['latents'].dims[0]
        raw_trajectories = np.stack([
            data['latents'].isel({time_dimension: indices}).values
            for indices in member_indices
        ])

    trajectories = torch.as_tensor(raw_trajectories)
    latent_mean = latent_mean.to(trajectories)
    latent_effective_std = latent_effective_std.to(trajectories)
    trajectories = rearrange(
        trajectories, 'B T (H W) C -> B T H W C', H=16, W=32,
    )
    trajectories = (trajectories - latent_mean) / latent_effective_std
    if not torch.isfinite(trajectories).all():
        raise ValueError('Climatological trajectories contain non-finite values')

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            'member_ids': torch.arange(len(trajectories)),
            'analyses': trajectories,
        },
        output_dir/'trajectories.pt',
    )
    torch.save(target_dates, output_dir/'timestamps.pt')

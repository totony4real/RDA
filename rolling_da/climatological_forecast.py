"""Score the seasonal climatology as a one-member forecast.

The forecast for each target time is the physical climatology
(``dataset_sources->physical_climatology_dataset_alt_id``, written by the
``climatology`` workflow) at that time's day of year and hour. Nothing is sampled
or decoded: the climatology and the truth are written to ``decoded_trajectories.zarr``
and scored in ``diagnostics.csv`` exactly as :mod:`rolling_da.trajectory_decoding`
writes them, so the result loads like any decoded trajectory.

Target times are ``denoiser_inference->inference_frame_count`` physical ERA5 times
from ``denoiser_inference->first_datetime``, ``dataset_window->window_stride``
samples apart.
"""
import datetime
from pathlib import Path

import numpy as np
import torch
import xarray as xr
from einops import rearrange

import rolling_da.utils
from rolling_da.assimilation import (
    check_retired_groups,
    configure_physical_data_module,
    dataset_source_paths,
    parameter,
    physical_metadata,
)
from rolling_da.climatology import Climatology
from rolling_da.trajectory_decoding import (
    _channel_metadata,
    _diagnostic_rows,
    create_store,
    publish_store,
    write_diagnostics,
)

SOURCES = ('physical_era5', 'physical_statistics', 'physical_climatology')


def _utc_naive(value):
    if not isinstance(value, datetime.datetime):
        value = datetime.datetime.fromisoformat(str(value).replace('Z', '+00:00'))
    if value.tzinfo is not None:
        value = value.astimezone(datetime.UTC).replace(tzinfo=None)
    return value


def target_timestamps(physical_path, first_datetime, frame_count, stride):
    """Select physical ERA5 dates for the climatological forecast.

    Parameters
    ----------
    physical_path : str or path-like
        Physical ERA5 dataset.
    first_datetime : datetime.datetime or str
        First forecast date.
    frame_count : int
        Number of dates.
    stride : int
        Dataset samples between dates.

    Returns
    -------
    torch.Tensor
        Date features of shape ``(frame_count, 4)``.

    Raises
    ------
    ValueError
        If physical ERA5 lacks ``first_datetime`` or the complete target horizon.
    """
    with xr.open_zarr(physical_path, consolidated=None) as dataset:
        times = np.sort(dataset.time.values)
    first = np.datetime64(_utc_naive(first_datetime))
    index = np.searchsorted(times, first)
    if index == len(times) or times[index] != first:
        raise ValueError(f'Physical ERA5 does not contain first_datetime {first_datetime}')
    indices = index + np.arange(frame_count) * stride
    if indices[-1] >= len(times):
        raise ValueError('Physical ERA5 does not contain the complete target horizon')
    dates = [
        datetime.datetime.fromisoformat(str(time.astype('datetime64[s]')))
        for time in times[indices]
    ]
    return torch.tensor(
        [(date.year, date.month, date.day, date.hour) for date in dates], dtype=torch.int64,
    )


def climatological_forecast(alt_id, output_dir):
    output_dir = Path(output_dir)
    parameters = rolling_da.utils.experiment_alt_id_to_dict(alt_id)
    check_retired_groups(parameters)
    frame_count = parameter(parameters, 'denoiser_inference', 'inference_frame_count', int)
    if frame_count < 1:
        raise ValueError('inference_frame_count must be positive')
    stride = parameter(parameters, 'dataset_window', 'window_stride', int)
    if stride < 1:
        raise ValueError('window_stride must be positive')
    source_paths = dataset_source_paths(parameters, SOURCES)
    physical_path = source_paths['physical_era5']

    timestamps = target_timestamps(
        physical_path,
        parameter(parameters, 'denoiser_inference', 'first_datetime'),
        frame_count,
        stride,
    )
    latitudes, longitudes, channel_count, _ = physical_metadata(physical_path)
    variables, levels = _channel_metadata()
    if channel_count != len(variables):
        raise ValueError('Physical channel metadata does not match ERA5 data')
    climatology = Climatology(
        source_paths['physical_climatology'], source_paths['physical_statistics'],
        latitudes, longitudes,
    )
    physical_data_module = configure_physical_data_module(
        physical_path, source_paths['physical_statistics'], timestamps, sample_stride=stride,
    )
    physical_mean = physical_data_module.transform.state_mean.float()
    physical_std = physical_data_module.transform.state_std.float()

    output_dir.mkdir(parents=True, exist_ok=True)
    temporary_path = output_dir/'.decoded_trajectories.zarr.tmp'
    store = create_store(
        temporary_path, torch.arange(1), timestamps, latitudes, longitudes,
    )
    rows = []
    physical_data_module.setup('validate')
    try:
        loader = physical_data_module.val_dataloader()
        if len(loader) != frame_count:
            raise ValueError('Physical ERA5 frames do not match the target dates')
        for frame, batch in enumerate(loader):
            timestamp = batch['time'][0, 0].to(torch.int64)
            if not torch.equal(timestamp, timestamps[frame]):
                raise ValueError(
                    f'Physical datetime {timestamp.tolist()} does not match target '
                    f'datetime {timestamps[frame].tolist()}'
                )
            standardized_truth = batch['state'][0, 0].float()
            standardized = rearrange(
                climatology.frame(timestamp.tolist()), '(H W) C -> 1 C H W',
                H=len(latitudes), W=len(longitudes),
            )
            physical = standardized * physical_std + physical_mean
            physical_truth = standardized_truth * physical_std[0] + physical_mean[0]
            store['analyses'][:, frame] = physical.numpy()
            store['truth'][frame] = physical_truth.numpy()
            rows.extend(
                {**row, 'step': frame}
                for row in _diagnostic_rows(
                    standardized,
                    standardized_truth,
                    physical,
                    physical_truth,
                    frame_index=frame,
                    timestamp=timestamp,
                    variables=variables,
                    levels=levels,
                )
            )
    finally:
        physical_data_module.teardown('validate')
    write_diagnostics(output_dir, rows)
    publish_store(temporary_path, output_dir)

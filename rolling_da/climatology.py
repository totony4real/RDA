"""Seasonal climatology of physical ERA5, for the soft mask's known field.

The climatology is the mean physical state for each day of the year and hour of
the day over a training period, at the data's own temporal resolution. It is
stored in raw units under the physical dataset's variable names, so it can be
standardized with whichever statistics an experiment uses.
"""
import datetime
import shutil
from pathlib import Path

import numpy as np
import torch
import xarray as xr
from einops import rearrange

import rolling_da.appa.data.transforms
from rolling_da.appa.data.const import DATA_NAN_VALUE, ERA5_VARIABLES, SUB_PRESSURE_LEVELS
from rolling_da.datasets import stack_channels

DAYS_OF_YEAR = np.arange(1, 367)


def climatology_key(date):
    """Calculate the day-of-year and hour key of a date.

    Parameters
    ----------
    date : sequence of int
        Year, month, day and hour.

    Returns
    -------
    tuple of int
        Day of year (1 to 366) and hour.
    """
    year, month, day, hour = (int(value) for value in date)
    return datetime.date(year, month, day).timetuple().tm_yday, hour


def _naive(value):
    if isinstance(value, str):
        value = datetime.datetime.fromisoformat(value.replace('Z', '+00:00'))
    return np.datetime64(value.replace(tzinfo=None))


def compute_climatology(physical_path, train_start, train_end, output_path):
    """Write the day-of-year and hour mean of physical ERA5 between two dates, inclusive.

    The store has dimensions ``dayofyear`` (1 to 366), ``hour``, then each variable's
    own (``level``, ``latitude``, ``longitude``), plus ``sample_count``, the number of
    times averaged for each day and hour. Day 366 occurs only in leap years; if the
    period has none, it takes day 365's values. :class:`Climatology` refuses a day
    and hour with no samples. The store is written beside ``output_path`` and moved
    into place, so a partial store never appears there.

    Parameters
    ----------
    physical_path : str or path-like
        Physical ERA5 Zarr store.
    train_start, train_end : datetime.datetime or str
        Inclusive training period endpoints.
    output_path : str or path-like
        Destination climatology store.

    Returns
    -------
    pathlib.Path
        Published climatology store path.

    Raises
    ------
    ValueError
        If ``train_start`` is later than ``train_end`` or no physical ERA5 times fall
        between them.
    """
    output_path = Path(output_path)
    start, end = _naive(train_start), _naive(train_end)
    if start > end:
        raise ValueError('train_start must not be later than train_end')
    with xr.open_zarr(physical_path, consolidated=None) as dataset:
        dataset = dataset[list(ERA5_VARIABLES)].sortby('time').sel(time=slice(start, end))
        if 'level' in dataset.dims:
            dataset = dataset.sel(level=SUB_PRESSURE_LEVELS)
        if len(dataset.time) == 0:
            raise ValueError(f'Physical ERA5 has no times between {train_start} and {train_end}')
        hours = np.unique(dataset.time.dt.hour.values)
        per_hour, counts = [], []
        for hour in hours:
            subset = dataset.isel(time=np.flatnonzero(dataset.time.dt.hour.values == hour))
            mean = subset.groupby('time.dayofyear').mean('time')
            per_hour.append(mean.reindex(dayofyear=DAYS_OF_YEAR))
            days = subset.time.dt.dayofyear.values
            counts.append(np.bincount(days, minlength=367)[1:])
        climatology = xr.concat(per_hour, dim=xr.DataArray(hours, dims='hour', name='hour'))
        climatology = climatology.transpose('dayofyear', 'hour', ...).astype(np.float32)
        count = np.stack(counts, axis=1)  # (dayofyear, hour)
        if not count[365].any():
            # No leap day in the period: day 366 takes day 365's values.
            climatology = xr.concat([
                climatology.sel(dayofyear=slice(1, 365)),
                climatology.sel(dayofyear=[365]).assign_coords(dayofyear=[366]),
            ], dim='dayofyear')
            count[365] = count[364]
        climatology['sample_count'] = (('dayofyear', 'hour'), count)
        climatology.attrs.update({
            'train_start': str(start),
            'train_end': str(end),
            'source': str(physical_path),
        })
        # Drop the encoding carried over from the source (its chunks and, for the
        # format-2 ERA5 store, a numcodecs compressor that format 3 refuses), so the
        # store is written with the defaults and the chunks below.
        for variable in climatology.variables.values():
            variable.encoding = {}
        temporary_path = output_path.with_name(f'.{output_path.name}.tmp')
        shutil.rmtree(temporary_path, ignore_errors=True)
        climatology.chunk({'dayofyear': 8, 'hour': -1}).to_zarr(temporary_path, consolidated=False)
    shutil.rmtree(output_path, ignore_errors=True)
    temporary_path.rename(output_path)
    return output_path


class Climatology:
    """Standardized climatology frames aligned with the physical state.

    ``frame(date)`` returns ``(positions, channels)`` in the physical state's channel
    order, standardized with ``statistics_path`` and NaN-filled as physical frames are.

    Parameters
    ----------
    path : str or path-like
        Physical climatology Zarr store.
    statistics_path : str or path-like
        Zarr store of physical normalization statistics.
    latitudes, longitudes : array-like or None, optional
        Expected physical grid coordinates, checked when supplied.

    Raises
    ------
    ValueError
        If required variables are missing or supplied coordinates do not match.
    """

    def __init__(self, path, statistics_path, latitudes=None, longitudes=None):
        self.path = Path(path)
        self.transform = rolling_da.appa.data.transforms.StandardizeTransform(
            statistics_path, state_variables=ERA5_VARIABLES, levels=SUB_PRESSURE_LEVELS,
        )
        with xr.open_zarr(self.path, consolidated=None) as dataset:
            missing = set(ERA5_VARIABLES) - set(dataset.data_vars)
            if missing:
                raise ValueError(f'Climatology {self.path} is missing variables: {sorted(missing)}')
            for name, expected in (('latitude', latitudes), ('longitude', longitudes)):
                if expected is not None and not np.allclose(
                    dataset[name].values, np.asarray(expected), atol=1e-6,
                ):
                    raise ValueError(f'Climatology {self.path} {name}s differ from physical ERA5')
        self._frames = {}

    def frame(self, date):
        key = climatology_key(date)
        if key not in self._frames:
            day, hour = key
            with xr.open_zarr(self.path, consolidated=None) as dataset:
                if hour not in dataset.hour.values or not int(dataset.sample_count.sel(dayofyear=day, hour=hour)):
                    raise ValueError(
                        f'Climatology {self.path} has no samples for day of year {day} at hour {hour}'
                    )
                sample = dataset[list(ERA5_VARIABLES)].sel(dayofyear=day, hour=hour)
                if 'level' in sample.dims:
                    sample = sample.sel(level=SUB_PRESSURE_LEVELS)
                state = stack_channels(sample.expand_dims('time'))
            state, _ = self.transform(state[None], None)
            state = torch.nan_to_num(state[0, 0], nan=DATA_NAN_VALUE)
            self._frames[key] = rearrange(state, 'C H W -> (H W) C').float().contiguous()
        return self._frames[key]

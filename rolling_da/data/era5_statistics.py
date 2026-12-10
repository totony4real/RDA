"""Compute the channel-wise statistics of the ERA5 store.

This ports Appa's computation. Each state's channels are averaged
over the grid, without latitude weighting and skipping missing values (sea surface
temperature over land); ``mean`` is the average of those over every time from 1993
to 2021, and ``std`` is the square root of the average of the squared states minus
the squared mean. The result is a CSV file of float32 statistics with one row per
channel (``variable``, ``level``, ``mean``, ``std``), read by
``rolling_da.appa.data.transforms.read_statistics``. ``era5_statistics.csv`` beside
this module is the paper's ``ds_b7d208c8`` in this format; Appa wrote it as a Zarr
store.

Appa split the times among GPU jobs and accumulated in float32; this accumulates in
float64 in one process. The means agree with the paper's to about 1e-7, relative. The
standard deviations differ by up to 2e-4, for mean sea-level pressure, because float32
rounding perturbs the mean square minus the squared mean where the mean is large next
to the spread; a float32 rerun differs from the paper's by as much.

By default it reads the ERA5 store at the path the database records for
``ds_85c181cc`` and writes the statistics at the path it records for ``ds_b7d208c8``;
set those first with ``rolling_da.data.dataset_paths``.

Usage::

    uv run python -m rolling_da.data.era5_statistics [OUTPUT] [--era5 PATH]

An existing output file is not overwritten.
"""
import argparse
from pathlib import Path

import dask
import numpy as np
import xarray as xr

from rolling_da.appa.data.const import CONTEXT_VARIABLES, ERA5_VARIABLES, SUB_PRESSURE_LEVELS
from rolling_da.appa.data.transforms import write_statistics
from rolling_da.data.download_era5 import ALT_ID as ERA5_ALT_ID, END_DATE, START_DATE

ALT_ID = 'ds_b7d208c8'


def era5_statistics(era5_path, *, start=START_DATE, end=END_DATE, progress=False):
    """Channel-wise mean and standard deviation of the ERA5 store.

    Parameters
    ----------
    era5_path : path-like
        The ERA5 Zarr store.
    start, end : str, optional
        First and last dates, inclusive, as ``YYYY-MM-DD``.
    progress : bool, optional
        Whether to show dask's progress bar.

    Returns
    -------
    xarray.Dataset
        One float32 variable per ERA5 variable, of dimensions ``statistic`` and, for
        atmospheric variables, ``level``.
    """
    data = xr.open_zarr(era5_path, consolidated=None)[ERA5_VARIABLES + CONTEXT_VARIABLES]
    data = data.sel(time=slice(start, f'{end}T23'), level=SUB_PRESSURE_LEVELS).astype(np.float64)
    grid = ('latitude', 'longitude')
    mean = data.mean(grid, skipna=True).mean('time')
    square = (data**2).mean(grid, skipna=True).mean('time')
    if progress:
        from dask.diagnostics import ProgressBar

        with ProgressBar():
            mean, square = dask.compute(mean, square)
    else:
        mean, square = dask.compute(mean, square)
    std = np.sqrt(square - mean**2).clip(min=1e-32)
    statistics = xr.concat([mean, std], dim=xr.DataArray(['mean', 'std'], dims='statistic', name='statistic'))
    statistics = statistics.astype(np.float32)
    for name in statistics:
        statistics[name] = statistics[name].transpose('statistic', ...)
    return statistics.assign_coords(level=data.level.values)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument(
        'output', type=Path, nargs='?',
        help=f'CSV file to write (default: the path the database records for {ALT_ID})',
    )
    parser.add_argument(
        '--era5', type=Path,
        help=f'ERA5 Zarr store (default: the path the database records for {ERA5_ALT_ID})',
    )
    args = parser.parse_args()
    output, era5 = args.output, args.era5
    if output is None or era5 is None:
        from rolling_da.data.dataset_paths import dataset_path, setup_django

        setup_django()
        output = dataset_path(ALT_ID) if output is None else output
        era5 = dataset_path(ERA5_ALT_ID) if era5 is None else era5
    if output.exists():
        # Fail before the pass over the whole store, not after it.
        raise FileExistsError(f'{output} exists')
    statistics = era5_statistics(era5, progress=True)
    write_statistics(statistics, output)
    print(output)


if __name__ == '__main__':
    main()

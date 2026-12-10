"""Download the ERA5 store from WeatherBench2.

The store is the paper's ``ds_85c181cc``: WeatherBench2's 6-hourly ERA5 at 1.5 degrees
(240 x 121, with poles), from 1993 to 2021, with the state and static variables and the
13 pressure levels in ``rolling_da.appa.data.const``. This is Appa's selection.
The static variables are repeated at every time, and the store is chunked by six time
steps. It is about 375 GB uncompressed.

By default it writes the store at the path the database records for ``ds_85c181cc``;
set that path first with ``rolling_da.data.dataset_paths``.

Usage::

    uv run python -m rolling_da.data.download_era5 [PATH]
"""
import argparse
from pathlib import Path

import xarray as xr

from rolling_da.appa.data.const import CONTEXT_VARIABLES, ERA5_VARIABLES, SUB_PRESSURE_LEVELS

ALT_ID = 'ds_85c181cc'
STORE = '1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr'
SOURCE = f'gs://weatherbench2/datasets/era5/{STORE}'
START_DATE = '1993-01-01'
END_DATE = '2021-12-31'
TIME_CHUNK = 6


def download_era5(path, *, source=SOURCE, storage_options=None):
    """Write the ERA5 subset as a Zarr store at ``path``.

    Parameters
    ----------
    path : path-like
        Path of the Zarr store to write.
    source : str, optional
        URI of the WeatherBench2 store.
    storage_options : dict, optional
        fsspec options for ``source``; None reads the public bucket anonymously.

    Returns
    -------
    pathlib.Path
        Path of the written store.

    Raises
    ------
    FileExistsError
        If the store already exists.
    """
    if storage_options is None:
        storage_options = {'token': 'anon'}
    data = xr.open_zarr(
        source, chunks='auto', storage_options=storage_options, zarr_format=2, consolidated=False,
    )
    data = data[ERA5_VARIABLES + CONTEXT_VARIABLES].sel(
        time=slice(START_DATE, END_DATE), level=SUB_PRESSURE_LEVELS,
    )
    for name in data:
        if 'time' not in data[name].dims:
            data[name] = data[name].expand_dims(time=data.time)
    data = data.chunk({'time': TIME_CHUNK})
    for name in data:
        data[name].encoding.pop('chunks', None)
    path = Path(path)
    data.to_zarr(path, mode='w-', zarr_format=2)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument(
        'path', type=Path, nargs='?',
        help=f'Zarr store to write (default: the path the database records for {ALT_ID})',
    )
    args = parser.parse_args()
    path = args.path
    if path is None:
        from rolling_da.data.dataset_paths import dataset_path, setup_django

        setup_django()
        path = dataset_path(ALT_ID)
    print(download_era5(path))


if __name__ == '__main__':
    main()

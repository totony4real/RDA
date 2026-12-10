"""Set where the saved dataset files are, in ``db.sqlite3``.

Each input dataset, such as the ERA5 store ``ds_85c181cc``, is a saved dataset file
whose record holds its path: relative to the repository for files inside it, such as
the ERA5 statistics, and absolute otherwise. The workflows read the dataset there, and the
scripts in this package write it there. Edit ``PATHS`` to where the datasets are, or
are to be written, then record them::

    uv run python -m rolling_da.data.dataset_paths
"""
import os
from pathlib import Path

from rolling_da.data import ERA5_STATISTICS, STATION_LOCATIONS
from rolling_da.utils import BASE_DIR, RUN_DIR

# Where the ERA5 store is.
DATA_DIR = Path('/data/era5')

PATHS = {
    # ERA5, 1993-2021, 6-hourly, 240 x 121 with poles; written by rolling_da.data.download_era5.
    'ds_85c181cc': DATA_DIR/'1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr',
    # ERA5 channel-wise means and standard deviations; the paper's file in this package,
    # recomputed by rolling_da.data.era5_statistics.
    'ds_b7d208c8': ERA5_STATISTICS,
    # NOAA 2025 weather station locations; the paper's file in this package.
    'ds_6c11983d': STATION_LOCATIONS,
    # ERA5 encoded by the autoencoder exp_0485bdcd; written by its autoencoder workflow.
    'ds_018e0420': RUN_DIR/'exp_0485bdcd'/'encode'/'latent_era5.h5',
    # Channel-wise statistics of that encoding; written by the same workflow.
    'ds_619fb7fe': RUN_DIR/'exp_0485bdcd'/'latent_statistics'/'latent_stats.csv',
    # Day-of-year x hour climatology of ERA5 over 1993-2019, for DiffDA's soft mask;
    # written by the climatology workflow of exp_8cd682a8.
    'ds_a9dae48d': RUN_DIR/'exp_8cd682a8'/'climatology'/'climatology.zarr',
}


def setup_django():
    """Configure Django with the project's settings, if it is not configured yet."""
    import django

    os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'project.settings')
    django.setup()


def _record(alt_id):
    import rolling_da.models

    try:
        return rolling_da.models.SavedDatasetFile.objects.get(alt_id=alt_id)
    except rolling_da.models.SavedDatasetFile.DoesNotExist as exc:
        raise ValueError(f'Unknown saved dataset alternative ID: {alt_id}') from exc


def dataset_path(alt_id):
    """The path recorded for a saved dataset file, whether or not it exists.

    Parameters
    ----------
    alt_id : str
        Alternative ID of the saved dataset file, such as ``ds_85c181cc``.

    Returns
    -------
    pathlib.Path

    Raises
    ------
    ValueError
        If no saved dataset file has ``alt_id``.
    """
    return BASE_DIR/_record(alt_id).path


def set_dataset_path(alt_id, path):
    """Point a saved dataset file's record at ``path``.

    The record holds the path relative to the repository if it is inside it, so the
    database works from any checkout, and the absolute path otherwise.

    Parameters
    ----------
    alt_id : str
        Alternative ID of the saved dataset file.
    path : path-like
        New location; it need not exist yet.

    Returns
    -------
    pathlib.Path
        The absolute path.

    Raises
    ------
    ValueError
        If no saved dataset file has ``alt_id``.
    """
    record = _record(alt_id)
    path = Path(path).expanduser().absolute()
    record.path = str(path.relative_to(BASE_DIR) if path.is_relative_to(BASE_DIR) else path)
    record.save(update_fields=['path'])
    return path


def main():
    setup_django()
    for alt_id, path in PATHS.items():
        path = set_dataset_path(alt_id, path)
        status = '' if path.exists() else '  (missing)'
        print(f'{alt_id} -> {path}{status}')


if __name__ == '__main__':
    main()

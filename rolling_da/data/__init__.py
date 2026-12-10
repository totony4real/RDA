"""Scripts that build the input datasets, and the paper's weather station locations and
ERA5 statistics.

``station_locations.csv`` is the paper's ``ds_6c11983d``, and ``era5_statistics.csv``
is its ``ds_b7d208c8``.
"""
from pathlib import Path

STATION_LOCATIONS = Path(__file__).parent/'station_locations.csv'
ERA5_STATISTICS = Path(__file__).parent/'era5_statistics.csv'

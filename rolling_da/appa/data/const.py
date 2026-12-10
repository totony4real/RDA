r"""ERA5 constants."""
import datetime

import cmocean.cm as cmo


# ERA5 (GenCast-based)
ERA5_DATE_START = "1993-01-01"
ERA5_DATE_END = "2021-12-31"
ERA5_RESOLUTION = (1440, 721)
ERA5_TIME_INTERVAL = 1
ERA5_NUM_TOTAL_LEVELS = 37
ERA5_NUM_COARSENED_LEVELS = 13

# WeatherBench2
# Buckets are available at https://console.cloud.google.com/storage/browser/weatherbench2/datasets/era5
ERA5_AVAILABLE_CONFIGURATIONS = {
    (
        6,
        ERA5_NUM_COARSENED_LEVELS,
        64,
        32,
        False,
    ): "2023_01_10-6h-64x32_equiangular_conservative.zarr",
    (
        6,
        ERA5_NUM_COARSENED_LEVELS,
        64,
        32,
        True,
    ): "2022-6h-64x32_equiangular_with_poles_conservative.zarr",
    (6, ERA5_NUM_COARSENED_LEVELS, 64, 33, False): "2022-6h-64x33.zarr",
    (6, ERA5_NUM_COARSENED_LEVELS, 128, 64, False): "2022-6h-128x64_equiangular_conservative.zarr",
    (
        6,
        ERA5_NUM_COARSENED_LEVELS,
        128,
        64,
        True,
    ): "2022-6h-128x64_equiangular_with_poles_conservative.zarr",
    (  # Target
        6,
        ERA5_NUM_COARSENED_LEVELS,
        240,
        121,
        True,
    ): "2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr",
    (
        6,
        ERA5_NUM_COARSENED_LEVELS,
        512,
        256,
        False,
    ): "2022-6h-512x256_equiangular_conservative.zarr",
    (6, ERA5_NUM_COARSENED_LEVELS, 1440, 721, True): "2023_01_10-wb13-6h-1440x721.zarr",
    (6, ERA5_NUM_TOTAL_LEVELS, 1440, 721, True): "2022-full_37-6h-0p25deg-chunk-1.zarr-v2/",
    (
        1,
        ERA5_NUM_COARSENED_LEVELS,
        240,
        121,
        True,
    ): "2023_01_10-1h-240x121_equiangular_with_poles_conservative.zarr",
    (
        1,
        ERA5_NUM_COARSENED_LEVELS,
        360,
        181,
        True,
    ): "2022-1h-360x181_equiangular_with_poles_conservative.zarr",
    (
        1,
        ERA5_NUM_TOTAL_LEVELS,
        512,
        256,
        False,
    ): "2023_01_10-full_37-1h-512x256_equiangular_conservative.zarr",
    (1, ERA5_NUM_TOTAL_LEVELS, 1440, 721, True): "2022-full_37-1h-0p25deg-chunk-1.zarr-v2",
}

# fmt: off
ERA5_PRESSURE_LEVELS = [
    1, 2, 3, 5, 7, 10, 20, 30, 50, 70, 100, 125, 150, 175, 200, 225, 250,
    300, 350, 400, 450, 500, 550, 600, 650, 700, 750, 775, 800, 825, 850,
    875, 900, 925, 950, 975, 1000
]

SUB_PRESSURE_LEVELS = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]

BASE_DAYS_IN_MONTH = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]

# fmt: on
ERA5_SURFACE_VARIABLES = [
    "2m_temperature",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "mean_sea_level_pressure",
    "sea_surface_temperature",
    # "total_precipitation",
    "total_precipitation_6hr",
]

ERA5_ATMOSPHERIC_VARIABLES = [
    "temperature",
    "u_component_of_wind",
    "v_component_of_wind",
    "geopotential",
    "specific_humidity",
]

ERA5_VARIABLES = ERA5_SURFACE_VARIABLES + ERA5_ATMOSPHERIC_VARIABLES

CONTEXT_VARIABLES = [
    # "toa_incident_solar_radiation",
    "angle_of_sub_gridscale_orography",
    "anisotropy_of_sub_gridscale_orography",
    "slope_of_sub_gridscale_orography",
    "standard_deviation_of_orography",
    "land_sea_mask",
]

# Corresponding atmospheric variables for surface variables
ATM_SURF_VARIABLE_MAPPINGS = {
    "2m_temperature": "temperature",
    "10m_u_component_of_wind": "u_component_of_wind",
    "10m_v_component_of_wind": "v_component_of_wind",
}

DATA_NAN_VALUE = 0.0
DATASET_SPLIT_DATETIMES = dict(
    train_start=datetime.datetime.fromisoformat('1993-01-01T00:00:00Z'),
    train_end=datetime.datetime.fromisoformat('2019-12-31T18:00:00Z'),
    val_start=datetime.datetime.fromisoformat('2020-01-01T00:00:00Z'),
    val_end=datetime.datetime.fromisoformat('2020-12-31T18:00:00Z'),
    test_start=datetime.datetime.fromisoformat('2021-01-01T00:00:00Z'),
    test_end=datetime.datetime.fromisoformat('2021-12-31T18:00:00Z'),
)

# Toy dataset
TOY_DATASET_VARIABLES = ["2m_temperature", "temperature"]
TOY_DATASET_DATES_TRAINING = ("2017-07-01", "2017-09-30")
TOY_DATASET_DATES_VALIDATION = ("2018-07-01", "2018-09-30")
TOY_DATASET_DATES_TEST = ("2019-07-01", "2019-09-30")


def display_available_datasets() -> None:
    r"""Displays available ERA5 datasets on WeatherBench2."""
    print("Available ERA5 datasets configurations:")
    for config in ERA5_AVAILABLE_CONFIGURATIONS:
        time_interval, levels, res_long, res_lat, poles = config
        print(f"  {time_interval}h, {levels} levels, {res_long}x{res_lat}, poles={poles}")


# Mean Earth radius [km]
EARTH_RADIUS = 6371.0088
# Geocentric gravitational constant = G * M_earth [m s^-2]
GEOCENTRIC_GRAV_CONST = 3.986004415e14  # https://iau-a3.gitlab.io/NSFA/NSFA_cbe.html#GME2009

UNITS = {
    "2m_temperature": "K",
    "10m_u_component_of_wind": "m/s",
    "10m_v_component_of_wind": "m/s",
    "mean_sea_level_pressure": "Pa",
    "sea_surface_temperature": "K",
    "total_precipitation": "m",
    "temperature": "K",
    "u_component_of_wind": "m/s",
    "v_component_of_wind": "m/s",
    "geopotential": "m^2/s^2",
    "specific_humidity": "kg/kg",
    "vertical_velocity": "Pa/s",
}

PRETTY_VAR_NAMES = {
    "2m_temperature": "2m temperature",
    "10m_u_component_of_wind": "10m U wind component",
    "10m_v_component_of_wind": "10m V wind component",
    "mean_sea_level_pressure": "Mean sea level pressure",
    "sea_surface_temperature": "Sea surface temperature",
    "temperature": "Temperature",
    "geopotential": "Geopotential",
    "u_component_of_wind": "U component of wind",
    "v_component_of_wind": "V component of wind",
    "specific_humidity": "Specific humidity",
    "total_precipitation": "Total precipitation",
}

# Colors used for line plots
CMAPS_LINE = {
    "2m_temperature": "#FF4500",
    "10m_u_component_of_wind": "#1E90FF",
    "10m_v_component_of_wind": "#1E90FF",
    "mean_sea_level_pressure": "#A9A9A9",
    "sea_surface_temperature": "#FF6347",
    "total_precipitation": "#00BFFF",
    "temperature": "#FF7F50",
    "u_component_of_wind": "#4682B4",
    "v_component_of_wind": "#4682B4",
    "geopotential": "#FFD700",
    "specific_humidity": "#7FFF00",
    "vertical_velocity": "#32CD32",
}

CMAPS_LINE_DEEPMIND = {
    "2m_temperature": {"color": "red", "marker": "*"},
    "10m_u_component_of_wind": {"color": "blue", "marker": "o"},
    "10m_v_component_of_wind": {"color": "green", "marker": "s"},
    "mean_sea_level_pressure": {"color": "cyan", "marker": "+"},
    "sea_surface_temperature": {"color": "orange", "marker": "x"},
    "total_precipitation": {"color": "purple", "marker": "d"},
    "temperature": {"color": "red", "marker": "*"},
    "geopotential": {"color": "magenta", "linestyle": ":"},
    "u_component_of_wind": {"color": "blue", "linestyle": "-.", "marker": "o"},
    "v_component_of_wind": {"color": "green", "linestyle": "-.", "marker": "s"},
    "specific_humidity": {"color": "y", "linestyle": "-."},
}

# Colormaps used for surface plots
CMAPS_SURF = {
    "2m_temperature": cmo.thermal,
    "sea_surface_temperature": cmo.thermal,
    "temperature": cmo.thermal,
    "10m_u_component_of_wind": "seismic_r",
    "10m_v_component_of_wind": "seismic_r",
    "u_component_of_wind": "seismic_r",
    "v_component_of_wind": "seismic_r",
    "mean_sea_level_pressure": cmo.solar,
    "total_precipitation": cmo.oxy,
    "geopotential": cmo.dense,
    "specific_humidity": cmo.rain,
    "vertical_velocity": cmo.matter,
}

if __name__ == '__main__':
    display_available_datasets()

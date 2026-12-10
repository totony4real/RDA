import datetime
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest
import xarray as xr
import zarr
from django_experiment_tracker.models import GitCommit

from rolling_da.appa.data.const import (
    CONTEXT_VARIABLES,
    ERA5_ATMOSPHERIC_VARIABLES,
    ERA5_VARIABLES,
    SUB_PRESSURE_LEVELS,
)
import rolling_da.data.dataset_paths
import rolling_da.data.download_era5
import rolling_da.data.era5_statistics
from rolling_da.appa.data.transforms import StandardizeTransform, read_statistics, write_statistics
from rolling_da.data import ERA5_STATISTICS, STATION_LOCATIONS
from rolling_da.data.dataset_paths import PATHS, dataset_path, set_dataset_path
from rolling_da.data.download_era5 import STORE, download_era5
from rolling_da.data.era5_statistics import era5_statistics
from rolling_da.models import SavedDatasetFile
from rolling_da.utils import saved_dataset_file_path, write_new_file
from rolling_da.data.station_locations import main, paper_order, station_locations

GSOD_HEADER = '"STATION","DATE","LATITUDE","LONGITUDE","ELEVATION","NAME","TEMP"\n'


def _weatherbench_store(path):
    """Write a small store shaped like WeatherBench2's: extra variables, levels and
    times, and static variables without a time dimension."""
    time = pd.date_range('1992-12-31T00', '2022-01-01T18', freq='6h')
    time = time[(time < '1993-01-02') | (time > '2021-12-31')]
    levels = [1, 10] + SUB_PRESSURE_LEVELS
    data = xr.Dataset(coords={
        'time': time, 'level': levels, 'longitude': np.arange(4.0), 'latitude': np.arange(3.0),
    })
    rng = np.random.default_rng(0)
    for name in ERA5_VARIABLES + ['toa_incident_solar_radiation']:
        dims = ('time', 'longitude', 'latitude')
        if name in ERA5_ATMOSPHERIC_VARIABLES:
            dims = ('time', 'level', 'longitude', 'latitude')
        data[name] = dims, rng.random([data.sizes[d] for d in dims], dtype=np.float32)
    for name in CONTEXT_VARIABLES:
        data[name] = ('longitude', 'latitude'), rng.random((4, 3), dtype=np.float32)
    data.chunk({'time': 1}).to_zarr(path, zarr_format=2, consolidated=False)
    return f'file://{path}'


def test_download_era5_keeps_the_paper_selection(tmp_path):
    source = _weatherbench_store(tmp_path/'source.zarr')

    path = download_era5(tmp_path/'out'/STORE, source=source)

    assert path == tmp_path/'out'/STORE
    data = xr.open_zarr(path, consolidated=False)
    assert set(data.data_vars) == set(ERA5_VARIABLES + CONTEXT_VARIABLES)
    assert list(data.level.values) == SUB_PRESSURE_LEVELS
    assert data.time.values[0] == np.datetime64('1993-01-01T00')
    assert data.time.values[-1] == np.datetime64('2021-12-31T18')
    assert data['land_sea_mask'].dims == ('time', 'longitude', 'latitude')
    np.testing.assert_array_equal(
        data['land_sea_mask'].isel(time=0), data['land_sea_mask'].isel(time=-1),
    )
    store = zarr.open_group(path, mode='r')
    assert store['temperature'].chunks == (6, 13, 4, 3)
    assert store['land_sea_mask'].chunks == (6, 4, 3)


def test_download_era5_does_not_overwrite(tmp_path):
    source = _weatherbench_store(tmp_path/'source.zarr')
    download_era5(tmp_path/STORE, source=source)

    with pytest.raises(FileExistsError):
        download_era5(tmp_path/STORE, source=source)


def test_station_locations_keeps_one_row_per_located_station(tmp_path):
    (tmp_path/'06734099999.csv').write_text(
        GSOD_HEADER
        + '"06734099999","2025-01-01","46.6666666","7.8666666","578.57","INTERLAKEN, SZ","30.1"\n'
        + '"06734099999","2025-01-02","46.6666666","7.8666666","578.57","INTERLAKEN, SZ","31.0"\n'
    )
    (tmp_path/'99999900001.csv').write_text(
        GSOD_HEADER + '"99999900001","2025-01-01","","","","NOWHERE","30.1"\n'
    )
    (tmp_path/'27858099999.csv').write_text(
        GSOD_HEADER + '"27858099999","2025-01-01","53.3333333","43.3166666","","SOMEWHERE, RS","30.1"\n'
    )

    stations = station_locations(tmp_path)

    assert stations.to_dicts() == [
        {'STATION': '06734099999', 'LATITUDE': 46.6666666, 'LONGITUDE': 7.8666666, 'ELEVATION': 578.57},
        {'STATION': '27858099999', 'LATITUDE': 53.3333333, 'LONGITUDE': 43.3166666, 'ELEVATION': None},
    ]


def test_station_locations_script_writes_the_paper_format(tmp_path, monkeypatch):
    csv_dir = tmp_path/'gsod'
    csv_dir.mkdir()
    (csv_dir/'06734099999.csv').write_text(
        GSOD_HEADER + '"06734099999","2025-01-01","46.6666666","7.8666666","578.57","INTERLAKEN, SZ","30.1"\n'
    )
    output = tmp_path/'station_locations.csv'
    monkeypatch.setattr('sys.argv', ['station_locations', str(csv_dir), str(output)])

    main()

    assert output.read_text().splitlines()[0] == STATION_LOCATIONS.read_text().splitlines()[0]
    assert output.read_text().splitlines()[1] == '06734099999,46.6666666,7.8666666,578.57'


def test_station_locations_requires_csv_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        station_locations(tmp_path)


def test_the_paper_station_locations_are_in_the_package():
    stations = pl.read_csv(STATION_LOCATIONS, schema_overrides={'STATION': pl.String})

    assert stations.columns == ['STATION', 'LATITUDE', 'LONGITUDE', 'ELEVATION']
    assert stations.height == 11618
    assert stations['STATION'].n_unique() == 11618
    assert stations.select('LATITUDE', 'LONGITUDE').null_count().sum_horizontal().item() == 0


def _gsod_files(csv_dir, stations):
    """Write one Global Summary of the Day file per station, two days each."""
    csv_dir.mkdir(exist_ok=True)
    for row in stations.iter_rows(named=True):
        values = [row['STATION'], row['LATITUDE'], row['LONGITUDE'], row['ELEVATION']]
        values = ['' if value is None else str(value) for value in values]
        line = '"{}","{{}}","{}","{}","{}","NAME, XX","30.1"\n'.format(*values)
        (csv_dir/f'{row["STATION"]}.csv').write_text(
            GSOD_HEADER + line.format('2025-01-01') + line.format('2025-01-02')
        )


def test_station_locations_sorts_ids_as_hexadecimal(tmp_path):
    stations = pl.DataFrame(
        {'STATION': ['B0000000000', '0000000000F', 'a0000000000', '00000000010'],
         'LATITUDE': [1.0, 2.0, 3.0, 4.0], 'LONGITUDE': [1.0, 2.0, 3.0, 4.0], 'ELEVATION': [1.0, 2.0, 3.0, 4.0]},
    )
    _gsod_files(tmp_path, stations)

    assert station_locations(tmp_path)['STATION'].to_list() == [
        '0000000000F', '00000000010', 'a0000000000', 'B0000000000',
    ]


def test_paper_order_rebuilds_the_paper_file_byte_for_byte(tmp_path, monkeypatch):
    paper = pl.read_csv(STATION_LOCATIONS, schema_overrides={'STATION': pl.String})
    _gsod_files(tmp_path/'gsod', paper)
    output = tmp_path/'station_locations.csv'
    monkeypatch.setattr('sys.argv', ['station_locations', str(tmp_path/'gsod'), str(output), '--paper-order'])

    main()

    assert output.read_bytes() == STATION_LOCATIONS.read_bytes()


def test_paper_order_rejects_other_stations():
    paper = pl.read_csv(STATION_LOCATIONS, schema_overrides={'STATION': pl.String})
    stations = paper.sort('STATION')

    paper_order(stations)
    with pytest.raises(ValueError, match="not the paper's"):
        paper_order(stations[1:])
    with pytest.raises(ValueError, match="not the paper's"):
        paper_order(stations.reverse())


def _saved_dataset_file(alt_id, path):
    commit, _ = GitCommit.objects.get_or_create(
        commit_sha='f' * 40,
        defaults={'commit_time': datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC), 'branch': 'main'},
    )
    return SavedDatasetFile.objects.create(
        alt_id=alt_id, name=f'{alt_id} name', path=str(path),
        git_commit_created=commit, git_commit_valid_for=commit,
    )


@pytest.mark.django_db
def test_set_dataset_path_records_an_absolute_path(tmp_path, monkeypatch):
    _saved_dataset_file('ds_85c181cc', '/old/era5.zarr')
    _saved_dataset_file('ds_6c11983d', '/old/stations.csv')
    monkeypatch.chdir(tmp_path)

    recorded = set_dataset_path('ds_85c181cc', 'data/era5.zarr')

    assert recorded == tmp_path/'data'/'era5.zarr'
    assert SavedDatasetFile.objects.get(alt_id='ds_85c181cc').path == str(tmp_path/'data'/'era5.zarr')
    assert dataset_path('ds_85c181cc') == tmp_path/'data'/'era5.zarr'
    assert dataset_path('ds_6c11983d') == Path('/old/stations.csv')


@pytest.mark.django_db
def test_set_dataset_path_records_paths_in_the_repository_relative_to_it():
    _saved_dataset_file('ds_6c11983d', '/old/stations.csv')

    recorded = set_dataset_path('ds_6c11983d', STATION_LOCATIONS)

    assert recorded == STATION_LOCATIONS
    assert SavedDatasetFile.objects.get(alt_id='ds_6c11983d').path == 'rolling_da/data/station_locations.csv'
    assert dataset_path('ds_6c11983d') == STATION_LOCATIONS
    assert saved_dataset_file_path('ds_6c11983d') == STATION_LOCATIONS


@pytest.mark.django_db
def test_dataset_paths_reject_an_unknown_dataset():
    with pytest.raises(ValueError, match='ds_00000000'):
        dataset_path('ds_00000000')
    with pytest.raises(ValueError, match='ds_00000000'):
        set_dataset_path('ds_00000000', '/data')


@pytest.mark.django_db
def test_dataset_paths_script_records_the_map(tmp_path, monkeypatch, capsys):
    _saved_dataset_file('ds_85c181cc', '/old/era5.zarr')
    _saved_dataset_file('ds_6c11983d', '/old/stations.csv')
    monkeypatch.setattr(rolling_da.data.dataset_paths, 'PATHS', {
        'ds_85c181cc': tmp_path/'era5.zarr', 'ds_6c11983d': STATION_LOCATIONS,
    })

    rolling_da.data.dataset_paths.main()

    assert dataset_path('ds_85c181cc') == tmp_path/'era5.zarr'
    assert dataset_path('ds_6c11983d') == STATION_LOCATIONS
    output = capsys.readouterr().out
    assert f'ds_85c181cc -> {tmp_path/"era5.zarr"}  (missing)' in output
    assert f'ds_6c11983d -> {STATION_LOCATIONS}\n' in output


def test_dataset_paths_map_every_saved_dataset_file():
    database = Path(rolling_da.data.dataset_paths.__file__).parents[2]/'db.sqlite3'
    with sqlite3.connect(f'file:{database}?mode=ro', uri=True) as connection:
        alt_ids = {row[0] for row in connection.execute('SELECT alt_id FROM rolling_da_saveddatasetfile')}

    assert set(PATHS) == alt_ids
    assert PATHS['ds_6c11983d'] == STATION_LOCATIONS


@pytest.mark.django_db
def test_station_locations_script_writes_to_the_recorded_path(tmp_path, monkeypatch):
    _saved_dataset_file('ds_6c11983d', tmp_path/'recorded.csv')
    csv_dir = tmp_path/'gsod'
    csv_dir.mkdir()
    (csv_dir/'06734099999.csv').write_text(
        GSOD_HEADER + '"06734099999","2025-01-01","46.6666666","7.8666666","578.57","INTERLAKEN, SZ","30.1"\n'
    )
    monkeypatch.setattr('sys.argv', ['station_locations', str(csv_dir)])

    main()

    assert (tmp_path/'recorded.csv').read_text().splitlines()[1] == '06734099999,46.6666666,7.8666666,578.57'


def test_station_locations_script_does_not_overwrite(tmp_path, monkeypatch):
    csv_dir = tmp_path/'gsod'
    csv_dir.mkdir()
    (csv_dir/'06734099999.csv').write_text(
        GSOD_HEADER + '"06734099999","2025-01-01","46.6666666","7.8666666","578.57","INTERLAKEN, SZ","30.1"\n'
    )
    output = tmp_path/'station_locations.csv'
    output.write_text('existing\n')
    monkeypatch.setattr('sys.argv', ['station_locations', str(csv_dir), str(output)])

    with pytest.raises(FileExistsError):
        main()

    assert output.read_text() == 'existing\n'


@pytest.mark.django_db
def test_download_era5_script_writes_to_the_recorded_path(tmp_path, monkeypatch):
    _saved_dataset_file('ds_85c181cc', tmp_path/STORE)
    written = []
    monkeypatch.setattr(rolling_da.data.download_era5, 'download_era5', written.append)
    monkeypatch.setattr('sys.argv', ['download_era5'])

    rolling_da.data.download_era5.main()

    assert written == [tmp_path/STORE]


def _era5_store(tmp_path):
    """A small ERA5 store, with sea surface temperature missing over part of the grid."""
    path = download_era5(tmp_path/STORE, source=_weatherbench_store(tmp_path/'source.zarr'))
    data = xr.open_zarr(path, consolidated=False).load()
    data['sea_surface_temperature'][..., 0, :] = np.nan
    data['sea_surface_temperature'].encoding.pop('chunks', None)
    path = tmp_path/'era5.zarr'
    data.to_zarr(path, zarr_format=2, consolidated=False)
    return path


def test_era5_statistics_average_grid_means_over_time(tmp_path):
    path = _era5_store(tmp_path)
    data = xr.open_zarr(path, consolidated=False)

    statistics = era5_statistics(path)

    assert set(statistics.data_vars) == set(ERA5_VARIABLES + CONTEXT_VARIABLES)
    assert list(statistics.statistic.values) == ['mean', 'std']
    assert list(statistics.level.values) == SUB_PRESSURE_LEVELS
    for name in ['2m_temperature', 'sea_surface_temperature', 'temperature', 'land_sea_mask']:
        values = data[name].values.astype(np.float64)
        grid_mean = np.nanmean(values, axis=(-2, -1))
        grid_square = np.nanmean(values**2, axis=(-2, -1))
        mean = grid_mean.mean(axis=0)
        std = np.sqrt(grid_square.mean(axis=0) - mean**2)
        assert statistics[name].dtype == np.float32
        assert statistics[name].dims == (('statistic', 'level') if mean.ndim else ('statistic',))
        np.testing.assert_allclose(statistics[name].sel(statistic='mean'), mean, rtol=1e-6)
        np.testing.assert_allclose(statistics[name].sel(statistic='std'), std, rtol=1e-5)
    assert np.isfinite(statistics['sea_surface_temperature']).all()


def test_era5_statistics_keep_only_the_dates(tmp_path):
    path = _era5_store(tmp_path)
    data = xr.open_zarr(path, consolidated=False)

    statistics = era5_statistics(path, start='1993-01-01', end='1993-01-01')

    first_day = data['2m_temperature'].sel(time='1993-01-01').values.astype(np.float64)
    np.testing.assert_allclose(
        statistics['2m_temperature'].sel(statistic='mean'), first_day.mean(axis=(-2, -1)).mean(), rtol=1e-6,
    )


@pytest.mark.django_db
def test_era5_statistics_script_uses_the_recorded_paths_and_does_not_overwrite(tmp_path, monkeypatch):
    path = _era5_store(tmp_path)
    _saved_dataset_file('ds_85c181cc', path)
    _saved_dataset_file('ds_b7d208c8', tmp_path/'stats.csv')
    monkeypatch.setattr('sys.argv', ['era5_statistics'])

    rolling_da.data.era5_statistics.main()

    written = read_statistics(tmp_path/'stats.csv')
    expected = era5_statistics(path)
    xr.testing.assert_identical(written[list(expected.data_vars)], expected)
    with pytest.raises(FileExistsError):
        rolling_da.data.era5_statistics.main()


def test_statistics_csv_round_trips_float32_exactly(tmp_path):
    rng = np.random.default_rng(0)
    statistics = xr.Dataset(
        {
            'temperature': (('statistic', 'level'), rng.normal(size=(2, 3)).astype(np.float32) * 1e5),
            'specific_humidity': (('statistic', 'level'), rng.normal(size=(2, 3)).astype(np.float32) * 1e-7),
            '2m_temperature': ('statistic', np.array([278.38925, 21.420092], dtype=np.float32)),
        },
        coords={'statistic': ['mean', 'std'], 'level': [50, 500, 1000]},
    )

    write_statistics(statistics, tmp_path/'statistics.csv')

    xr.testing.assert_identical(read_statistics(tmp_path/'statistics.csv'), statistics)
    with pytest.raises(FileExistsError):
        write_statistics(statistics, tmp_path/'statistics.csv')


def test_read_statistics_rejects_a_malformed_file(tmp_path):
    (tmp_path/'columns.csv').write_text('variable,mean,std\n2m_temperature,1,2\n')
    (tmp_path/'twice.csv').write_text('variable,level,mean,std\ntemperature,50,1,2\ntemperature,50,3,4\n')

    with pytest.raises(ValueError, match='columns'):
        read_statistics(tmp_path/'columns.csv')
    with pytest.raises(ValueError, match='twice'):
        read_statistics(tmp_path/'twice.csv')


def test_the_paper_era5_statistics_are_in_the_package():
    statistics = read_statistics(ERA5_STATISTICS)

    assert list(statistics.data_vars) == ERA5_VARIABLES + CONTEXT_VARIABLES
    assert list(statistics.level.values) == SUB_PRESSURE_LEVELS
    assert all(statistics[name].dtype == np.float32 for name in statistics.data_vars)
    assert float(statistics['2m_temperature'].sel(statistic='mean')) == np.float32(278.38925)
    transform = StandardizeTransform(
        ERA5_STATISTICS, state_variables=ERA5_VARIABLES, context_variables=CONTEXT_VARIABLES,
        levels=SUB_PRESSURE_LEVELS,
    )
    channels = len(ERA5_VARIABLES) + len(ERA5_ATMOSPHERIC_VARIABLES) * (len(SUB_PRESSURE_LEVELS) - 1)
    assert transform.state_mean.shape == (1, channels, 1, 1)
    assert transform.context_mean.shape == (1, len(CONTEXT_VARIABLES), 1, 1)
    assert (transform.state_std > 0).all() and (transform.context_std > 0).all()


def test_station_locations_reads_files_whose_other_columns_differ(tmp_path):
    (tmp_path/'06734099999.csv').write_text(
        GSOD_HEADER + '"06734099999","2025-01-01","46.6666666","7.8666666","578.57","INTERLAKEN, SZ","30.1"\n'
    )
    (tmp_path/'27858099999.csv').write_text(
        GSOD_HEADER + '"27858099999","2025-01-01","53.3333333","43.3166666","","","not a number"\n'
    )

    assert station_locations(tmp_path)['STATION'].to_list() == ['06734099999', '27858099999']


def test_station_locations_rejects_a_non_hexadecimal_id(tmp_path):
    (tmp_path/'STATIONX.csv').write_text(
        GSOD_HEADER + '"STATIONX","2025-01-01","46.6666666","7.8666666","578.57","INTERLAKEN, SZ","30.1"\n'
    )

    with pytest.raises(pl.exceptions.ComputeError, match="STATIONX"):
        station_locations(tmp_path)


def test_station_locations_keep_each_station_first_row(tmp_path):
    rows = ''.join(
        f'"06734099999","2025-01-{day % 28 + 1:02d}","{latitude}","7.8666666","578.57","INTERLAKEN, SZ","30.1"\n'
        for day, latitude in enumerate([46.5, 47.5, 48.5] * 2000)
    )
    (tmp_path/'06734099999.csv').write_text(GSOD_HEADER + rows)

    assert station_locations(tmp_path)['LATITUDE'].to_list() == [46.5]


def test_write_new_file_leaves_nothing_when_writing_fails(tmp_path):
    def write(file):
        file.write(b'partial')
        raise RuntimeError('interrupted')

    with pytest.raises(RuntimeError, match='interrupted'):
        write_new_file(tmp_path/'out.csv', write)

    assert list(tmp_path.iterdir()) == []


def test_write_new_file_refuses_an_existing_file_without_writing(tmp_path):
    (tmp_path/'out.csv').write_text('existing\n')
    calls = []

    with pytest.raises(FileExistsError):
        write_new_file(tmp_path/'out.csv', calls.append)

    assert calls == []
    assert (tmp_path/'out.csv').read_text() == 'existing\n'
    assert list(tmp_path.iterdir()) == [tmp_path/'out.csv']


def test_write_new_file_writes_the_file(tmp_path):
    write_new_file(tmp_path/'out.csv', lambda file: file.write(b'a,b\n'))

    assert (tmp_path/'out.csv').read_bytes() == b'a,b\n'
    assert list(tmp_path.iterdir()) == [tmp_path/'out.csv']


def test_era5_statistics_script_checks_the_output_before_computing(tmp_path, monkeypatch):
    (tmp_path/'stats.csv').write_text('existing\n')

    def compute(*args, **kwargs):
        raise AssertionError('computed the statistics before checking the output')

    monkeypatch.setattr(rolling_da.data.era5_statistics, 'era5_statistics', compute)
    monkeypatch.setattr('sys.argv', ['era5_statistics', str(tmp_path/'stats.csv'), '--era5', str(tmp_path/'era5.zarr')])

    with pytest.raises(FileExistsError):
        rolling_da.data.era5_statistics.main()

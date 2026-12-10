import datetime
from unittest.mock import Mock

import h5py
import numpy as np
import polars
import pytest
import torch
import xarray as xr

import rolling_da.datasets as datasets
import rolling_da.train
from rolling_da.datasets import ERA5Dataset, ERA5FramesDataset, _ERA5Windows


def write_era5_zarr(path):
    times = np.arange(
        np.datetime64('2020-01-01T00'),
        np.datetime64('2020-01-04T00'),
        np.timedelta64(6, 'h'),
    )
    values = np.arange(len(times) * 2 * 3, dtype=np.float32).reshape(
        len(times), 2, 3,
    )
    xr.Dataset(
        {
            'temperature': (('time', 'latitude', 'longitude'), values),
            'land_sea_mask': (
                ('time', 'latitude', 'longitude'),
                values + 100,
            ),
        },
        coords={
            'time': times,
            'latitude': np.array([-45.0, 45.0]),
            'longitude': np.array([0.0, 120.0, 240.0]),
        },
    ).to_zarr(path, consolidated=False)


def test_era5_dataset_returns_named_strided_trajectory(tmp_path):
    path = tmp_path/'era5.zarr'
    write_era5_zarr(path)
    dataset = ERA5Dataset(
        path,
        {
            'start': datetime.datetime(2020, 1, 1, 0),
            'end': datetime.datetime(2020, 1, 1, 18),
        },
        frame_count=2,
        window_stride=2,
        state_variables=['temperature'],
        context_variables=['land_sea_mask'],
    )

    try:
        assert len(dataset) == 2
        sample = dataset[1]
    finally:
        dataset.close()

    assert set(sample) == {'state', 'context', 'time'}
    assert sample['state'].shape == (2, 1, 2, 3)
    assert sample['context'].shape == (2, 1, 2, 3)
    assert torch.equal(sample['time'][:, 3], torch.tensor([6, 18]))


def test_era5_datamodule_builds_splits_and_subsamples_validation(tmp_path):
    path = tmp_path/'era5.zarr'
    write_era5_zarr(path)
    data_module = ERA5FramesDataset(
        path,
        batch_size=2,
        frame_count=1,
        sample_stride=2,
        start_and_end_datetimes={
            'train_start': datetime.datetime(2020, 1, 1, 0),
            'train_end': datetime.datetime(2020, 1, 1, 18),
            'val_start': datetime.datetime(2020, 1, 2, 0),
            'val_end': datetime.datetime(2020, 1, 2, 18),
            'test_start': datetime.datetime(2020, 1, 3, 0),
            'test_end': datetime.datetime(2020, 1, 3, 18),
        },
        state_variables=['temperature'],
        context_variables=['land_sea_mask'],
        single_validation_batch=True,
    )

    try:
        data_module.setup('fit')
        assert len(data_module.train_dataset) == 4
        assert len(data_module.val_dataset) == 4

        train_batch = next(iter(data_module.train_dataloader()))
        validation_loader = data_module.val_dataloader()
        validation_batch = next(iter(validation_loader))

        assert train_batch['state'].shape == (2, 1, 1, 2, 3)
        assert len(validation_loader) == 1
        assert torch.equal(
            validation_batch['time'][:, 0, 3],
            torch.tensor([0, 12]),
        )

        data_module.setup('test')
        test_batch = next(iter(data_module.test_dataloader()))
        assert torch.equal(test_batch['time'][:, 0, 2], torch.tensor([3, 3]))

        data_module.setup('predict')
        assert len(data_module.predict_dataloader()) == 3
    finally:
        data_module.teardown()


def test_configure_data_module_passes_the_autoencoder_latent_noise(monkeypatch):
    windows_dataset = Mock(return_value=object())
    monkeypatch.setattr(datasets, 'WindowsDataset', windows_dataset)
    parameters = {
        'dataset_window': {
            'train_start': '2020-01-01T00:00:00',
            'train_end': '2020-01-02T00:00:00',
            'val_start': '2020-01-02T00:00:00',
            'val_end': '2020-01-03T00:00:00',
            'test_start': '2020-01-03T00:00:00',
            'test_end': '2020-01-04T00:00:00',
            'frame_count': 4,
            'window_stride': 1,
            'batch_size': 2,
            'num_workers': 0,
            'single_validation_batch': False,
        },
        'dataset_sources': {'forecast_experiment_alt_id': '???'},
    }
    source_paths = {'latent_era5': '/data/latents.h5', 'latent_statistics': '/data/statistics.csv'}

    result = rolling_da.train.configure_data_module(
        parameters, {'autoencoder_latent_noise_level': 0.25}, source_paths,
    )

    assert result is windows_dataset.return_value
    assert windows_dataset.call_args.args[:2] == ('/data/latents.h5', '/data/statistics.csv')
    assert windows_dataset.call_args.kwargs['latent_noise_level'] == 0.25


def test_latent_windows_use_local_indices_and_inclusive_end(tmp_path):
    latent_path = tmp_path/'latents.h5'
    values = np.arange(10 * 512, dtype=np.float32).reshape(10, 512, 1)
    dates = np.column_stack((
        np.full(10, 2021),
        np.ones(10),
        np.ones(10),
        np.arange(10),
    ))
    with h5py.File(latent_path, 'w') as dataset:
        dataset['latents'] = values
        dataset['dates'] = dates
    stats_path = tmp_path/'stats.csv'
    polars.DataFrame({'mean': [0.0], 'std': [1.0]}).write_csv(stats_path)
    dataset = _ERA5Windows(
        latent_path,
        stats_path,
        frame_count=3,
        window_stride=2,
        start_and_end_datetimes={
            'start': datetime.datetime(2021, 1, 1, 2),
            'end': datetime.datetime(2021, 1, 1, 8),
        },
    )

    try:
        first = dataset[0]
        last = dataset.trajectory(2, frame_count=3)
        with pytest.raises(IndexError):
            dataset[3]
    finally:
        dataset.close()

    assert len(dataset) == 3
    assert torch.equal(first['datetime'][:, 3], torch.tensor([2, 4, 6]))
    assert torch.equal(last['datetime'][:, 3], torch.tensor([4, 6, 8]))
    assert first['x'][0, 0, 0, 0] == values[2, 0, 0]

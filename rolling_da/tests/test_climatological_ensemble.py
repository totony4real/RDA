import datetime
from types import SimpleNamespace
from unittest.mock import Mock

import hypothesis
import hypothesis.strategies as st
import numpy as np
import polars
import pytest
import torch
import xarray as xr

import rolling_da.climatological_ensemble as climatological_ensemble
import rolling_da.workflows.climatological_ensemble as workflow
import rolling_da.workflows.decode_trajectory as decode_workflow
from rolling_da.workflows import get_workflow_builder

CHANNELS = 2
TARGET_YEAR = 2021


def trajectory_dates(year, frame_count, stride):
    start = datetime.datetime(year, 1, 21)
    return [
        start + datetime.timedelta(hours=6 * index)
        for index in range(frame_count * stride)
    ]


def write_sources(directory, years, frame_count, stride, mean, std):
    # Each listed year holds one trajectory's dates from January 21; others hold none.
    dates = [
        [date.year, date.month, date.day, date.hour]
        for year in [*years, TARGET_YEAR]
        for date in trajectory_dates(year, frame_count, stride)
    ]
    latents = np.random.default_rng(0).standard_normal(
        (len(dates), 16 * 32, CHANNELS),
    ).astype(np.float32)
    latent_path = directory/'latents.h5'
    xr.Dataset({
        'dates': (('time', 'date_feature'), np.asarray(dates)),
        'latents': (('time', 'position', 'channel'), latents),
    }).to_netcdf(latent_path, engine='h5netcdf')
    statistics_path = directory/'statistics.csv'
    polars.DataFrame({'mean': [mean] * CHANNELS, 'std': [std] * CHANNELS}).write_csv(
        statistics_path,
    )
    return dates, latents, latent_path, statistics_path


def parameters(first_training_year, last_training_year, frame_count, stride):
    return {
        'dataset_window': {
            'train_start': f'{first_training_year}-01-01T00:00:00Z',
            'train_end': f'{last_training_year}-12-31T18:00:00Z',
            'window_stride': stride,
        },
        'dataset_sources': {
            'latent_era5_dataset_alt_id': 'ds_latents',
            'latent_statistics_dataset_alt_id': 'ds_statistics',
        },
        'denoiser_inference': {
            'first_datetime': f'{TARGET_YEAR}-01-21T00:00:00',
            'inference_frame_count': frame_count,
        },
        'autoencoder_checkpoint': {'training_experiment_alt_id': 'exp_autoencoder'},
    }


def patch_database(monkeypatch, experiment, noise_level, latent_path, statistics_path):
    experiments = {
        'exp_ensemble': experiment,
        'exp_autoencoder': {'autoencoder': {'autoencoder_latent_noise_level': noise_level}},
    }
    monkeypatch.setattr(
        climatological_ensemble.rolling_da.utils, 'experiment_alt_id_to_dict', experiments.__getitem__,
    )
    monkeypatch.setattr(
        climatological_ensemble.rolling_da.utils,
        'saved_dataset_file_path',
        {'ds_latents': latent_path, 'ds_statistics': statistics_path}.__getitem__,
    )


@hypothesis.settings(
    max_examples=25, deadline=None,
    suppress_health_check=[hypothesis.HealthCheck.function_scoped_fixture],
)
@hypothesis.given(
    training_years=st.lists(st.booleans(), min_size=1, max_size=4),
    frame_count=st.integers(1, 3),
    stride=st.integers(1, 2),
    mean=st.floats(-2, 2),
    std=st.floats(0.5, 2),
    noise_level=st.floats(0, 0.5),
)
def test_members_are_the_training_years_holding_the_target_dates(
    tmp_path_factory, training_years, frame_count, stride, mean, std, noise_level,
):
    # Member k is the k-th training year holding the whole trajectory, normalized like
    # the latent data module; the target year itself is never a member.
    directory = tmp_path_factory.mktemp('sources')
    first_year = TARGET_YEAR - len(training_years)
    years = [first_year + offset for offset, held in enumerate(training_years) if held]
    dates, latents, latent_path, statistics_path = write_sources(
        directory, years, frame_count, stride, mean, std,
    )
    experiment = parameters(first_year, TARGET_YEAR - 1, frame_count, stride)
    with pytest.MonkeyPatch.context() as monkeypatch:
        patch_database(monkeypatch, experiment, noise_level, latent_path, statistics_path)
        if not years:
            with pytest.raises(ValueError, match='No complete climatological trajectories'):
                climatological_ensemble.climatological_ensemble('exp_ensemble', directory/'out')
            return
        climatological_ensemble.climatological_ensemble('exp_ensemble', directory/'out')

    artifact = torch.load(directory/'out'/'trajectories.pt', weights_only=True)
    timestamps = torch.load(directory/'out'/'timestamps.pt', weights_only=True)
    assert torch.equal(artifact['member_ids'], torch.arange(len(years)))
    block = frame_count * stride
    frames = np.arange(frame_count) * stride
    target_start = len(years) * block
    assert torch.equal(timestamps, torch.tensor(dates)[target_start + frames])
    effective_std = np.sqrt(np.float32(std) ** 2 + np.float32(noise_level) ** 2)
    for member in range(len(years)):
        expected = (latents[member * block + frames] - np.float32(mean)) / effective_std
        expected = torch.as_tensor(expected).reshape(frame_count, 16, 32, CHANNELS)
        torch.testing.assert_close(artifact['analyses'][member], expected)


@hypothesis.settings(
    max_examples=10, deadline=None,
    suppress_health_check=[hypothesis.HealthCheck.function_scoped_fixture],
)
@hypothesis.given(frame_count=st.integers(2, 3))
def test_training_trajectories_must_end_inside_the_training_period(
    tmp_path_factory, frame_count,
):
    # A trajectory starting on train_end's last day but running past it is not a member.
    directory = tmp_path_factory.mktemp('sources')
    dates, _, latent_path, statistics_path = write_sources(
        directory, [TARGET_YEAR - 1], frame_count, 1, 0.0, 1.0,
    )
    experiment = parameters(TARGET_YEAR - 1, TARGET_YEAR - 1, frame_count, 1)
    experiment['dataset_window']['train_end'] = f'{TARGET_YEAR - 1}-01-21T00:00:00Z'
    with pytest.MonkeyPatch.context() as monkeypatch:
        patch_database(monkeypatch, experiment, 0.0, latent_path, statistics_path)
        with pytest.raises(ValueError, match='No complete climatological trajectories'):
            climatological_ensemble.climatological_ensemble('exp_ensemble', directory/'out')


@hypothesis.given(alt_id=st.from_regex(r'exp_[0-9a-f]{8}', fullmatch=True))
def test_workflow_decodes_the_ensemble(alt_id):
    ensemble = Mock()
    context = SimpleNamespace(experiment=SimpleNamespace(alt_id=alt_id), output_dir='out')
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(workflow, 'climatological_ensemble', ensemble)
        sink = get_workflow_builder('climatological_ensemble')(SimpleNamespace(alt_id=alt_id))
        (ensemble_task,) = sink.dependencies
        ensemble_task.function(context)

    assert sink.name == 'decode_trajectory'
    assert sink.function is decode_workflow.run
    assert ensemble_task.name == 'climatological_ensemble'
    ensemble.assert_called_once_with(alt_id, 'out')

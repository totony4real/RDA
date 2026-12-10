import datetime
from types import SimpleNamespace

import h5py
import lightning.pytorch as pl
import numpy as np
import polars
import pytest
from hypothesis import example, given, strategies as st
import torch
import torch.nn as nn
import xarray as xr
from einops import rearrange
from torch.utils.data import DataLoader, Dataset

from rolling_da.appa.data.const import (
    CONTEXT_VARIABLES,
    ERA5_ATMOSPHERIC_VARIABLES,
    ERA5_VARIABLES,
    SUB_PRESSURE_LEVELS,
)
from rolling_da.appa.data.transforms import write_statistics
from rolling_da.appa.observations import ObservationOperator, ObservationSource
from rolling_da.callbacks import LogValidationMetrics
from rolling_da.assimilation import (
    AssimilationModels,
    InferenceConfig,
    SampledObservations,
    Seeds,
    configure_latent_data_module as _configure_latent_data_module,
    configure_physical_data_module as _configure_physical_data_module,
    physical_metadata as _physical_metadata,
)
from rolling_da.filtering import Filter, FilteringData
from rolling_da.prob_path import ElucidatedSchedule, RollingDiffusionFrames
from rolling_da.loggers import CSVLogger
from rolling_da.tests.strategies import MULTIPROCESS, TRAINER


class IdentityAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.noise = 0

    def decode(self, latent, timestamp, context):
        return latent.square()

    def encode(self, physical, timestamp, context):
        return physical.abs().sqrt()


class ZeroClimatology:
    """A climatology of zeros on the test's 2 by 2 grid of 3 channels."""

    def frame(self, date):
        return torch.zeros(4, 3)


class ShrinkDenoiser(nn.Module):
    def __init__(self, prob_path):
        super().__init__()
        self.anchor = nn.Parameter(torch.tensor(0.0), requires_grad=False)
        self.prob_path = prob_path

    def forward(self, x, noise_level, date=None):
        scale = noise_level[(...,) + (None,) * (x.ndim - noise_level.ndim)]
        return x / (1 + scale) + self.anchor


class PhysicalFrames(Dataset):
    def __init__(self, state, context, dates):
        self.state = state
        self.context = context
        self.dates = dates
        self.reads = 0

    def __len__(self):
        return len(self.dates)

    def __getitem__(self, index):
        self.reads += 1
        return {
            'state': self.state[index:index + 1],
            'context': self.context[index:index + 1],
            'time': self.dates[index:index + 1],
        }


class PhysicalDataModule:
    def __init__(self, dataset):
        self.dataset = dataset
        self.teardown_called = False

    def setup(self, stage):
        assert stage == 'validate'
        self.val_dataset = self.dataset

    def val_dataloader(self):
        return DataLoader(self.dataset, batch_size=1)

    def teardown(self, stage):
        assert stage == 'validate'
        self.teardown_called = True


class LatentFrames(Dataset):
    def __init__(self, truth, dates):
        self.truth = truth
        self.dates = dates
        self.reads = 0

    def __len__(self):
        return len(self.dates)

    def __getitem__(self, index):
        self.reads += 1
        return {
            'x': self.truth[index:index + 1],
            'datetime': self.dates[index:index + 1],
        }


def six_hourly_dates(count, start=datetime.datetime(2021, 1, 1)):
    return torch.tensor([
        [date.year, date.month, date.day, date.hour]
        for date in (start + datetime.timedelta(hours=6 * index) for index in range(count))
    ])


def filtering_parameters():
    return {
        'denoiser_inference': {
            'ensemble_size': 2,
            'batch_size': 2,
            'sampling_steps_per_frame': 1,
        },
        'sampler_euler': {},
        'station_observations': {
            'observation_variance': 0.1,
        },
        'mmps': {
            'mmps_coefficient': 1.0,
            'mmps_clip': 0.0,
            'mmps_tweedie_covariance': False,
            'mmps_iterations': 1,
        },
    }


def make_filter(
    output_dir,
    ensemble_size=2,
    observation_mode='stations',
    satellite_masks=None,
    filter_class=Filter,
    frame_count=3,
    checkpoint_policy=None,
    soft_mask=None,
):
    """Build a filter on a 2-by-2 synthetic grid.

    Parameters
    ----------
    output_dir : pathlib.Path
        Task output directory.
    ensemble_size : int, optional
        Number of ensemble members.
    observation_mode : str, optional
        Observation source mode.
    satellite_masks : object, optional
        Satellite mask override.
    filter_class : type, optional
        Filter class to instantiate.
    frame_count : int, optional
        Number of assimilation frames.
    checkpoint_policy : CheckpointPolicy or None, optional
        Checkpoint policy override.
    soft_mask : mapping or None, optional
        Soft-mask parameter group replacing MMPS.

    Returns
    -------
    tuple
        Configured filter, truth, dates, physical data module and latent data module.
    """
    parameters = filtering_parameters()
    if soft_mask is not None:
        parameters.pop('mmps')
        parameters['soft_mask'] = soft_mask
    parameters['denoiser_inference']['ensemble_size'] = ensemble_size
    if observation_mode == 'satellite':
        parameters.pop('station_observations')
    if observation_mode in ('satellite', 'both'):
        parameters['satellite_observations'] = {
            'observation_variance': 0.2,
            'variable_low': 2,
            'variable_high': 2,
            'orbital_altitude': 800,
            'inclination': 75,
            'initial_phase': 0,
            'obs_freq': 60,
            'fov': 5,
        }
    truth = torch.arange(frame_count * 2 * 2 * 3, dtype=torch.float32).reshape(frame_count, 2, 2, 3) / 20
    all_dates = six_hourly_dates(frame_count + 1)
    dates = all_dates[:frame_count]
    physical = truth.square().reshape(frame_count, 4, 3)
    station_indices = torch.tensor([0, 3])
    channel_indices = torch.tensor([0, 1])
    physical_frames = PhysicalFrames(
        rearrange(physical, 'T (H W) C -> T C H W', H=2, W=2),
        torch.zeros(frame_count, 1, 2, 2),
        dates,
    )
    physical_data_module = PhysicalDataModule(physical_frames)
    latent_data_module = PhysicalDataModule(LatentFrames(truth, dates))
    observation_sources = []
    if observation_mode in ('stations', 'both'):
        observation_sources.append(ObservationSource(
            name='station',
            spatial_indices=(station_indices,),
            channel_indices=channel_indices,
            variance=parameters['station_observations']['observation_variance'],
            artifact_metadata={'station_seed': 3},
        ))
    if satellite_masks is not None:
        satellite_indices = satellite_masks
    elif observation_mode in ('satellite', 'both'):
        pattern = ([0], [1, 2], [3])
        satellite_indices = tuple(torch.tensor(pattern[frame % 3]) for frame in range(frame_count))
    else:
        satellite_indices = tuple(
            torch.empty(0, dtype=torch.int64) for _ in dates
        )
    if observation_mode in ('satellite', 'both'):
        observation_sources.append(ObservationSource(
            name='satellite',
            spatial_indices=satellite_indices,
            channel_indices=torch.tensor([2]),
            variance=parameters['satellite_observations']['observation_variance'],
            frame_dependent=True,
            artifact_metadata={
                'parameters': parameters['satellite_observations'],
            },
        ))
    data = FilteringData(
        dates=all_dates,
        assimilation_frame_count=len(dates),
        observation_operator=ObservationOperator(tuple(observation_sources)),
        latent_mean=torch.zeros(3),
        latent_effective_std=torch.ones(3),
        seeds=Seeds(rng_seed=5, start=2021010100),
        physical_data_module=physical_data_module,
        physical_grid_shape=(2, 2),
        physical_channel_count=3,
        context_channel_count=1,
        latent_data_module=latent_data_module,
        latent_shape=(2, 2, 3),
        latitudes=torch.tensor([-45.0, 45.0]),
        longitudes=torch.tensor([0.0, 180.0]),
        climatology=ZeroClimatology(),
    )
    prob_path = ElucidatedSchedule(sigma_min=0.1, sigma_max=1.0, rho=1.0)
    models = AssimilationModels(
        denoiser=ShrinkDenoiser(prob_path),
        autoencoder=IdentityAutoencoder().eval(),
        prob_path=prob_path,
        diffusion_frames=RollingDiffusionFrames(frame_count=3, clean_frame_count=1),
    )
    inference = InferenceConfig(
        ensemble_size=ensemble_size,
        batch_size=parameters['denoiser_inference']['batch_size'],
        frame_count=len(dates),
        first_datetime='2021-01-01T00:00:00',
        rng_seed=0,
        window_sampling_steps=2.0,
        sampling_steps_per_frame=parameters['denoiser_inference']['sampling_steps_per_frame'],
        initial_state_noise_scale=0.01,
    )
    observations = SampledObservations(data.observation_operator, 5, 2021010100)
    module = filter_class(
        models, data, observations, inference, parameters, output_dir,
        checkpoint_policy=checkpoint_policy,
    )
    return module, truth, dates, physical_data_module, latent_data_module


def make_trainer(output_dir, *, devices=1, strategy='auto'):
    return pl.Trainer(
        accelerator='cpu',
        devices=devices,
        strategy=strategy,
        callbacks=[LogValidationMetrics()],
        logger=CSVLogger(
            output_dir,
            name=None,
            flush_logs_every_n_steps=1,
            name_metrics_file='diagnostics.csv',
        ),
        enable_checkpointing=False,
        inference_mode=False,
        use_distributed_sampler=False,
    )


def test_latent_data_module_uses_exact_strided_dates_and_effective_std(tmp_path):
    latent_path = tmp_path/'latents.h5'
    values = np.arange(7 * 512 * 2, dtype=np.float32).reshape(7, 512, 2)
    dates = np.array([
        [2021, 1, 1, 0],
        [2021, 1, 1, 6],
        [2021, 1, 1, 12],
        [2021, 1, 1, 18],
        [2021, 1, 2, 0],
        [2021, 1, 2, 6],
        [2021, 1, 2, 12],
    ])
    with h5py.File(latent_path, 'w') as dataset:
        dataset['latents'] = values
        dataset['dates'] = dates
    stats_path = tmp_path/'stats.csv'
    polars.DataFrame({'mean': [1.0, 2.0], 'std': [3.0, 4.0]}).write_csv(
        stats_path
    )

    (
        selected_dates,
        mean,
        effective_std,
        data_module,
        latent_shape,
    ) = _configure_latent_data_module(
        latent_path,
        stats_path,
        (2021, 1, 1, 0),
        assimilation_frame_count=2,
        extra_date_count=1,
        sample_stride=2,
        latent_noise_level=0.5,
    )

    assert torch.equal(selected_dates, torch.from_numpy(dates[[0, 2, 4]]))
    assert torch.equal(mean, torch.tensor([1.0, 2.0]))
    assert torch.allclose(effective_std, (torch.tensor([3.0, 4.0]) ** 2 + 0.25).sqrt())
    assert latent_shape == (16, 32, 2)

    data_module.setup('validate')
    try:
        assert data_module.val_dataset._dataset is None
        samples = list(data_module.val_dataloader())
        assert torch.equal(
            torch.cat([sample['datetime'][:, 0] for sample in samples]),
            torch.from_numpy(dates[[0, 2]]),
        )
        assert torch.allclose(
            samples[1]['x'][0, 0, 0, 0],
            (torch.from_numpy(values[2, 0]) - mean) / effective_std,
        )
    finally:
        data_module.teardown('validate')


def test_physical_data_module_loads_requested_frames_lazily(tmp_path):
    times = np.arange(
        np.datetime64('2021-01-01T00'),
        np.datetime64('2021-01-01T18'),
        np.timedelta64(6, 'h'),
    )
    data_variables = {}
    statistics = {}
    for name in ERA5_VARIABLES:
        if name in ERA5_ATMOSPHERIC_VARIABLES:
            data_variables[name] = (
                ('time', 'level', 'latitude', 'longitude'),
                np.zeros((3, len(SUB_PRESSURE_LEVELS), 2, 2), dtype=np.float32),
            )
            statistics[name] = (
                ('statistic', 'level'),
                np.stack((
                    np.zeros(len(SUB_PRESSURE_LEVELS)),
                    np.ones(len(SUB_PRESSURE_LEVELS)),
                )),
            )
        else:
            data_variables[name] = (
                ('time', 'latitude', 'longitude'),
                np.zeros((3, 2, 2), dtype=np.float32),
            )
            statistics[name] = ('statistic', np.array([0.0, 1.0]))
    for name in CONTEXT_VARIABLES:
        data_variables[name] = (
            ('time', 'latitude', 'longitude'),
            np.zeros((3, 2, 2), dtype=np.float32),
        )
        statistics[name] = ('statistic', np.array([0.0, 1.0]))

    physical_path = tmp_path/'physical.zarr'
    stats_path = tmp_path/'stats.csv'
    xr.Dataset(
        data_variables,
        coords={
            'time': times,
            'level': SUB_PRESSURE_LEVELS,
            'latitude': [-30.0, 30.0],
            'longitude': [0.0, 120.0],
        },
    ).to_zarr(physical_path, consolidated=False)
    write_statistics(
        xr.Dataset(statistics, coords={'statistic': ['mean', 'std'], 'level': SUB_PRESSURE_LEVELS}),
        stats_path,
    )
    dates = torch.tensor([
        [2021, 1, 1, 0],
        [2021, 1, 1, 12],
    ])

    metadata = _physical_metadata(physical_path)
    data_module = _configure_physical_data_module(
        physical_path, stats_path, dates, sample_stride=2,
    )
    data_module.setup('validate')
    try:
        batches = list(data_module.val_dataloader())
    finally:
        data_module.teardown('validate')

    assert metadata[2:] == (71, 5)
    assert len(batches) == len(dates)
    assert torch.equal(
        torch.cat([batch['time'][:, 0] for batch in batches]), dates,
    )
    assert batches[0]['state'].shape == (1, 1, 71, 2, 2)
    assert batches[0]['context'].shape == (1, 1, 5, 2, 2)


observation_modes = st.sampled_from(['stations', 'satellite', 'both'])


@TRAINER
@given(st.integers(1, 4), observation_modes)
@example(ensemble_size=3, observation_mode='stations')
def test_filter_validation_writes_aggregated_artifacts(tmp_path_factory, ensemble_size, observation_mode):
    tmp_path = tmp_path_factory.mktemp('filter')
    stale = 'station_mask.pt' if observation_mode == 'satellite' else 'satellite_mask.pt'
    torch.save({'stale': True}, tmp_path/stale)
    module, truth, dates, physical_data_module, latent_data_module = make_filter(
        tmp_path, ensemble_size=ensemble_size, observation_mode=observation_mode,
    )
    trainer = make_trainer(tmp_path)

    trainer.validate(module)

    trajectories = torch.load(tmp_path/'trajectories.pt', weights_only=True)
    assert torch.equal(trajectories['member_ids'], torch.arange(ensemble_size))
    assert trajectories['analyses'].shape == (ensemble_size, 3, 2, 2, 3)
    assert torch.isfinite(trajectories['analyses']).all()
    assert torch.equal(torch.load(tmp_path/'timestamps.pt', weights_only=True), dates)
    assert len(module.dates) == len(dates) + 1
    assert not hasattr(module, 'model_dates')
    diagnostics = polars.read_csv(tmp_path/'diagnostics.csv')
    assert diagnostics.height == 3
    assert diagnostics['time_index'].to_list() == [0, 1, 2]
    assert diagnostics['datetime'].to_list() == [
        '2021-01-01T00:00:00+00:00',
        '2021-01-01T06:00:00+00:00',
        '2021-01-01T12:00:00+00:00',
    ]
    assert diagnostics['latent_ensemble_mean_rmse'].is_finite().all()
    assert diagnostics['latent_spread'].is_finite().all()
    assert set((
        'sampling_time_s_min',
        'sampling_time_s_mean',
        'sampling_time_s_max',
    )) <= set(diagnostics.columns)
    assert not (tmp_path/'.filter-rank-0.pt').exists()
    assert not list(tmp_path.glob('.*.tmp'))
    if observation_mode == 'both':
        assert 'stale' not in torch.load(tmp_path/stale, weights_only=True)
    else:
        assert not (tmp_path/stale).exists()
    assert (tmp_path/'station_mask.pt').exists() == (observation_mode != 'satellite')
    assert (tmp_path/'satellite_mask.pt').exists() == (observation_mode != 'stations')
    assert physical_data_module.dataset.reads == len(dates)
    assert latent_data_module.dataset.reads == len(dates)
    assert physical_data_module.teardown_called
    assert latent_data_module.teardown_called
    assert not hasattr(module, 'truth')
    assert not hasattr(module, 'diagnostics')
    assert not hasattr(module, 'satellite_observation_generator')
    assert len(module.history) <= module.diffusion_frames.clean_frame_count


def test_satellite_only_filter_writes_masks_and_diagnostics(tmp_path):
    torch.save({'stale': True}, tmp_path/'station_mask.pt')
    module, _, dates, _, _ = make_filter(
        tmp_path, ensemble_size=2, observation_mode='satellite',
    )
    trainer = make_trainer(tmp_path)

    trainer.validate(module)

    mask = torch.load(tmp_path/'satellite_mask.pt', weights_only=True)
    assert [len(indices) for indices in mask['satellite_indices']] == [1, 2, 1]
    assert torch.equal(mask['channel_indices'], torch.tensor([2]))
    assert torch.equal(mask['timestamps'], dates)
    assert not (tmp_path/'station_mask.pt').exists()
    diagnostics = polars.read_csv(tmp_path/'diagnostics.csv')
    assert diagnostics.height == len(dates)
    assert 'observation_residual_rmse' in diagnostics.columns
    assert 'satellite_residual_rmse' in diagnostics.columns
    assert 'station_residual_rmse' not in diagnostics.columns


def test_satellite_filter_rejects_empty_swaths(tmp_path):
    empty_masks = tuple(
        torch.empty(0, dtype=torch.int64) for _ in range(3)
    )

    with pytest.raises(ValueError, match='contains no physical grid cells'):
        make_filter(
            tmp_path,
            observation_mode='satellite',
            satellite_masks=empty_masks,
        )


def test_idle_rank_uses_placeholder_physical_dataloader(tmp_path):
    module, _, dates, _, _ = make_filter(tmp_path, ensemble_size=1)
    module._trainer = SimpleNamespace(
        global_rank=1,
        world_size=2,
        is_global_zero=False,
        strategy=SimpleNamespace(broadcast=lambda value, src=0: value, root_device=torch.device('cpu')),
    )

    batches = list(module.val_dataloader())

    assert len(batches) == len(dates)
    module.on_validation_start()
    assert module.ensemble_batches == []


@pytest.mark.slow
@MULTIPROCESS
@given(st.integers(1, 4), observation_modes)
@example(ensemble_size=3, observation_mode='both')
def test_filter_is_invariant_to_rank_sharding(tmp_path_factory, ensemble_size, observation_mode):
    tmp_path = tmp_path_factory.mktemp('sharding')
    outputs = []
    diagnostics_outputs = []
    for devices in (1, 2):
        output_dir = tmp_path/f'{devices}-devices'
        module, _, _, _, _ = make_filter(
            output_dir, ensemble_size=ensemble_size, observation_mode=observation_mode,
        )
        trainer = make_trainer(
            output_dir,
            devices=devices,
            strategy='ddp_spawn' if devices > 1 else 'auto',
        )
        trainer.validate(module)
        outputs.append(torch.load(
            output_dir/'trajectories.pt', weights_only=True,
        ))
        diagnostics_outputs.append(polars.read_csv(
            output_dir/'diagnostics.csv',
        ))

    assert torch.equal(outputs[0]['member_ids'], outputs[1]['member_ids'])
    assert torch.equal(outputs[0]['analyses'], outputs[1]['analyses'])
    for column in (
        'latent_ensemble_mean_rmse',
        'latent_spread',
        'observation_residual_rmse',
        'station_residual_rmse',
        'satellite_residual_rmse',
    ):
        if column not in diagnostics_outputs[0].columns:
            continue
        assert np.allclose(
            diagnostics_outputs[0][column], diagnostics_outputs[1][column],
        )

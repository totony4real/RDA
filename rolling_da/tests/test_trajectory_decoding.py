import math

import hypothesis
import hypothesis.strategies as st
import lightning.pytorch as pl
import polars
import pytest
import torch
import torch.nn as nn
import xarray as xr
import zarr
from torch.utils.data import DataLoader, Dataset

from rolling_da.assimilation import CheckpointPolicy, parameters_hash, resume_checkpoint
from rolling_da.callbacks import LogValidationMetrics
from rolling_da.cobalt import TaskPreempted
from rolling_da.loggers import CSVLogger
from rolling_da.tests import strategies
import rolling_da.trajectory_decoding as trajectory_decoding
from rolling_da.trajectory_decoding import DecodeTrajectory, _metric_values


class PhysicalFrames(Dataset):
    def __init__(self, timestamps):
        self.timestamps = timestamps

    def __len__(self):
        return len(self.timestamps)

    def __getitem__(self, index):
        return {
            'state': torch.zeros(1, 71, 2, 2),
            'context': torch.zeros(1, 5, 2, 2),
            'time': self.timestamps[index:index + 1],
        }


class PhysicalDataModule:
    def __init__(self, timestamps):
        self.dataset = PhysicalFrames(timestamps)
        self.torn_down = False

    def setup(self, stage):
        assert stage == 'validate'

    def val_dataloader(self):
        return DataLoader(self.dataset, batch_size=1, shuffle=False)

    def teardown(self, stage):
        assert stage == 'validate'
        self.torn_down = True


class ExpandAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.tensor(0.0), requires_grad=False)

    def decode(self, latent, timestamp, context):
        return latent[..., :1].expand(-1, -1, 71) + self.anchor


def test_metric_values_include_energy_score():
    ensemble = torch.tensor([[0.0], [2.0]])
    metrics = _metric_values(ensemble, torch.tensor([1.0]))

    assert metrics == {
        'rmse': 0.0,
        'spread': 1.0,
        'bias': 0.0,
        'energy_score': 0.5,
        # Fair CRPS: mean |X - y| minus half the mean |X - X'| over distinct pairs.
        'crps': 0.0,
    }


SOURCE_ALT_IDS = {
    'physical_era5': 'ds_physical',
    'physical_statistics': 'ds_physical_statistics',
    'latent_era5': 'ds_latent',
    'latent_statistics': 'ds_latent_statistics',
}


def decoded_experiment(model_group, local_stride, model_stride):
    """Build parameters for a decoded experiment and its referenced models.

    Parameters
    ----------
    model_group : str
        Sampled model parameter group.
    local_stride, model_stride : int
        Local and model dataset strides.

    Returns
    -------
    tuple
        Decoded experiment parameters and referenced experiment parameters.
    """
    parameters = {
        'autoencoder_checkpoint': {
            'training_experiment_alt_id': 'exp_autoencoder', 'training_checkpoint': 'last',
        },
        'dataset_sources': {
            f'{name}_dataset_alt_id': alt_id for name, alt_id in SOURCE_ALT_IDS.items()
        },
        'dataset_window': {'window_stride': local_stride},
    }
    experiments = {'exp_autoencoder': {'autoencoder': {}}}
    if model_group is not None:
        parameters[model_group] = {
            'training_experiment_alt_id': 'exp_model', 'training_checkpoint': 'last',
        }
        experiments['exp_model'] = {
            'autoencoder_checkpoint': {'training_experiment_alt_id': 'exp_autoencoder'},
            'dataset_sources': {
                'latent_statistics_dataset_alt_id': SOURCE_ALT_IDS['latent_statistics'],
            },
            'dataset_window': {'window_stride': model_stride},
        }
    return parameters, experiments


def patch_database(monkeypatch, tmp_path, experiments):
    paths = {alt_id: tmp_path/alt_id for alt_id in SOURCE_ALT_IDS.values()}

    def experiment(alt_id):
        try:
            return experiments[alt_id]
        except KeyError:
            raise ValueError(f'Experiment with {alt_id=} does not exist') from None

    monkeypatch.setattr(trajectory_decoding.rolling_da.utils, 'experiment_alt_id_to_dict', experiment)
    monkeypatch.setattr(trajectory_decoding.rolling_da.utils, 'saved_dataset_file_path', paths.__getitem__)
    return {name: paths[alt_id] for name, alt_id in SOURCE_ALT_IDS.items()}


@hypothesis.settings(suppress_health_check=[hypothesis.HealthCheck.function_scoped_fixture])
@hypothesis.given(
    model_group=st.sampled_from([None, *trajectory_decoding.MODEL_GROUPS]),
    local_stride=st.integers(1, 1000),
    model_stride=st.integers(1, 1000),
)
def test_decoding_config_takes_stride_from_sampled_model(
    tmp_path, model_group, local_stride, model_stride,
):
    # The sampled model's training experiment sets the stride; a climatological
    # ensemble, which samples none, gives its own.
    parameters, experiments = decoded_experiment(model_group, local_stride, model_stride)
    with pytest.MonkeyPatch.context() as monkeypatch:
        source_paths = patch_database(monkeypatch, tmp_path, experiments)
        config = trajectory_decoding.decoding_config('exp_decoded', parameters)
    assert config.window_stride == (local_stride if model_group is None else model_stride)
    assert config.autoencoder_alt_id == 'exp_autoencoder'
    assert config.source_paths == source_paths


def test_decoding_config_rejects_both_model_groups(monkeypatch, tmp_path):
    parameters, experiments = decoded_experiment('denoiser_checkpoint', 1, 1)
    parameters['diffda_checkpoint'] = parameters['denoiser_checkpoint']
    patch_database(monkeypatch, tmp_path, experiments)
    with pytest.raises(ValueError, match='at most one'):
        trajectory_decoding.decoding_config('exp_decoded', parameters)


@pytest.mark.parametrize('model_group', [None, 'denoiser_checkpoint'])
def test_decoding_config_rejects_retired_groups(monkeypatch, tmp_path, model_group):
    parameters, experiments = decoded_experiment(model_group, 1, 1)
    parameters['denoiser_inference_test'] = {}
    patch_database(monkeypatch, tmp_path, experiments)
    with pytest.raises(ValueError, match='retired'):
        trajectory_decoding.decoding_config('exp_decoded', parameters)


def test_decoding_config_requires_local_stride_without_a_model(monkeypatch, tmp_path):
    parameters, experiments = decoded_experiment(None, 1, 1)
    del parameters['dataset_window']
    patch_database(monkeypatch, tmp_path, experiments)
    with pytest.raises(ValueError, match='dataset_window->window_stride'):
        trajectory_decoding.decoding_config('exp_decoded', parameters)


def test_decoding_config_checks_latent_statistics_against_the_model(monkeypatch, tmp_path):
    parameters, experiments = decoded_experiment('diffda_checkpoint', 1, 1)
    experiments['exp_model']['dataset_sources']['latent_statistics_dataset_alt_id'] = 'ds_physical'
    patch_database(monkeypatch, tmp_path, experiments)
    with pytest.raises(ValueError, match='latent statistics differ'):
        trajectory_decoding.decoding_config('exp_decoded', parameters)


@pytest.mark.parametrize('devices', [1, 2])
def test_decode_trajectory_writes_physical_zarr_and_diagnostics(
    tmp_path, devices,
):
    timestamps = torch.tensor([
        [2021, 1, 1, 0],
        [2021, 1, 1, 6],
    ])
    analyses = torch.tensor([
        [[[[0.0], [0.0]], [[0.0], [0.0]]],
         [[[1.0], [1.0]], [[1.0], [1.0]]]],
        [[[[2.0], [2.0]], [[2.0], [2.0]]],
         [[[3.0], [3.0]], [[3.0], [3.0]]]],
    ])
    data_module = PhysicalDataModule(timestamps)
    module = DecodeTrajectory(
        ExpandAutoencoder(),
        analyses,
        torch.tensor([0, 1]),
        timestamps,
        torch.zeros(1),
        torch.ones(1),
        data_module,
        torch.tensor([-30.0, 30.0]),
        torch.tensor([0.0, 180.0]),
        torch.full((1, 71, 1, 1), 10.0),
        torch.full((1, 71, 1, 1), 2.0),
        tmp_path,
        decode_batch_size=1,
        parameters_digest=parameters_hash({}),
    )
    trainer = pl.Trainer(
        accelerator='cpu',
        devices=devices,
        strategy='ddp_spawn' if devices > 1 else 'auto',
        callbacks=[LogValidationMetrics()],
        logger=CSVLogger(
            tmp_path,
            name=None,
            flush_logs_every_n_steps=1,
            name_metrics_file='diagnostics.live.csv',
        ),
        enable_checkpointing=False,
        use_distributed_sampler=False,
    )

    trainer.validate(module)

    store = zarr.open_group(tmp_path/'decoded_trajectories.zarr', mode='r')
    assert store.attrs['complete'] is True
    assert store['analyses'].shape == (2, 2, 71, 2, 2)
    assert store['truth'].shape == (2, 71, 2, 2)
    assert torch.equal(
        torch.from_numpy(store['analyses'][:, 0, 0, 0, 0]),
        torch.tensor([10.0, 14.0]),
    )
    assert torch.equal(
        torch.from_numpy(store['truth'][:, 0, 0, 0]),
        torch.tensor([10.0, 10.0]),
    )
    with xr.open_zarr(tmp_path/'decoded_trajectories.zarr') as dataset:
        assert dataset['analyses'].dims == (
            'member', 'time', 'channel', 'latitude', 'longitude',
        )
        assert dataset.sizes == {
            'member': 2,
            'time': 2,
            'channel': 71,
            'latitude': 2,
            'longitude': 2,
        }
    diagnostics = polars.read_csv(tmp_path/'diagnostics.csv')
    assert diagnostics.height == 2 * 72
    assert diagnostics.columns == sorted(diagnostics.columns)
    assert not (tmp_path/'checkpoint').exists()
    aggregate = diagnostics.filter(
        (polars.col('time_index') == 0)
        & (polars.col('space') == 'standardized')
    ).row(0, named=True)
    assert aggregate['rmse'] == 1.0
    assert aggregate['spread'] == 1.0
    assert aggregate['bias'] == 1.0
    # Members 0 and 2 against truth 0 over 71 x 2 x 2 values: the energy score uses
    # the 2-norm over the whole field, so it is sqrt(284) (1 - 1/2).
    assert aggregate['energy_score'] == pytest.approx(math.sqrt(71 * 2 * 2) / 2)
    assert aggregate['crps'] == 0.0
    physical = diagnostics.filter(
        (polars.col('time_index') == 0)
        & (polars.col('channel_index') == 0)
    ).row(0, named=True)
    assert physical['rmse'] == 2.0
    assert physical['spread'] == 2.0
    assert physical['bias'] == 2.0
    # One channel: members 10 and 14 against truth 10 over 2 x 2 cells, so distances
    # of 0 and 8 to the truth and 8 between members: 4 - 8/4 = 2.
    assert physical['energy_score'] == pytest.approx(2.0)
    assert physical['crps'] == 0.0
    if devices == 1:
        assert data_module.torn_down


def decode(output_dir, analyses, timestamps, policy, ckpt_path=None):
    module = DecodeTrajectory(
        ExpandAutoencoder(),
        analyses,
        torch.arange(len(analyses)),
        timestamps,
        torch.zeros(1),
        torch.ones(1),
        PhysicalDataModule(timestamps),
        torch.tensor([-30.0, 30.0]),
        torch.tensor([0.0, 180.0]),
        torch.full((1, 71, 1, 1), 10.0),
        torch.full((1, 71, 1, 1), 2.0),
        output_dir,
        decode_batch_size=1,
        parameters_digest=parameters_hash({}),
        checkpoint_policy=policy,
    )
    trainer = pl.Trainer(
        accelerator='cpu',
        devices=1,
        callbacks=[LogValidationMetrics()],
        logger=CSVLogger(
            output_dir, name=None, flush_logs_every_n_steps=1,
            name_metrics_file='diagnostics.live.csv',
        ),
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        inference_mode=True,
        use_distributed_sampler=False,
    )
    trainer.validate(module, ckpt_path=ckpt_path)


@strategies.TRAINER
@hypothesis.given(
    frame_count=st.integers(2, 5),
    member_count=st.integers(1, 3),
    data=st.data(),
)
def test_preempted_decoding_resumes_to_the_uninterrupted_outputs(
    tmp_path_factory, frame_count, member_count, data,
):
    # Interrupting after any set of frames before the last and rerunning until done
    # gives the same store and diagnostics as one uninterrupted run.
    stops = data.draw(st.sets(st.integers(0, frame_count - 2)), label='stops')
    timestamps = torch.tensor([[2021, 1, 1 + index // 4, 6 * (index % 4)] for index in range(frame_count)])
    analyses = torch.randn(member_count, frame_count, 2, 2, 1)
    reference_dir = tmp_path_factory.mktemp('reference')
    resumed_dir = tmp_path_factory.mktemp('resumed')
    decode(reference_dir, analyses, timestamps, CheckpointPolicy(seconds_until_stop=lambda: None))

    policy = CheckpointPolicy(
        seconds_until_stop=lambda: None, interrupt=stops.__contains__,
    )
    preemptions = 0
    while True:
        try:
            decode(
                resumed_dir, analyses, timestamps, policy,
                ckpt_path=resume_checkpoint(resumed_dir, {}),
            )
            break
        except TaskPreempted:
            # The rerun starts after the frame it stopped at, so never stops there again.
            preemptions += 1
    assert preemptions == len(stops)
    assert not (resumed_dir/'checkpoint').exists()

    reference = zarr.open_group(reference_dir/'decoded_trajectories.zarr', mode='r')
    resumed = zarr.open_group(resumed_dir/'decoded_trajectories.zarr', mode='r')
    assert resumed.attrs.asdict() == reference.attrs.asdict()
    for name in ('analyses', 'truth', 'time', 'member'):
        assert (resumed[name][...] == reference[name][...]).all()
    assert polars.read_csv(resumed_dir/'diagnostics.csv').equals(
        polars.read_csv(reference_dir/'diagnostics.csv')
    )

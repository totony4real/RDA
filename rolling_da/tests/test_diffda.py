"""Properties of step 11: DiffDA training data, the conditioned model and Train.loss."""
import datetime
from types import SimpleNamespace

import h5py
import zarr
import pytest
import torch
import torch.nn as nn
from hypothesis import assume, given, settings, strategies as st

import rolling_da.appa.diffusion
import rolling_da.datasets
import rolling_da.train
from rolling_da import diffda
from rolling_da.appa.nn.vit import ViDiT
from rolling_da.forecast import finish_forecast
from rolling_da.prob_path import (
    ElucidatedSchedule,
    RollingDiffusionFrames,
    UniformDiffusionFrames,
    configure_diffusion_frames,
)
from rolling_da.tests.strategies import TRAINER, synthetic_date, write_synthetic_sources
from rolling_da.tests.test_forecast import Run, forecast_cases, valid


@pytest.fixture(scope='module')
def sources(tmp_path_factory):
    return write_synthetic_sources(tmp_path_factory.mktemp('sources'))


def iso(index):
    return synthetic_date(index).isoformat()


@st.composite
def diffda_cases(draw):
    case = draw(forecast_cases())
    first = draw(st.integers(case['context'], 6))
    return {**case, 'lead': 1, 'members': 1, 'first': first, 'last': first + draw(st.integers(1, 8))}


def splits_for(case, boundary):
    first, last = case['first'] + 1, case['last'] + 1  # Target frames.
    return {
        'train_start': iso(first), 'train_end': iso(boundary),
        'val_start': iso(boundary + 1), 'val_end': iso(last),
        'test_start': iso(last), 'test_end': iso(last),
    }


def forecast_pairs(sources, run_dir, case):
    """Run a lead-1 forecast and its sink.

    Parameters
    ----------
    sources : SyntheticSources
        Synthetic dataset paths.
    run_dir : pathlib.Path
        Forecast run directory.
    case : mapping
        Forecast test case.

    Returns
    -------
    tuple
        Forecast run and DiffDA source.
    """
    run = Run(sources, case, run_dir)
    run.__enter__()
    run.run_all()
    finish_forecast(run.setup, run.setup.store_path.parent)
    source = diffda.forecast_source(
        {'dataset_sources': {'forecast_experiment_alt_id': 'exp_assimilation'}}, run_dir,
    )
    return run, source


@TRAINER
@given(diffda_cases(), st.data())
def test_forecast_pairs_line_up_with_the_latent_dataset(sources, tmp_path_factory, case, data):
    assume(valid(case))
    run, source = forecast_pairs(sources, tmp_path_factory.mktemp('pairs'), case)
    try:
        boundary = data.draw(st.integers(case['first'] + 1, case['last']), label='train end')
        module = diffda.ForecastPairsDataset(source, splits_for(case, boundary), batch_size=2)
        module.setup('fit')
        frame = datetime.timedelta(hours=6)
        seen = []
        with h5py.File(source.data.latent_path) as latents:
            for split in ('train', 'val'):
                dataset = getattr(module, f'{split}_dataset')
                for index in range(len(dataset)):
                    item = dataset[index]
                    position = dataset.positions[index]
                    target = datetime.datetime(*item['datetime'][0].tolist())
                    init = datetime.datetime(*source.data.init_dates[position].tolist())
                    # The target frame is one frame after the initial time, its context's end.
                    assert target - init == frame
                    in_train = target <= synthetic_date(boundary)
                    assert in_train == (split == 'train')
                    truth_index = source.data.init_indices[position] + 1
                    truth = (torch.as_tensor(latents['latents'][truth_index]) - source.data.latent_mean) / source.data.latent_effective_std
                    truth = truth.float().reshape(16, 32, -1)
                    # The skip connection round-trips: forecast plus scaled residual is the truth.
                    recovered = item['condition'][0] + source.residual_scale * item['x'][0]
                    assert torch.allclose(recovered, truth, atol=1e-5)
                    seen.append(position)
        assert sorted(seen) == sorted(set(seen))

        # The in-memory pairs are exactly the store's forecasts and the latent frames,
        # whatever the order of the positions.
        positions = data.draw(st.permutations(range(len(source.data.init_indices))), label='positions')
        pairs = diffda.ForecastPairs(source, positions)
        store = zarr.open_group(source.store_path, mode='r')['forecasts']
        with h5py.File(source.data.latent_path) as latents:
            for index, position in enumerate(positions):
                item = pairs[index]
                assert torch.equal(item['condition'][0], torch.as_tensor(store[position, 0, 0]))
                truth_index = source.data.init_indices[position] + 1
                truth = (torch.as_tensor(latents['latents'][truth_index]) - source.data.latent_mean) / source.data.latent_effective_std
                assert torch.allclose(pairs.truths[index], truth.float().reshape(16, 32, -1))
    finally:
        run.__exit__(None, None, None)


@TRAINER
@given(diffda_cases())
def test_diffda_refuses_differently_normalized_training_data(sources, tmp_path_factory, case):
    assume(valid(case))
    run, source = forecast_pairs(sources, tmp_path_factory.mktemp('statistics'), case)
    try:
        statistics = sources.paths['latent_statistics']
        diffda.check_latent_statistics(source, statistics, 0.0)
        with pytest.raises(ValueError, match='latent statistics differ'):
            diffda.check_latent_statistics(source, statistics, 0.5)
    finally:
        run.__exit__(None, None, None)


# The model ------------------------------------------------------------------------


def small_vidit(cond_channels):
    return ViDiT(
        in_channels=3, blanket_size=1, shape=(16, 32), cond_channels=cond_channels, mod_features=16,
        hid_channels=32, hid_blocks=1, attention_heads=2, patch_size=(1, 4, 4),
    )


@given(st.integers(0, 2**32), st.floats(0.1, 3.0))
# Building a ViDiT can take longer than Hypothesis's 200 ms default on a first call.
@settings(deadline=None)
def test_the_condition_is_used(seed, shift):
    torch.manual_seed(seed)
    model = small_vidit(3).eval()
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(2, 1, 16, 32, 3, generator=generator)
    t = torch.rand(2, 1, generator=generator) + 0.1
    date = torch.tensor([[[2021, 3, 1, 6]], [[2021, 7, 1, 18]]])
    condition = torch.randn(2, 1, 16, 32, 3, generator=generator)
    with torch.no_grad():
        first = model(x, t, date, condition=condition)
        second = model(x, t, date, condition=condition + shift)
    assert not torch.equal(first, second)


class RecordingBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.kwargs = []

    def forward(self, x, noise, **kwargs):
        self.kwargs.append(kwargs)
        return x


@given(st.integers(0, 2**32))
def test_the_denoiser_passes_the_condition_through_unchanged(seed):
    backbone = RecordingBackbone()
    denoiser = rolling_da.appa.diffusion.Denoiser(backbone, ElucidatedSchedule())
    generator = torch.Generator().manual_seed(seed)
    condition = torch.randn(1, 1, 16, 32, 3, generator=generator)
    denoiser(torch.randn(1, 1, 16, 32, 3, generator=generator), torch.ones(1, 1), date=None, condition=condition)
    assert backbone.kwargs[-1]['condition'] is condition


# Train.loss -------------------------------------------------------------------------


class RecordingModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, x, noise_level, **kwargs):
        self.calls.append(kwargs)
        return x * 0.5


def reference_loss(module, batch):
    """Calculate the prior unconditioned training loss for comparison.

    Parameters
    ----------
    module : Train
        Training module.
    batch : mapping
        Unconditioned batch.

    Returns
    -------
    tuple of torch.Tensor
        Mean reference loss and per-frame mean squared errors.
    """
    x = batch['x']
    t_global = torch.rand(x.shape[0], dtype=x.dtype, device=x.device)
    t = module.diffusion_frames.batch_t(t_global)
    noise_level = module.prob_path.noise_level(t)
    noise = module.diffusion_frames.sample_noise(noise_level, x.shape, dtype=x.dtype, device=x.device)
    xhat = module.model(x + noise, noise_level, date=batch['datetime'])
    loss_per_frame, mse_per_frame = module.diffusion_frames.loss(module.prob_path, noise_level, x, xhat)
    return loss_per_frame.mean(), mse_per_frame


frames_kinds = st.sampled_from(['uniform', 'rolling'])


@given(st.integers(0, 2**32), st.integers(1, 3), st.integers(2, 4), frames_kinds)
def test_unconditioned_training_loss_is_unchanged(seed, batch_size, frame_count, kind):
    frames = UniformDiffusionFrames(frame_count) if kind == 'uniform' else RollingDiffusionFrames(frame_count, 1)
    module = rolling_da.train.Train({}, RecordingModel(), ElucidatedSchedule(), frames)
    generator = torch.Generator().manual_seed(seed)
    batch = {
        'x': torch.randn(batch_size, frame_count, 16, 32, 3, generator=generator),
        'datetime': torch.tensor([[2021, 1, 1, 0]]).repeat(batch_size, frame_count, 1),
    }
    torch.manual_seed(seed)
    expected_loss, expected_mse = reference_loss(module, batch)
    torch.manual_seed(seed)
    actual = module.loss(batch, 0)
    assert torch.equal(actual['loss'], expected_loss)
    assert torch.equal(actual['mse_per_frame'], expected_mse)
    assert all('condition' not in call for call in module.model.calls)


@given(st.integers(0, 2**32))
def test_conditioned_training_passes_the_condition(seed):
    module = rolling_da.train.Train({}, RecordingModel(), ElucidatedSchedule(), UniformDiffusionFrames(1))
    generator = torch.Generator().manual_seed(seed)
    condition = torch.randn(2, 1, 16, 32, 3, generator=generator)
    batch = {
        'x': torch.randn(2, 1, 16, 32, 3, generator=generator),
        'condition': condition,
        'datetime': torch.tensor([[[2021, 1, 1, 6]]]).repeat(2, 1, 1),
    }
    module.loss(batch, 0)
    assert module.model.calls[-1]['condition'] is condition


# Configuration ---------------------------------------------------------------------


@given(st.integers(1, 4), st.booleans())
def test_diffda_needs_a_one_frame_uniform_window(frame_count, rolling):
    parameters = {'dataset_window': {'frame_count': frame_count}, 'dataset_sources': {'forecast_experiment_alt_id': 'exp_forecast'}}
    if rolling and frame_count >= 2:
        parameters['rolling_diffusion_frames'] = {'clean_frame_frac': 0.5, 'noise_clean_frames': False}
    frames = configure_diffusion_frames(parameters)
    if frame_count == 1 and isinstance(frames, UniformDiffusionFrames):
        rolling_da.train.check_diffda_frames(parameters, frames)
    else:
        with pytest.raises(ValueError, match='frame_count 1'):
            rolling_da.train.check_diffda_frames(parameters, frames)


@given(st.booleans())
def test_the_data_module_is_chosen_by_the_forecast_experiment(with_source):
    parameters = {'dataset_window': {
        'train_start': iso(0), 'train_end': iso(10), 'val_start': iso(11), 'val_end': iso(20),
        'test_start': iso(21), 'test_end': iso(30), 'frame_count': 1, 'window_stride': 1,
        'batch_size': 2, 'num_workers': 0, 'single_validation_batch': False,
    }}
    if with_source:
        parameters['dataset_sources'] = {'forecast_experiment_alt_id': 'exp_forecast'}
    else:
        parameters['dataset_sources'] = {'forecast_experiment_alt_id': '???'}
    sentinel = object()
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(diffda, 'forecast_source', lambda parameters, run_dir=None: sentinel)
        monkeypatch.setattr(diffda, 'check_latent_statistics', lambda *args: None)
        monkeypatch.setattr(diffda, 'ForecastPairsDataset', lambda source, *args, **kwargs: ('pairs', source))
        monkeypatch.setattr(rolling_da.datasets, 'WindowsDataset', lambda *args, **kwargs: ('windows',))
        module = rolling_da.train.configure_data_module(
            parameters, {'autoencoder_latent_noise_level': 0.0},
            {'latent_era5': 'latents.h5', 'latent_statistics': 'statistics.csv'},
        )
    assert module == (('pairs', sentinel) if with_source else ('windows',))

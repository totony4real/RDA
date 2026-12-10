"""Autoencoder training, ERA5 encoding and latent statistics on synthetic data."""
import math
from types import SimpleNamespace

import h5py
import hypothesis
import hypothesis.strategies as st
import lightning.pytorch as pl
import numpy as np
import polars
import pytest
import torch
from torch.utils.data import DataLoader

import rolling_da.autoencoder_training as training
import rolling_da.latent_encoding as encoding
import rolling_da.workflows.autoencoder as workflow
from rolling_da.appa.data.const import SUB_PRESSURE_LEVELS
from rolling_da.appa.losses import AELoss
from rolling_da.appa.nn.cae import conv_ae
from rolling_da.tests.strategies import (
    CONTEXT_CHANNELS,
    DATE_COUNT,
    LATITUDES,
    LONGITUDES,
    PHYSICAL_CHANNELS,
    TRAINER,
    examples,
    synthetic_date,
    write_synthetic_sources,
)
from rolling_da.workflows import get_workflow_builder


def tiny_autoencoder(noise_level=0.0):
    """An autoencoder for the synthetic 8 x 16 grid."""
    torch.manual_seed(0)
    return conv_ae(
        name='cae_test',
        in_channels=PHYSICAL_CHANNELS,
        context_channels=CONTEXT_CHANNELS,
        lat_channels=2,
        hid_channels=(4, 8),
        hid_blocks=(1, 1),
        shape=(len(LATITUDES), len(LONGITUDES)),
        resize=2,
        saturation='softclip2',
        noise_level=noise_level,
        stride=2,
        pixel_shuffle=True,
        periodic_lon=True,
    )


@pytest.fixture(scope='module')
def sources(tmp_path_factory):
    directory = tmp_path_factory.mktemp('sources')
    # The statistics file is float32, like the real ERA5 statistics, so standardized
    # states are too.
    return write_synthetic_sources(directory)


@hypothesis.given(schedule_steps=st.integers(1, 10**6), step=st.integers(0, 2*10**6))
def test_linear_decay_falls_from_one_to_zero(schedule_steps, step):
    decay = training.linear_decay(schedule_steps)
    assert decay(0) == 1
    assert decay(schedule_steps) == 0
    assert 0 <= decay(step) <= 1
    assert decay(step) == pytest.approx(max(0.0, 1 - step/schedule_steps))
    assert decay(step + 1) <= decay(step)


@hypothesis.settings(deadline=None)
@hypothesis.given(
    states=st.integers(1, 40), pixels=st.integers(1, 6), channels=st.integers(1, 4),
    chunk=st.integers(1, 12), subchunk=st.integers(1, 5), seed=st.integers(0, 2**16),
)
def test_latent_statistics_are_the_channel_mean_and_population_std(
    tmp_path_factory, states, pixels, channels, chunk, subchunk, seed,
):
    # Any chunking gives the statistics of every state and pixel; float32 sums differ
    # from float64 only by rounding.
    latents = np.random.default_rng(seed).normal(1.0, 2.0, size=(states, pixels, channels)).astype(np.float32)
    path = tmp_path_factory.mktemp('latents')/'latents.h5'
    with h5py.File(path, 'w') as file:
        file['latents'] = latents
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(encoding, 'STATISTICS_CHUNK', chunk)
        patch.setattr(encoding, 'STATISTICS_SUBCHUNK', subchunk)
        mean, std = encoding.latent_statistics(path)
    flat = latents.reshape(-1, channels).astype(np.float64)
    np.testing.assert_allclose(mean.numpy(), flat.mean(axis=0), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(std.numpy(), flat.std(axis=0), rtol=1e-3, atol=1e-4)

    csv_path = path.with_suffix('.csv')
    encoding.write_latent_statistics(mean, std, csv_path)
    table = polars.read_csv(csv_path)
    assert table.columns == ['channel_index', 'mean', 'std']
    assert table['channel_index'].to_list() == list(range(channels))
    np.testing.assert_array_equal(table['mean'].to_numpy().astype(np.float32), mean.numpy())
    np.testing.assert_array_equal(table['std'].to_numpy().astype(np.float32), std.numpy())


@hypothesis.settings(max_examples=examples(10), deadline=None)
@hypothesis.given(
    first=st.integers(0, DATE_COUNT - 1), count=st.integers(1, 6), interrupted_after=st.integers(0, 5),
)
def test_encoding_holds_each_state_encoded_and_resumes(
    sources, tmp_path_factory, first, count, interrupted_after,
):
    with pytest.MonkeyPatch.context() as monkeypatch:
        check_encoding(sources, tmp_path_factory, monkeypatch, first, count, interrupted_after)


def check_encoding(sources, tmp_path_factory, monkeypatch, first, count, interrupted_after):
    last = min(first + count, DATE_COUNT) - 1
    start, end = synthetic_date(first), synthetic_date(last)
    era5, statistics = sources.paths['physical_era5'], sources.paths['physical_statistics']
    autoencoder = tiny_autoencoder().eval()
    output = tmp_path_factory.mktemp('encoding')/'latents.h5'

    # Write two rows at a time, and fail partway, as a killed job would.
    monkeypatch.setattr(encoding, 'WRITE_EVERY', 2)
    partial = output.with_name(output.name + '.partial')
    if interrupted_after < last - first + 1:
        encode = autoencoder.encode
        calls = []

        def failing_encode(*args):
            if len(calls) == interrupted_after:
                raise RuntimeError('interrupted')
            calls.append(None)
            return encode(*args)
        monkeypatch.setattr(autoencoder, 'encode', failing_encode)
        with pytest.raises(RuntimeError, match='interrupted'):
            encoding.encode_era5(autoencoder, era5, statistics, start, end, output, device='cpu', num_workers=0)
        monkeypatch.setattr(autoencoder, 'encode', encode)
        assert not output.exists()
        with h5py.File(partial, 'r') as file:
            assert int(file.attrs['rows_written']) == interrupted_after - interrupted_after % 2
    encoding.encode_era5(autoencoder, era5, statistics, start, end, output, device='cpu', num_workers=0)

    dataset = training.physical_dataset(era5, statistics, start, end)
    with h5py.File(output, 'r') as file, torch.no_grad():
        assert file['latents'].shape == (len(dataset), *(lambda h, w, c: (h*w, c))(*autoencoder.latent_shape))
        assert int(file.attrs['rows_written']) == len(dataset)
        for index in range(len(dataset)):
            state, context, time = training.flatten({k: v[None] for k, v in dataset[index].items()})
            np.testing.assert_array_equal(file['latents'][index], autoencoder.encode(state, time, context)[0].numpy())
            date = synthetic_date(first + index)
            assert file['dates'][index].tolist() == [date.year, date.month, date.day, date.hour]
    assert not partial.exists()


@TRAINER
@hypothesis.given(
    epochs=st.integers(1, 2), steps_per_epoch=st.integers(1, 2), accumulation=st.integers(1, 2),
    interval=st.integers(1, 3),
)
def test_training_decays_over_the_epochs_and_saves_the_best_weights(
    sources, tmp_path_factory, epochs, steps_per_epoch, accumulation, interval,
):
    era5, statistics = sources.paths['physical_era5'], sources.paths['physical_statistics']
    # Batches of two states, whole steps per epoch.
    states = 2*accumulation*steps_per_epoch
    steps = epochs*steps_per_epoch
    train_dataset = training.physical_dataset(era5, statistics, synthetic_date(0), synthetic_date(states - 1))
    val_dataset = training.physical_dataset(era5, statistics, synthetic_date(32), synthetic_date(47), num_samples=4)
    loss = AELoss('mse', N_lat=len(LATITUDES), N_lon=len(LONGITUDES), level_weighting=True, levels=SUB_PRESSURE_LEVELS)
    module = training.AutoencoderTraining(
        tiny_autoencoder(noise_level=0.01), loss,
        learning_rate=1e-3, weight_decay=0.0, betas=(0.9, 0.99, 0.99), precondition_frequency=2,
        max_precondition_size=64, merge_dims=False, latent_l2_weight=0.0,
    )
    path = tmp_path_factory.mktemp('train')/'best.pth'
    saver = training.SaveBestWeights(path)
    seen = []

    class RecordValidation(pl.callbacks.Callback):
        def on_validation_end(self, trainer, pl_module):
            seen.append((trainer.global_step, trainer.callback_metrics['val_loss'].item()))
    trainer = pl.Trainer(
        accelerator='cpu', devices=1, max_epochs=epochs, accumulate_grad_batches=accumulation,
        gradient_clip_val=1.0, val_check_interval=interval*accumulation, check_val_every_n_epoch=None,
        num_sanity_val_steps=0, logger=False, enable_checkpointing=False, enable_progress_bar=False,
        enable_model_summary=False, callbacks=[RecordValidation(), saver],
    )
    trainer.fit(
        module,
        train_dataloaders=DataLoader(train_dataset, batch_size=2, shuffle=True),
        val_dataloaders=DataLoader(val_dataset, batch_size=2),
    )
    assert trainer.global_step == steps
    # The learning rate falls linearly to zero at the last step of the last epoch.
    assert trainer.optimizers[0].param_groups[0]['lr'] == 0
    # Validation follows every `interval` optimizer steps, across epochs.
    assert [step for step, _ in seen] == list(range(interval, steps + 1, interval))
    if not seen:
        assert not path.exists()
        return
    assert saver.best == min(value for _, value in seen)
    # The file loads into a fresh autoencoder: the downstream tasks' format.
    restored = tiny_autoencoder()
    restored.load_state_dict(torch.load(path, weights_only=True))
    # When the last validation followed the last step and was the best, the file
    # holds the final weights.
    if seen[-1] == (steps, saver.best):
        for name, value in module.autoencoder.state_dict().items():
            torch.testing.assert_close(restored.state_dict()[name], value, rtol=0, atol=0)


@hypothesis.given(losses=st.lists(st.floats(0, 10, width=32), min_size=1, max_size=8))
def test_best_weights_are_saved_only_on_improvement(tmp_path_factory, losses):
    path = tmp_path_factory.mktemp('best')/'best.pth'
    saver = training.SaveBestWeights(path)
    module = SimpleNamespace(autoencoder=torch.nn.Linear(1, 1, bias=False))
    saved = []
    for index, value in enumerate(losses):
        module.autoencoder.weight.data.fill_(index)
        trainer = SimpleNamespace(sanity_checking=False, is_global_zero=True, callback_metrics={'val_loss': torch.tensor(value)})
        saver.on_validation_end(trainer, module)
        if value < min(losses[:index], default=math.inf):
            saved.append(index)
    assert saver.best == min(losses)
    assert torch.load(path, weights_only=True)['weight'].item() == saved[-1]
    restored = training.SaveBestWeights(path)
    restored.load_state_dict(saver.state_dict())
    assert restored.best == saver.best


@pytest.mark.parametrize('best, last_checkpoint, encoding_done, statistics_done', [
    (best, last, enc, stats)
    for best in (False, True) for last in (False, True) for enc in (False, True) for stats in (False, True)
])
def test_workflow_skips_only_what_is_done_downstream_of_skipped_tasks(
    tmp_path, monkeypatch, best, last_checkpoint, encoding_done, statistics_done,
):
    monkeypatch.setattr(workflow, 'RUN_DIR', tmp_path)
    run_dir = tmp_path/'exp_autoencoder'
    for present, path in (
        (best, run_dir/'train'/'checkpoints'/training.BEST_WEIGHTS_NAME),
        (last_checkpoint, run_dir/'train'/'checkpoints'/'last.ckpt'),
        (encoding_done, run_dir/'encode'/workflow.ENCODING_NAME),
        (statistics_done, run_dir/'latent_statistics'/workflow.STATISTICS_NAME),
    ):
        if present:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
    statistics = get_workflow_builder('autoencoder')(SimpleNamespace(alt_id='exp_autoencoder'))
    (encode,) = statistics.dependencies
    (train,) = encode.dependencies
    assert [train.name, encode.name, statistics.name] == ['train', 'encode', 'latent_statistics']
    assert train.skip == (best and not last_checkpoint)
    assert encode.skip == (train.skip and encoding_done)
    assert statistics.skip == (encode.skip and statistics_done)

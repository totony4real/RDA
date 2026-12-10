"""Properties of training checkpoints, preemption, resume, loss means and validation seeding."""
import math
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import lightning.pytorch as pl
import polars
import pytest
import torch
import torch.nn as nn
from hypothesis import given, strategies as st

from rolling_da.assimilation import CheckpointPolicy
from rolling_da.callbacks import (
    TRAINING_CHECKPOINT_EVERY_MINUTES,
    LogStats,
    LossMeans,
    TrainingCheckpointer,
    TrainingLossSample,
    steps_per_row,
)
from rolling_da.cobalt import TaskPreempted
from rolling_da.prob_path import RectifiedSchedule, UniformDiffusionFrames
from rolling_da.tests.strategies import TRAINER
from rolling_da.train import Train, configure_logger, configure_trainer

FRAMES = 2


class TinyDenoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Linear(1, 1)

    def forward(self, x, noise_level, date=None):
        return self.backbone(x.unsqueeze(-1)).squeeze(-1)


class Windows(torch.utils.data.Dataset):
    def __init__(self, count, seed):
        self.x = torch.randn(count, FRAMES, 1, 2, 3, generator=torch.Generator().manual_seed(seed))

    def __len__(self):
        return len(self.x)

    def __getitem__(self, index):
        return {'x': self.x[index], 'datetime': torch.zeros(FRAMES, 4, dtype=torch.int64)}


class Data(pl.LightningDataModule):
    def __init__(self, train_batches, batch_size):
        super().__init__()
        self.train = Windows(train_batches * batch_size, seed=0)
        self.val = Windows(2 * batch_size, seed=1)
        self.batch_size = batch_size

    def train_dataloader(self):
        return torch.utils.data.DataLoader(self.train, batch_size=self.batch_size, shuffle=True)

    def val_dataloader(self):
        return torch.utils.data.DataLoader(self.val, batch_size=self.batch_size)


def parameters(accumulate, epochs):
    return {
        'optimizer': {'learning_rate': 1e-2, 'weight_decay': 0.0},
        'optimizer_adamw': {'beta_1': 0.9, 'beta_2': 0.99},
        'trainer': {
            'precision': '32-true',
            'accumulate_grad_batches': accumulate,
            'gradient_clip_value': 0,
            'max_epochs': epochs,
        },
    }


class StepClock:
    """Clock that reads the trainer's optimizer step.

    Every step takes one unit and a save none, so a deadline or backstop names a step.
    """

    def __init__(self):
        self.trainer = None

    def __call__(self):
        return 0 if self.trainer is None else self.trainer.global_step


class RecordWeightsAt(pl.Callback):
    def __init__(self, step):
        self.step = step
        self.weights = None

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if trainer.global_step == self.step and self.weights is None:
            self.weights = {k: v.clone() for k, v in pl_module.state_dict().items()}


class RecordSaves(pl.Callback):
    """The step of every save to the checkpointer's path, and the timings it starts with.

    Lightning's default ModelCheckpoint (this trainer has no other) also saves, to
    another path; only the checkpointer's saves count.

    Parameters
    ----------
    checkpointer : TrainingCheckpointer
        Checkpointer whose saves are recorded.
    """

    def __init__(self, checkpointer):
        self.checkpointer = checkpointer
        self.saved_steps = []
        self.start_durations = None

    def on_fit_start(self, trainer, pl_module):
        save_checkpoint = trainer.save_checkpoint

        def recording_save(filepath, *args, **kwargs):
            if Path(filepath) == self.checkpointer.path:
                self.saved_steps.append(trainer.global_step)
            return save_checkpoint(filepath, *args, **kwargs)

        trainer.save_checkpoint = recording_save

    def on_train_start(self, trainer, pl_module):
        self.start_durations = list(self.checkpointer.checkpointer.rule.durations)


def fit(output_dir, case, *, stop_after=None, record_at=None, ckpt_path=None):
    """Fit the real ``Train`` module; return the trainer, recorders and outcome.

    ``stop_after`` puts the deadline one step past that step, so the save rule (each
    step lasts one clock unit) saves and stops right after it.

    Parameters
    ----------
    output_dir : pathlib.Path
        Output directory.
    case : mapping
        Generated training settings.
    stop_after : int or None, optional
        Step after which to simulate preemption.
    record_at : int or None, optional
        Step at which to record weights.
    ckpt_path : str or path-like or None, optional
        Training checkpoint to resume.

    Returns
    -------
    types.SimpleNamespace
        Trainer, recorders and preemption outcome.
    """
    pl.seed_everything(0, verbose=False)
    params = parameters(case['accumulate'], case['epochs'])
    clock = StepClock()
    checkpointer = TrainingCheckpointer(
        output_dir/'checkpoints'/'last.ckpt',
        CheckpointPolicy(
            checkpoint_every=case['backstop'],
            seconds_until_stop=lambda: None if stop_after is None else stop_after + 1,
            clock=clock,
        ),
    )
    weights = RecordWeightsAt(record_at)
    saves = RecordSaves(checkpointer)
    trainer = configure_trainer(
        params, 'cpu', 1, 1,
        logger=configure_logger(output_dir, ckpt_path),
        callbacks=[LogStats(rows=case['rows']), checkpointer, saves, weights],
    )
    clock.trainer = trainer
    module = Train(params, TinyDenoiser(), RectifiedSchedule(), UniformDiffusionFrames(FRAMES))
    try:
        trainer.fit(module, datamodule=Data(case['batches'], 2), ckpt_path=ckpt_path)
        preempted = False
    except TaskPreempted:
        preempted = True
    return SimpleNamespace(trainer=trainer, weights=weights, saves=saves, preempted=preempted)


@st.composite
def training_cases(draw):
    case = {
        'batches': draw(st.integers(2, 5)),
        'accumulate': draw(st.integers(1, 3)),
        'epochs': draw(st.integers(1, 2)),
        'rows': draw(st.integers(1, 6)),
        'backstop': draw(st.one_of(st.none(), st.integers(1, 4))),
    }
    case['total'] = case['epochs'] * math.ceil(case['batches'] / case['accumulate'])
    case['stop'] = draw(st.integers(1, case['total'] - 1)) if case['total'] > 1 else None
    return case


def interval_steps(case):
    every = steps_per_row(case['total'], case['rows'])
    return [step for step in range(1, case['total'] + 1) if step % every == 0]


def expected_saves(total, backstop):
    """Calculate expected checkpoint save steps.

    Parameters
    ----------
    total : int
        Total optimizer steps.
    backstop : int or None
        Backstop interval in clock units, or None to disable.

    Returns
    -------
    list of int
        First step, backstop saves and end-of-training save.
    """
    saves, last = [], None
    for step in range(1, total):
        if last is None or (backstop is not None and step - last >= backstop):
            saves.append(step)
            last = step
    return saves + [total]


def training_steps(output_dir):
    metrics = polars.read_csv(output_dir/'metrics.csv')
    if 'loss' not in metrics.columns:
        return metrics, []
    return metrics, metrics.filter(polars.col('loss').is_not_null())['step'].to_list()


def callback_state(checkpoint):
    (state,) = [value for key, value in checkpoint['callbacks'].items() if 'TrainingCheckpointer' in key]
    return state


@TRAINER
@given(training_cases())
def test_walltime_stop_saves_the_step_and_resume_finishes_the_schedule(tmp_path_factory, case):
    if case['stop'] is None:
        return
    reference_dir, stopped_dir = tmp_path_factory.mktemp('reference'), tmp_path_factory.mktemp('stopped')
    reference = fit(reference_dir, case, record_at=case['stop'])
    assert not reference.preempted

    stopped = fit(stopped_dir, case, stop_after=case['stop'])
    assert stopped.preempted
    assert stopped.saves.saved_steps[-1] == case['stop']
    checkpoint_path = stopped_dir/'checkpoints'/'last.ckpt'
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    # Saved right after an optimizer step, with no partial accumulation leaking in.
    assert checkpoint['global_step'] == case['stop']
    for key, value in reference.weights.weights.items():
        assert torch.equal(checkpoint['state_dict'][key], value), key
    # The measured step durations travel in the checkpoint ...
    durations = [1.0] * min(case['stop'], CheckpointPolicy.window)
    assert callback_state(checkpoint)['timings']['durations'] == durations

    # ... and a resumed run starts with them. Resuming finishes exactly the scheduled
    # number of optimizer steps; one more would make OneCycleLR raise.
    resumed = fit(stopped_dir, case, ckpt_path=checkpoint_path)
    assert not resumed.preempted
    assert resumed.saves.start_durations == durations
    assert resumed.trainer.global_step == case['total']
    assert torch.load(checkpoint_path, weights_only=False)['global_step'] == case['total']
    # Metrics continue across the resume: every interval once, none repeated.
    assert training_steps(stopped_dir)[1] == interval_steps(case)


@TRAINER
@given(training_cases())
def test_checkpoints_follow_the_backstop_and_the_end_of_training(tmp_path_factory, case):
    output_dir = tmp_path_factory.mktemp('backstop')
    run = fit(output_dir, case)
    assert not run.preempted
    assert run.saves.saved_steps == expected_saves(case['total'], case['backstop'])
    # last.ckpt holds the finished weights, which `training_checkpoint: last` loads.
    checkpoint = torch.load(output_dir/'checkpoints'/'last.ckpt', weights_only=False)
    assert checkpoint['global_step'] == case['total']
    for key, value in run.trainer.lightning_module.state_dict().items():
        assert torch.equal(checkpoint['state_dict'][key], value), key


@TRAINER
@given(training_cases())
def test_training_rows_are_written_at_interval_steps(tmp_path_factory, case):
    output_dir = tmp_path_factory.mktemp('rows')
    fit(output_dir, case)
    metrics, steps = training_steps(output_dir)
    assert steps == interval_steps(case)
    if steps:
        assert all(f'rmse_per_frame_{i}' in metrics.columns for i in range(FRAMES))
    assert metrics['val_loss'].drop_nulls().len() == case['epochs']


@given(st.integers(1, 10**6), st.integers(1, 1000))
def test_steps_per_row_spreads_about_that_many_rows(total, rows):
    every = steps_per_row(total, rows)
    assert every >= 1
    if total >= rows:
        # Rounding keeps the row count within a factor of 2 of the target.
        assert rows / 2 <= total // every <= 2 * rows
    else:
        assert every == 1


@given(st.integers(1, 10**4), st.integers(1, 1000))
def test_training_loss_sample_interval_follows_rows(total, rows):
    callback = TrainingLossSample('unused.pt', rows=rows)
    callback.on_train_start(SimpleNamespace(estimated_stepping_batches=total), None)
    assert callback.every_n_train_steps == steps_per_row(total, rows)


def test_intervals_need_exactly_one_of_steps_and_rows():
    for kwargs in ({}, {'every_n_train_steps': 2, 'rows': 3}, {'every_n_train_steps': 0}):
        with pytest.raises(ValueError):
            LogStats(**kwargs)
        with pytest.raises(ValueError):
            TrainingLossSample('unused.pt', **kwargs)
    with pytest.raises(ValueError):
        steps_per_row(float('inf'), 10)


@given(st.one_of(st.none(), st.floats(0, 600)))
def test_backstop_defaults_to_the_method_unless_the_environment_sets_it(minutes):
    environment = {} if minutes is None else {'ROLLING_DA_CHECKPOINT_EVERY': str(minutes)}
    with patch.dict(os.environ, environment, clear=False):
        if minutes is None:
            os.environ.pop('ROLLING_DA_CHECKPOINT_EVERY', None)
        training = TrainingCheckpointer('unused.ckpt').checkpointer.policy.checkpoint_every
        assimilation = CheckpointPolicy.from_environment().checkpoint_every
    if minutes is None:
        assert training == TRAINING_CHECKPOINT_EVERY_MINUTES * 60
        assert assimilation == 60 * 60
    elif minutes == 0:
        assert training is None and assimilation is None
    else:
        assert training == assimilation == pytest.approx(minutes * 60)


# Loss means ----------------------------------------------------------------


@st.composite
def ranked_batches(draw):
    """Draw per-sample losses and MSEs grouped into batches and ranks.

    Parameters
    ----------
    draw : callable
        Hypothesis strategy draw function.

    Returns
    -------
    object
        Generated ranked batches.
    """
    ranks = draw(st.integers(1, 3))
    sizes = draw(st.lists(st.lists(st.integers(1, 4), min_size=1, max_size=3), min_size=ranks, max_size=ranks))
    seed = draw(st.integers(0, 2**32 - 1))
    return sizes, seed


class SumOver:
    """Strategy whose ``reduce`` sums every simulated rank's contribution.

    Parameters
    ----------
    contributions : sequence
        Simulated contributions from all ranks.
    """

    def __init__(self, contributions):
        self.contributions = contributions

    def reduce(self, tensor, reduce_op):
        assert reduce_op == 'sum'
        return sum(self.contributions)


class Capture:
    def reduce(self, tensor, reduce_op):
        self.tensor = tensor
        return tensor


@given(ranked_batches())
def test_means_are_over_samples_and_rmse_is_root_of_mean_mse(case):
    sizes, seed = case
    generator = torch.Generator().manual_seed(seed)
    total = sum(sum(rank) for rank in sizes)
    losses = torch.rand(total, FRAMES, generator=generator, dtype=torch.float64)
    mses = torch.rand(total, FRAMES, generator=generator, dtype=torch.float64)
    means, start = [], 0
    for rank in sizes:
        rank_means = LossMeans()
        for size in rank:
            loss_per_frame = losses[start:start + size].mean(0)
            rank_means.add({
                'loss': loss_per_frame.mean(),
                'loss_per_frame': loss_per_frame,
                'mse_per_frame': mses[start:start + size].mean(0),
            }, size, seconds=1.0)
            start += size
        means.append(rank_means)
    contributions = []
    for rank_means in means:
        capture = Capture()
        rank_means.reduce(capture, '', 'seconds')
        contributions.append(capture.tensor)

    metrics = means[0].reduce(SumOver(contributions), '', 'seconds')

    assert metrics['loss'] == pytest.approx(losses.mean().item())
    assert metrics['seconds'] == pytest.approx(1.0)
    for frame in range(FRAMES):
        assert metrics[f'loss_per_frame_{frame}'] == pytest.approx(losses[:, frame].mean().item())
        assert metrics[f'rmse_per_frame_{frame}'] == pytest.approx(mses[:, frame].mean().sqrt().item())


# Validation seeding ----------------------------------------------------------


@given(st.integers(0, 2**32 - 1), st.integers(0, 100))
def test_validation_noise_is_fixed_per_batch_and_leaves_training_noise_alone(seed, batch_index):
    module = Train({}, TinyDenoiser(), RectifiedSchedule(), UniformDiffusionFrames(FRAMES))
    batch = Windows(2, seed)[0]
    batch = {key: value[None] for key, value in batch.items()}

    torch.manual_seed(seed)
    first = module.validation_step(batch, batch_index)
    after_first = torch.rand(4)
    second = module.validation_step(batch, batch_index)
    torch.manual_seed(seed)
    untouched = torch.rand(4)

    assert torch.equal(first['loss'], second['loss'])
    assert torch.equal(first['t'], second['t'])
    assert torch.equal(after_first, untouched)

from types import SimpleNamespace
from unittest.mock import Mock
from unittest.mock import patch

import lightning.pytorch as pl
import polars
import pytest
import torch

from rolling_da.callbacks import (
    EMAWeightAveraging,
    LearningRateFinder,
    LogValidationMetrics,
    TrainingLossSample,
)


def test_training_loss_sample_saves_first_sample_at_log_interval(tmp_path):
    path = tmp_path/'training_loss_sample.pt'
    callback = TrainingLossSample(path, every_n_train_steps=2)
    trainer = SimpleNamespace(global_step=1, is_global_zero=True)
    # Frames are (B, T, H, W, C), saved as they are.
    batch = {
        'x': torch.arange(2 * 2 * 3 * 4 * 2.0).reshape(2, 2, 3, 4, 2),
        'datetime': torch.arange(16).reshape(2, 2, 4),
    }
    outputs = {
        'xt': batch['x'] + 1,
        'xhat': (batch['x'] + 2).requires_grad_(),
        't': torch.tensor([[0.1, 0.2], [0.3, 0.4]]),
        't_global': torch.tensor([0.2, 0.4]),
    }

    callback.on_train_batch_end(trainer, None, outputs, batch, 0)
    assert not path.exists()

    trainer.global_step = 2
    callback.on_train_batch_end(trainer, None, outputs, batch, 1)

    artifact = torch.load(path, weights_only=True)
    assert set(artifact) == {'x', 'xt', 'xhat', 't', 't_global', 'datetime'}
    assert artifact['x'].shape == (1, 2, 3, 4, 2)
    assert torch.equal(artifact['x'], batch['x'][:1])
    assert torch.equal(artifact['xt'], outputs['xt'][:1])
    assert torch.equal(artifact['xhat'], outputs['xhat'][:1])
    assert torch.equal(artifact['t'], outputs['t'][:1])
    assert torch.equal(artifact['t_global'], outputs['t_global'][:1])
    assert torch.equal(artifact['datetime'], batch['datetime'][:1])
    assert not artifact['xhat'].requires_grad
    assert not path.with_suffix('.pt.tmp').exists()


def test_training_loss_sample_supports_batch_without_datetime(tmp_path):
    path = tmp_path/'training_loss_sample.pt'
    callback = TrainingLossSample(path, every_n_train_steps=1)
    trainer = SimpleNamespace(global_step=1, is_global_zero=True)
    x = torch.zeros(1, 2, 1, 1, 1)

    callback.on_train_batch_end(trainer, None, {
        'xt': x,
        'xhat': x,
        't': torch.zeros(1, 2),
        't_global': torch.zeros(1),
    }, {'x': x}, 0)

    assert set(torch.load(path, weights_only=True)) == {
        'x', 'xt', 'xhat', 't', 't_global',
    }


def test_training_loss_sample_skips_duplicate_step_and_nonzero_rank(tmp_path):
    path = tmp_path/'training_loss_sample.pt'
    callback = TrainingLossSample(path, every_n_train_steps=1)
    trainer = SimpleNamespace(global_step=1, is_global_zero=False)
    batch = {
        'x': torch.zeros(1, 1, 1, 1, 1),
        'datetime': torch.zeros(1, 1, 4),
    }
    outputs = {
        'xt': torch.ones_like(batch['x']),
        'xhat': torch.ones_like(batch['x']),
        't': torch.ones(1, 1),
        't_global': torch.ones(1),
    }

    callback.on_train_batch_end(trainer, None, outputs, batch, 0)
    assert not path.exists()

    trainer.is_global_zero = True
    callback.on_train_batch_end(trainer, None, outputs, batch, 0)
    outputs['xhat'].fill_(2)
    callback.on_train_batch_end(trainer, None, outputs, batch, 1)

    assert torch.equal(torch.load(path, weights_only=True)['xhat'], torch.ones_like(batch['x']))


def test_log_validation_metrics_logs_global_zero_outputs():
    callback = LogValidationMetrics()
    logger = Mock()
    outputs = {'metric': 1.5, 'datetime': '2021-01-01T00:00:00+00:00'}
    trainer = SimpleNamespace(is_global_zero=False, logger=logger)

    callback.on_validation_batch_end(trainer, None, outputs, None, 2)
    logger.log_metrics.assert_not_called()

    trainer.is_global_zero = True
    callback.on_validation_batch_end(trainer, None, outputs, None, 2)
    logger.log_metrics.assert_called_once_with(outputs, step=2)


def test_learning_rate_finder_saves_results_and_stops(tmp_path):
    path = tmp_path/'artifacts'/'learning_rate_finder.csv'
    callback = LearningRateFinder(path)
    trainer = SimpleNamespace(
        is_global_zero=True,
        should_stop=False,
        strategy=Mock(),
    )

    with patch.object(
        pl.callbacks.LearningRateFinder,
        'on_fit_start',
    ) as parent_on_fit_start:
        callback.optimal_lr = SimpleNamespace(results={
            'lr': [1e-6, 1e-5],
            'loss': [2.0, 1.5],
        })
        callback.on_fit_start(trainer, Mock())

    parent_on_fit_start.assert_called_once()
    assert polars.read_csv(path).to_dict(as_series=False) == {
        'learning_rate': [1e-6, 1e-5],
        'loss': [2.0, 1.5],
    }
    trainer.strategy.barrier.assert_called_once_with(
        'learning-rate-finder-save',
    )
    assert trainer.should_stop


def test_learning_rate_finder_only_writes_on_global_zero(tmp_path):
    path = tmp_path/'learning_rate_finder.csv'
    callback = LearningRateFinder(path)
    trainer = SimpleNamespace(
        is_global_zero=False,
        should_stop=False,
        strategy=Mock(),
    )

    with patch.object(pl.callbacks.LearningRateFinder, 'on_fit_start'):
        callback.optimal_lr = SimpleNamespace(results={
            'lr': [1e-5],
            'loss': [1.0],
        })
        callback.on_fit_start(trainer, Mock())

    assert not path.exists()
    trainer.strategy.barrier.assert_called_once_with(
        'learning-rate-finder-save',
    )
    assert trainer.should_stop


def test_ema_weight_averaging_uses_pytorch_ema_function():
    callback = EMAWeightAveraging(decay=0.9)

    result = callback._kwargs['avg_fn'](
        torch.tensor(1.0),
        torch.tensor(3.0),
        torch.tensor(1),
    )

    assert callback.decay == 0.9
    assert result == pytest.approx(1.2)


@pytest.mark.parametrize('decay', [-0.1, 1.0])
def test_ema_weight_averaging_validates_decay(decay):
    with pytest.raises(ValueError, match='EMA decay'):
        EMAWeightAveraging(decay)

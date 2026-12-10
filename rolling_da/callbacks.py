import dataclasses
import math
import time
from pathlib import Path

import lightning.pytorch as pl
from lightning.pytorch.trainer.states import TrainerFn
import polars
import torch

from rolling_da.cobalt import cobalt_seconds_until_stop
# from rolling_da.rollout import required_date_count


def _artifact_frames(frames):
    """Move artifact frames to CPU without retaining gradients.

    Parameters
    ----------
    frames : torch.Tensor
        Frames to save.

    Returns
    -------
    torch.Tensor
        Detached CPU frames with the same shape.
    """
    return frames.detach().cpu()


class ModelCheckpoint(pl.callbacks.ModelCheckpoint):
    CHECKPOINT_EQUALS_CHAR = '_'


class EMAWeightAveraging(pl.callbacks.WeightAveraging):
    def __init__(self, decay=0.9999):
        if not 0 <= decay < 1:
            raise ValueError('EMA decay must satisfy 0 <= decay < 1')
        super().__init__(avg_fn=torch.optim.swa_utils.get_ema_avg_fn(decay=decay))
        self.decay = decay


class StopBeforeCobaltWalltime(pl.callbacks.Callback):
    def __init__(self):
        self.deadline = None

    def on_fit_start(self, trainer, pl_module):
        seconds = None
        if trainer.is_global_zero:
            seconds = cobalt_seconds_until_stop()
        seconds = trainer.strategy.broadcast(seconds)
        if seconds is not None:
            self.deadline = time.monotonic() + seconds

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        should_stop = self.deadline is not None and time.monotonic() >= self.deadline
        if trainer.strategy.reduce_boolean_decision(should_stop, all=False):
            trainer.should_stop = True

    def on_validation_start(self, trainer, pl_module):
        if trainer.state.fn is TrainerFn.VALIDATING:
            return self.on_fit_start(trainer, pl_module)

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if trainer.state.fn is TrainerFn.VALIDATING:
            return self.on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)


# Training's backstop checkpoint interval when ROLLING_DA_CHECKPOINT_EVERY is unset.
TRAINING_CHECKPOINT_EVERY_MINUTES = 15.0


class TrainingCheckpointer(pl.callbacks.Callback):
    """Save ``path`` by the assimilation save rule; save and stop before the deadline.

    An optimizer step is a boundary of :class:`rolling_da.assimilation.Checkpointer`:
    after each step every rank reports its duration (max-reduced) and rank 0's
    decision is broadcast. The first step of a run always saves, which measures the
    save time; later steps save when the backstop interval has passed, and save and
    raise ``TaskPreempted`` when one more step and a save would not fit before the
    deadline. Deciding only right after an optimizer step loses no partly
    accumulated gradient, and raising from ``on_train_batch_end`` skips the
    validation pass Lightning would run on ``trainer.should_stop`` and leaves the loop
    state mid-epoch, which is what ``trainer.fit(ckpt_path=...)`` resumes from.

    The final step saves nothing; ``path`` is saved once more when training ends,
    after the last validation, so it holds the finished weights (``training_checkpoint``
    ``last``). The measured timings travel in the checkpoint, so a resumed run starts
    with them.

    Parameters
    ----------
    path : str or path-like
        Checkpoint destination.
    policy : CheckpointPolicy or None, optional
        Save policy; None uses the environment with a 15-minute backstop.
    seconds_until_stop : callable or None, optional
        Override for the policy's deadline source.
    """

    def __init__(self, path, policy=None, *, seconds_until_stop=None):
        """Initialize the training checkpointer.

        Parameters
        ----------
        path : str or path-like
            Checkpoint destination.
        policy : CheckpointPolicy or None, optional
            Save policy; None uses the environment with a 15-minute backstop.
        seconds_until_stop : callable or None, optional
            Override for the policy's deadline source.
        """
        # The assimilation layer imports train, which imports this module.
        from rolling_da.assimilation import Checkpointer, CheckpointPolicy

        if policy is None:
            policy = CheckpointPolicy.from_environment(TRAINING_CHECKPOINT_EVERY_MINUTES)
        if seconds_until_stop is not None:
            policy = dataclasses.replace(policy, seconds_until_stop=seconds_until_stop)
        self.path = Path(path)
        self.checkpointer = Checkpointer(self.path, policy, parameters_digest=None)
        self.timings = None
        self.last_step = None

    def on_train_start(self, trainer, pl_module):
        self.checkpointer.start(trainer, self.timings)
        self.last_step = trainer.global_step

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = trainer.global_step
        if step == self.last_step:
            return  # Still accumulating gradients.
        self.last_step = step
        self.checkpointer.boundary(step, final=step >= trainer.estimated_stepping_batches)

    def on_train_end(self, trainer, pl_module):
        trainer.save_checkpoint(self.path)

    def state_dict(self):
        return {'timings': self.checkpointer.rule.state_dict()}

    def load_state_dict(self, state_dict):
        self.timings = state_dict['timings']


def steps_per_row(total_steps, rows):
    """Calculate an interval yielding approximately the requested row count.

    Parameters
    ----------
    total_steps : int or float
        Finite number of training steps.
    rows : int
        Desired positive row count.

    Returns
    -------
    int
        Logging interval, at least one step.

    Raises
    ------
    ValueError
        If ``rows`` is not positive or ``total_steps`` is not finite.
    """
    if rows <= 0:
        raise ValueError('rows must be positive')
    if not math.isfinite(total_steps):
        raise ValueError('A row count needs a finite number of training steps (max_epochs or max_steps)')
    return max(1, round(total_steps / rows))


def _interval(every_n_train_steps, rows):
    if (every_n_train_steps is None) == (rows is None):
        raise ValueError('Give exactly one of every_n_train_steps and rows')
    if every_n_train_steps is not None and every_n_train_steps <= 0:
        raise ValueError('every_n_train_steps must be positive')
    return every_n_train_steps


class TrainingLossSample(pl.callbacks.Callback):
    """Periodically save one sample from the latest training loss.

    Parameters
    ----------
    path : str or path-like
        Destination for the sample artifact.
    every_n_train_steps : int or None, optional
        Save interval in optimizer steps.
    rows : int or None, optional
        Approximate number of saves over the run. Specify exactly one of this
        and ``every_n_train_steps``.

    Raises
    ------
    ValueError
        If neither or both interval options are supplied, or the interval is
        not positive.
    """

    def __init__(self, path, every_n_train_steps=None, *, rows=None):
        """Initialize the sample callback.

        Parameters
        ----------
        path : str or path-like
            Destination for the sample artifact.
        every_n_train_steps : int or None, optional
            Save interval in optimizer steps.
        rows : int or None, optional
            Approximate number of saves. Specify exactly one interval option.
        """
        self.path = Path(path)
        self.every_n_train_steps = _interval(every_n_train_steps, rows)
        self.rows = rows
        self.last_saved_step = None

    def on_train_start(self, trainer, pl_module):
        if self.rows is not None:
            self.every_n_train_steps = steps_per_row(trainer.estimated_stepping_batches, self.rows)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = trainer.global_step
        if (
            not trainer.is_global_zero
            or step == 0
            or step % self.every_n_train_steps
            or step == self.last_saved_step
        ):
            return

        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = self.path.with_suffix(f'{self.path.suffix}.tmp')
        try:
            artifact = {
                'x': _artifact_frames(batch['x'][:1]),
                'xt': _artifact_frames(outputs['xt'][:1]),
                'xhat': _artifact_frames(outputs['xhat'][:1]),
                't': outputs['t'][:1].detach().cpu(),
                't_global': outputs['t_global'][:1].detach().cpu(),
            }
            if 'datetime' in batch:
                artifact['datetime'] = batch['datetime'][:1].detach().cpu()
            torch.save(artifact, temporary_path)
            temporary_path.replace(self.path)
            self.last_saved_step = step
        finally:
            temporary_path.unlink(missing_ok=True)


class LossMeans:
    """Sum batch losses on this rank; one all-reduce turns the sums into means.

    Losses and MSEs are weighted by batch size, so the means are over samples;
    step seconds are a mean over batches. RMSE is the root of the mean MSE, not a
    mean of per-batch roots, which would be biased low.
    """

    def __init__(self):
        self.sums = None
        self.samples = 0
        self.batches = 0
        self.seconds = 0.0

    def add(self, outputs, batch_size, seconds):
        values = torch.cat((
            outputs['loss'].detach().reshape(1),
            outputs['loss_per_frame'].detach(),
            outputs['mse_per_frame'].detach(),
        )).double() * batch_size
        self.sums = values if self.sums is None else self.sums + values
        self.samples += batch_size
        self.batches += 1
        self.seconds += seconds

    def reduce(self, strategy, prefix, seconds_name):
        """Reduce accumulated losses over all ranks.

        Every rank must call this together.

        Parameters
        ----------
        strategy : lightning.pytorch.strategies.Strategy
            Strategy used to sum values across ranks.
        prefix : str
            Prefix for loss and RMSE metric names.
        seconds_name : str
            Name of the mean batch-duration metric.

        Returns
        -------
        dict
            Sample-weighted losses and RMSEs, and mean batch duration.
        """
        counts = torch.tensor(
            [self.samples, self.batches, self.seconds], dtype=torch.float64, device=self.sums.device,
        )
        total = strategy.reduce(torch.cat((self.sums, counts)), reduce_op='sum')
        sums, (samples, batches, seconds) = total[:-3], total[-3:]
        loss, loss_per_frame, mse_per_frame = torch.tensor_split(sums / samples, (1, (len(sums) + 1) // 2))
        metrics = {f'{prefix}loss': loss.item(), seconds_name: (seconds / batches).item()}
        metrics.update({f'{prefix}loss_per_frame_{i}': value.item() for i, value in enumerate(loss_per_frame)})
        metrics.update({
            f'{prefix}rmse_per_frame_{i}': value.sqrt().item() for i, value in enumerate(mse_per_frame)
        })
        return metrics


class LogStats(pl.callbacks.Callback):
    """Log training means over each logging interval and validation means over each epoch.

    Ranks synchronize once per interval or epoch, not once per batch. Training rows
    are written straight to the logger at steps that are multiples of the interval; validation means are logged at epoch end, where
    checkpoint callbacks monitoring ``val_loss`` read them.

    Parameters
    ----------
    every_n_train_steps : int or None, optional
        Logging interval in optimizer steps.
    rows : int or None, optional
        Approximate number of training rows. Specify exactly one of this and
        ``every_n_train_steps``.

    Raises
    ------
    ValueError
        If neither or both interval options are supplied, or the interval is
        not positive.
    """

    def __init__(self, every_n_train_steps=None, *, rows=None):
        """Initialize the statistics callback.

        With ``rows`` the interval is ``steps_per_row`` of the run's total optimizer
        steps (``trainer.estimated_stepping_batches``, the steps OneCycleLR spans),
        so rows fall on the same steps after a resume.

        Parameters
        ----------
        every_n_train_steps : int or None, optional
            Logging interval in optimizer steps.
        rows : int or None, optional
            Approximate number of training rows. Specify exactly one interval option.
        """
        self.every_n_train_steps = _interval(every_n_train_steps, rows)
        self.rows = rows
        self.train_means = LossMeans()
        self.validation_means = LossMeans()
        self.last_step = None

    def on_train_start(self, trainer, pl_module):
        if self.rows is not None:
            self.every_n_train_steps = steps_per_row(trainer.estimated_stepping_batches, self.rows)
        self.train_means = LossMeans()
        self.last_step = trainer.global_step

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        self.train_step_started_at = time.perf_counter()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self.train_means.add(outputs, batch['x'].shape[0], time.perf_counter() - self.train_step_started_at)
        step = trainer.global_step
        if step == self.last_step:
            return  # Still accumulating gradients.
        self.last_step = step
        if step % self.every_n_train_steps:
            return
        metrics = self.train_means.reduce(trainer.strategy, '', 'train_step_seconds')
        self.train_means = LossMeans()
        metrics['learning_rate'] = trainer.optimizers[0].param_groups[0]['lr']
        if trainer.is_global_zero:
            for logger in trainer.loggers:
                logger.log_metrics(metrics, step=step)

    def on_validation_epoch_start(self, trainer, pl_module):
        self.validation_means = LossMeans()

    def on_validation_batch_start(self, trainer, pl_module, batch, batch_idx, dataloader_idx=0):
        self.validation_step_started_at = time.perf_counter()

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        self.validation_means.add(
            outputs, batch['x'].shape[0], time.perf_counter() - self.validation_step_started_at,
        )

    def on_validation_epoch_end(self, trainer, pl_module):
        if self.validation_means.sums is None:
            return
        metrics = self.validation_means.reduce(trainer.strategy, 'val_', 'val_step_seconds')
        # Already equal on every rank; sync_dist only keeps Lightning from warning.
        pl_module.log_dict(metrics, on_step=False, on_epoch=True, sync_dist=True)


class LogValidationMetrics(pl.callbacks.Callback):
    def on_validation_batch_end(
        self,
        trainer,
        pl_module,
        outputs,
        batch,
        batch_idx,
    ):
        if not trainer.is_global_zero or outputs is None:
            return
        rows = outputs if isinstance(outputs, list) else (outputs,)
        for row in rows:
            trainer.logger.log_metrics(row, step=batch_idx)


class LearningRateFinder(pl.callbacks.LearningRateFinder):
    def __init__(self, path, **kwargs):
        kwargs.setdefault('update_attr', False)
        super().__init__(**kwargs)
        self.path = Path(path)

    def on_fit_start(self, trainer, pl_module):
        super().on_fit_start(trainer, pl_module)

        if self.optimal_lr is None:
            trainer.should_stop = True
            return

        if trainer.is_global_zero:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            polars.DataFrame({
                'learning_rate': self.optimal_lr.results['lr'],
                'loss': self.optimal_lr.results['loss'],
            }).write_csv(self.path)

        trainer.strategy.barrier('learning-rate-finder-save')
        trainer.should_stop = True

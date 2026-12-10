"""Train the convolutional autoencoder that maps ERA5 states to the latent space.

This is Appa's autoencoder training (Andry et al., arXiv:2504.18720, Sec. 3.1) as a
Lightning module, with its settings in the experiment's parameters:

- each sample is one standardized ERA5 state over ``dataset_window->train_start`` to
  ``train_end``, with its context variables and date;
- the loss is the latitude- and pressure-level-weighted mean squared reconstruction
  error (:class:`rolling_da.appa.losses.AELoss`), with the latent noise
  ``autoencoder->autoencoder_latent_noise_level`` added before decoding;
- the optimizer is SOAP, with the learning rate decaying linearly to zero over the
  ``trainer->max_epochs`` epochs and gradients clipped to norm
  ``trainer->gradient_clip_value``;
- an optimizer step accumulates ``trainer->accumulate_grad_batches`` batches of
  ``dataset_window->batch_size`` samples on each GPU, as the denoiser training does;
- every ``autoencoder_training->validation_interval_steps`` steps, the loss on
  ``autoencoder_training->validation_sample_count`` equally spaced validation
  states is computed, and the weights are saved to ``checkpoints/best.pth`` when it
  is the lowest so far.

The paper's autoencoder stopped at its time limit, 3,784 steps into its schedule.
"""
import datetime
import math
import os
from pathlib import Path

from einops import rearrange
import lightning.pytorch as pl
import torch
from torch.utils.data import DataLoader

import rolling_da.callbacks
import rolling_da.cluster
import rolling_da.datasets
import rolling_da.loggers
import rolling_da.ml_models
import rolling_da.train
import rolling_da.utils
from rolling_da.appa.data.const import CONTEXT_VARIABLES, ERA5_VARIABLES, SUB_PRESSURE_LEVELS
from rolling_da.appa.data.transforms import StandardizeTransform
from rolling_da.appa.losses import AELoss
from rolling_da.appa.soap import SOAP
from rolling_da.utils import parameter

#: Grid of the physical ERA5 states, ``(latitude, longitude)``.
GRID_SHAPE = (121, 240)

#: The weights the downstream tasks load (see :func:`rolling_da.ml_models.load_autoencoder`).
BEST_WEIGHTS_NAME = 'best.pth'


def linear_decay(schedule_steps):
    """Learning-rate factor falling linearly from one at step 0 to zero at ``schedule_steps``.

    Parameters
    ----------
    schedule_steps : int
        Steps over which the factor reaches zero.

    Returns
    -------
    callable
        Factor of the optimizer step, for :class:`torch.optim.lr_scheduler.LambdaLR`.
    """
    return lambda step: max(0, 1 - step/schedule_steps)


def flatten(batch):
    """Arrange a batch of ERA5 frames as the autoencoder takes them.

    Parameters
    ----------
    batch : mapping
        ``state`` and ``context`` of shape ``(B, T, Z, Lat, Lon)`` and ``time`` of
        shape ``(B, T, 4)``.

    Returns
    -------
    tuple of Tensor
        State and context of shape ``(B * T, Lat * Lon, Z)``, and dates of shape
        ``(B * T, 4)``.
    """
    return (
        rearrange(batch['state'], 'B T Z Lat Lon -> (B T) (Lat Lon) Z'),
        rearrange(batch['context'], 'B T Z Lat Lon -> (B T) (Lat Lon) Z'),
        rearrange(batch['time'], 'B T D -> (B T) D'),
    )


def standardize_transform(statistics_path):
    """The standardization of physical ERA5 states and context the autoencoder sees."""
    return StandardizeTransform(
        statistics_path,
        state_variables=ERA5_VARIABLES,
        context_variables=CONTEXT_VARIABLES,
        levels=SUB_PRESSURE_LEVELS,
    )


def physical_dataset(era5_path, statistics_path, start, end, num_samples=None):
    """Standardized ERA5 states from ``start`` to ``end`` inclusive, one per sample.

    Parameters
    ----------
    era5_path, statistics_path : str or path-like
        Physical ERA5 store and its channel statistics.
    start, end : datetime.datetime
        Inclusive endpoints; both must be dates in the store.
    num_samples : int or None, optional
        Number of equally spaced states to keep; None keeps all.

    Returns
    -------
    rolling_da.datasets.ERA5Dataset
        Samples with one frame each.
    """
    return rolling_da.datasets.ERA5Dataset(
        era5_path,
        dict(start=start, end=end),
        frame_count=1,
        num_samples=num_samples,
        state_variables=ERA5_VARIABLES,
        context_variables=CONTEXT_VARIABLES,
        levels=SUB_PRESSURE_LEVELS,
        transform=standardize_transform(statistics_path),
        fill_nans=True,
    )


class AutoencoderData(pl.LightningDataModule):
    """Training states, shuffled, and equally spaced validation states.

    The validation count is padded up to a multiple of the number of ranks, so every
    rank scores the same number of states.

    Parameters
    ----------
    era5_path, statistics_path : str or path-like
        Physical ERA5 store and its channel statistics.
    splits : mapping
        ``train_start``, ``train_end``, ``val_start`` and ``val_end`` datetimes.
    batch_size : int
        Samples per batch on one rank.
    validation_sample_count : int
        Validation states before padding.
    num_workers : int
        Data loader worker processes.
    """

    def __init__(self, era5_path, statistics_path, splits, batch_size, validation_sample_count, num_workers):
        super().__init__()
        self.era5_path = era5_path
        self.statistics_path = statistics_path
        self.splits = splits
        self.batch_size = batch_size
        self.validation_sample_count = validation_sample_count
        self.num_workers = num_workers

    def setup(self, stage=None):
        world_size = self.trainer.world_size if self.trainer is not None else 1
        self.train_dataset = physical_dataset(
            self.era5_path, self.statistics_path, self.splits['train_start'], self.splits['train_end'],
        )
        count = self.validation_sample_count
        self.val_dataset = physical_dataset(
            self.era5_path, self.statistics_path, self.splits['val_start'], self.splits['val_end'],
            num_samples=count + (-count) % world_size,
        )

    def _dataloader(self, dataset, shuffle):
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
        )

    def train_dataloader(self):
        return self._dataloader(self.train_dataset, shuffle=True)

    def val_dataloader(self):
        return self._dataloader(self.val_dataset, shuffle=False)

    def teardown(self, stage=None):
        for dataset in (getattr(self, 'train_dataset', None), getattr(self, 'val_dataset', None)):
            if dataset is not None:
                dataset.close()


class AutoencoderTraining(pl.LightningModule):
    """Fit an autoencoder to reconstruct ERA5 states.

    Parameters
    ----------
    autoencoder : rolling_da.appa.nn.cae.ConvAE
        Autoencoder to train.
    loss : rolling_da.appa.losses.AELoss
        Reconstruction loss.
    learning_rate, weight_decay : float
        SOAP's initial learning rate and weight decay.
    betas : tuple of float
        SOAP's Adam first- and second-moment coefficients and Shampoo coefficient.
    precondition_frequency, max_precondition_size : int
        Steps between SOAP preconditioner updates, and the largest dimension preconditioned.
    merge_dims : bool
        Whether SOAP merges gradient dimensions.
    latent_l2_weight : float
        Weight of the mean squared latent added to the loss.
    """

    def __init__(
        self,
        autoencoder,
        loss,
        *,
        learning_rate,
        weight_decay,
        betas,
        precondition_frequency,
        max_precondition_size,
        merge_dims,
        latent_l2_weight,
    ):
        super().__init__()
        self.autoencoder = autoencoder
        self.reconstruction_loss = loss
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.betas = tuple(betas)
        self.precondition_frequency = precondition_frequency
        self.max_precondition_size = max_precondition_size
        self.merge_dims = merge_dims
        self.latent_l2_weight = latent_l2_weight

    def configure_optimizers(self):
        optimizer = SOAP(
            self.autoencoder.parameters(),
            lr=self.learning_rate,
            betas=self.betas,
            weight_decay=self.weight_decay,
            precondition_frequency=self.precondition_frequency,
            max_precond_size=self.max_precondition_size,
            merge_dims=self.merge_dims,
        )
        # Zero after the last step of the last epoch.
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, linear_decay(self.trainer.estimated_stepping_batches),
        )
        return dict(optimizer=optimizer, lr_scheduler=dict(scheduler=scheduler, interval='step'))

    def training_step(self, batch, batch_index):
        state, context, time = flatten(batch)
        z, x = self.autoencoder(state, time, context)
        loss = self.reconstruction_loss(x, state) + self.latent_l2_weight*z.square().mean()
        self.log('train_loss', loss, on_step=True, on_epoch=False, batch_size=state.shape[0])
        return loss

    def validation_step(self, batch, batch_index):
        state, context, time = flatten(batch)
        _, x = self.autoencoder(state, time, context)
        loss = self.reconstruction_loss(state, x)
        # The mean over ranks and batches; every rank has the same number of states.
        self.log('val_loss', loss, on_step=False, on_epoch=True, sync_dist=True, batch_size=state.shape[0])
        return loss


class SaveBestWeights(pl.callbacks.Callback):
    """Save the autoencoder's weights when the validation loss is the lowest so far.

    The file holds the autoencoder's ``state_dict``, which
    :func:`rolling_da.ml_models.load_autoencoder` loads. The lowest loss travels in
    training checkpoints, so a resumed run keeps it.

    Parameters
    ----------
    path : str or path-like
        Weights destination.
    """

    def __init__(self, path):
        self.path = Path(path)
        self.best = math.inf

    def on_validation_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        loss = trainer.callback_metrics['val_loss'].item()
        if loss >= self.best:
            return
        self.best = loss
        if trainer.is_global_zero:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            partial_path = self.path.with_name(self.path.name + '.partial')
            torch.save(pl_module.autoencoder.state_dict(), partial_path)
            os.replace(partial_path, self.path)

    def state_dict(self):
        return {'best': self.best}

    def load_state_dict(self, state_dict):
        self.best = state_dict['best']


def train_autoencoder(
    exp_alt_id,
    accelerator,
    devices,
    num_nodes,
    output_dir=None,
    checkpoint_path=None,
    parameters=None,
):
    """Train the experiment's autoencoder, resuming from ``checkpoint_path`` when given.

    Like :func:`rolling_da.train.train`, raises ``TaskPreempted`` after saving
    ``output_dir/checkpoints/last.ckpt`` when the walltime is near; rerunning resumes
    from that checkpoint.

    Parameters
    ----------
    exp_alt_id : str
        Autoencoder experiment identifier.
    accelerator : str
        Lightning accelerator.
    devices : int
        Devices per node.
    num_nodes : int
        Number of nodes.
    output_dir : pathlib.Path or None, optional
        Output directory; None uses ``RUN_DIR/<exp_alt_id>/train``.
    checkpoint_path : str or path-like or None, optional
        Training checkpoint to resume.
    parameters : mapping or None, optional
        Experiment parameters; None reads them from the database.

    Raises
    ------
    TaskPreempted
        If a checkpoint is saved before the walltime deadline.
    """
    torch.set_float32_matmul_precision('high')

    if output_dir is None:
        output_dir = rolling_da.utils.RUN_DIR/exp_alt_id/'train'
    if parameters is None:
        parameters = rolling_da.utils.experiment_alt_id_to_dict(exp_alt_id)

    def setting(name, kind):
        return parameter(parameters, 'autoencoder_training', name, kind)

    def trainer_setting(name, kind):
        return parameter(parameters, 'trainer', name, kind)

    batch_size = parameter(parameters, 'dataset_window', 'batch_size', int)
    accumulation = trainer_setting('accumulate_grad_batches', int)

    sources = {
        name: rolling_da.utils.saved_dataset_file_path(
            parameter(parameters, 'dataset_sources', f'{name}_dataset_alt_id', str),
        )
        for name in ('physical_era5', 'physical_statistics')
    }
    splits = {
        name: datetime.datetime.fromisoformat(parameter(parameters, 'dataset_window', name, str))
        for name in ('train_start', 'train_end', 'val_start', 'val_end')
    }
    data = AutoencoderData(
        sources['physical_era5'],
        sources['physical_statistics'],
        splits,
        batch_size=batch_size,
        validation_sample_count=setting('validation_sample_count', int),
        num_workers=parameter(parameters, 'dataset_window', 'num_workers', int),
    )

    def soap(name, kind):
        return parameter(parameters, 'optimizer_soap', name, kind)

    module = AutoencoderTraining(
        rolling_da.ml_models.configure_autoencoder(parameters['autoencoder']),
        AELoss(
            'mse',
            N_lat=GRID_SHAPE[0],
            N_lon=GRID_SHAPE[1],
            latitude_weighting=setting('latitude_weighting', bool),
            level_weighting=setting('level_weighting', bool),
            levels=SUB_PRESSURE_LEVELS,
        ),
        learning_rate=parameter(parameters, 'optimizer', 'learning_rate', float),
        weight_decay=parameter(parameters, 'optimizer', 'weight_decay', float),
        betas=(soap('beta_1', float), soap('beta_2', float), soap('shampoo_beta', float)),
        precondition_frequency=soap('precondition_frequency', int),
        max_precondition_size=soap('max_precondition_size', int),
        merge_dims=soap('merge_dims', bool),
        latent_l2_weight=setting('latent_l2_weight', float),
    )

    checkpoint_dir = output_dir/'checkpoints'
    callbacks = [
        SaveBestWeights(checkpoint_dir/BEST_WEIGHTS_NAME),
        # Saves last.ckpt by the backstop interval and before the walltime, and once
        # more when training ends.
        rolling_da.callbacks.TrainingCheckpointer(checkpoint_dir/'last.ckpt'),
    ]
    trainer = pl.Trainer(
        accelerator=accelerator,
        devices=devices,
        num_nodes=num_nodes,
        precision=trainer_setting('precision', str),
        accumulate_grad_batches=accumulation,
        gradient_clip_val=trainer_setting('gradient_clip_value', float),
        max_epochs=trainer_setting('max_epochs', int),
        # Validation counts training batches; it runs after every
        # validation_interval_steps optimizer steps, across epochs.
        val_check_interval=setting('validation_interval_steps', int)*accumulation,
        check_val_every_n_epoch=None,
        num_sanity_val_steps=0,
        log_every_n_steps=1,
        # SaveBestWeights and TrainingCheckpointer write the checkpoints.
        enable_checkpointing=False,
        logger=rolling_da.train.configure_logger(output_dir, checkpoint_path),
        callbacks=callbacks,
        plugins=rolling_da.cluster.cluster_plugins(num_nodes),
    )
    trainer.fit(module, datamodule=data, ckpt_path=checkpoint_path)

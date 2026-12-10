from collections import defaultdict
import datetime
import hashlib
from pathlib import Path

import lightning.pytorch as pl
import torch

import rolling_da.callbacks
import rolling_da.cluster
import rolling_da.datasets
import rolling_da.loggers
import rolling_da.ml_models
import rolling_da.prob_path
import rolling_da.utils
import rolling_da.appa.nn.vit
import rolling_da.appa.diffusion


# Training rows (and training loss samples) over a whole run, whatever its length.
LOG_ROWS = 150


class Train(pl.LightningModule):
    def __init__(
        self,
        exp_params,
        model,
        prob_path,
        diffusion_frames: rolling_da.prob_path.DiffusionFrames,
    ):
        super().__init__()
        self.model = model
        self.prob_path = prob_path
        self.exp_params = exp_params
        self.diffusion_frames = diffusion_frames

    def configure_optimizers(self):
        optimizer_parameters = self.exp_params['optimizer']
        adamw_parameters = self.exp_params['optimizer_adamw']
        lr = optimizer_parameters['learning_rate']
        optimizer = torch.optim.AdamW(
            params=self.model.backbone.parameters(),
            betas=(adamw_parameters['beta_1'], adamw_parameters['beta_2']),
            lr=lr,
            weight_decay=optimizer_parameters['weight_decay'],
        )
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=lr,
            total_steps=self.trainer.estimated_stepping_batches,
        )
        return dict(
            optimizer=optimizer,
            lr_scheduler=dict(scheduler=scheduler, interval='step'),
        )

    def loss(self, batch, batch_index):
        """Compute denoising losses for a batch.

        Parameters
        ----------
        batch : mapping
            Contains ``x`` with batch and frame dimensions, ``datetime`` date
            features, and optionally a ``condition`` tensor.
        batch_index : int
            Lightning batch index; unused by this calculation.

        Returns
        -------
        dict
            Noised and predicted states, diffusion times, mean loss, per-frame
            loss and per-frame mean squared error.
        """
        x = batch['x']
        t_global = torch.rand(x.shape[0], dtype=x.dtype, device=x.device)
        t = self.diffusion_frames.batch_t(t_global)
        noise_level = self.prob_path.noise_level(t)
        noise = self.diffusion_frames.sample_noise(
            noise_level,
            x.shape, dtype=x.dtype, device=x.device,
        )

        x_noised = x + noise
        conditions = {'condition': batch['condition']} if 'condition' in batch else {}
        xhat = self.model(x_noised, noise_level, date=batch['datetime'], **conditions)

        loss_per_frame, mse_per_frame = self.diffusion_frames.loss(self.prob_path, noise_level, x, xhat)

        return dict(
            xt=torch.vmap(torch.vmap(self.prob_path.mean))(t, x_noised),
            xhat=xhat,
            t=t,
            t_global=t_global,
            loss=loss_per_frame.mean(),
            loss_per_frame=loss_per_frame,
            mse_per_frame=mse_per_frame,
        )

    def training_step(self, batch, batch_index):
        return self.loss(batch, batch_index)

    def validation_step(self, batch, batch_index):
        """Draw the same noise levels and noise for this batch in every epoch.

        The seed is keyed by global rank and batch index, which name the same
        samples each epoch for a fixed rank count (the validation loader does not
        shuffle), so ``val_loss`` changes only with the weights. ``fork_rng``
        restores the global generators, leaving training's random stream untouched.

        Parameters
        ----------
        batch : mapping
            Validation batch passed to :meth:`loss`.
        batch_index : int
            Batch index used to derive the validation seed.

        Returns
        -------
        dict
            Denoising loss and associated tensors from :meth:`loss`.
        """
        x = batch['x']
        devices = [x.device] if x.device.type == 'cuda' else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(validation_seed(self.global_rank, batch_index))
            return self.loss(batch, batch_index)

    def test_step(self, batch, batch_index):
        return self.loss(batch, batch_index)


def validation_seed(rank, batch_index):
    digest = hashlib.sha256(f'validation/{rank}/{batch_index}'.encode()).digest()
    return int.from_bytes(digest[:8], 'little')


def is_diffda(parameters):
    """Check whether an experiment trains DiffDA on forecast pairs.

    Parameters
    ----------
    parameters : mapping
        Experiment parameter groups.

    Returns
    -------
    bool
        Whether a forecast experiment identifier is configured.
    """
    return rolling_da.utils.forecast_experiment_alt_id(parameters) is not None


def check_diffda_frames(parameters, diffusion_frames):
    """Require DiffDA to diffuse a uniform one-frame window.

    Parameters
    ----------
    parameters : mapping
        Experiment parameters; accepted for the caller's configuration interface.
    diffusion_frames : DiffusionFrames
        Configured frame schedule.

    Raises
    ------
    ValueError
        If the schedule is not uniform with one frame.
    """
    if not isinstance(diffusion_frames, rolling_da.prob_path.UniformDiffusionFrames) or diffusion_frames.frame_count != 1:
        raise ValueError(
            'DiffDA (dataset_sources->forecast_experiment_alt_id) needs dataset_window->frame_count 1 and no rolling_diffusion_frames'
        )


def configure_data_module(parameters, autoencoder_parameters, source_paths, run_dir=None):
    """Configure forecast-pair or latent-window training data.

    Parameters
    ----------
    parameters : mapping
        Training experiment parameter groups.
    autoencoder_parameters : mapping
        Autoencoder parameters including the latent noise level.
    source_paths : mapping
        Paths to latent data and statistics.
    run_dir : str or path-like or None, optional
        Override for the forecast experiment storage root.

    Returns
    -------
    ForecastPairsDataset or WindowsDataset
        Data module selected by the presence of a forecast experiment identifier.
    """
    window = parameters['dataset_window']
    splits = {
        name: datetime.datetime.fromisoformat(window[name])
        for name in ('train_start', 'train_end', 'val_start', 'val_end', 'test_start', 'test_end')
    }
    latent_noise_level = autoencoder_parameters['autoencoder_latent_noise_level']
    if is_diffda(parameters):
        from rolling_da import diffda  # Imports the assimilation layer, which imports this module.

        source = diffda.forecast_source(parameters, run_dir)
        diffda.check_latent_statistics(source, source_paths['latent_statistics'], latent_noise_level)
        return diffda.ForecastPairsDataset(
            source,
            splits,
            batch_size=window['batch_size'],
            num_workers=window['num_workers'],
            single_validation_batch=window['single_validation_batch'],
        )
    return rolling_da.datasets.WindowsDataset(
        source_paths['latent_era5'],
        source_paths['latent_statistics'],
        splits,
        frame_count=window['frame_count'],
        window_stride=window['window_stride'],
        sample_stride=1,
        batch_size=window['batch_size'],
        latent_noise_level=latent_noise_level,
        num_workers=window['num_workers'],
        single_validation_batch=window['single_validation_batch'],
    )


def configure_trainer(
    parameters,
    accelerator,
    devices,
    num_nodes,
    logger=None,
    callbacks=tuple(),
    log_every_n_steps=50,
):
    return pl.Trainer(
        accelerator=accelerator,
        devices=devices,
        num_nodes=num_nodes,
        precision=parameters['trainer']['precision'],
        accumulate_grad_batches=parameters['trainer']['accumulate_grad_batches'],
        gradient_clip_val=parameters['trainer']['gradient_clip_value'] or None,# if not use_learning_rate_finder else None,
        log_every_n_steps=log_every_n_steps,
        logger=logger,
        callbacks=callbacks,
        plugins=rolling_da.cluster.cluster_plugins(num_nodes),
        max_epochs=parameters['trainer']['max_epochs'],
    )


def configure_logger(output_dir, checkpoint_path=None):
    """Configure a CSV logger, retaining checkpointed rows on resume.

    Parameters
    ----------
    output_dir : str or path-like
        Logging directory.
    checkpoint_path : str or path-like or None, optional
        Checkpoint whose global step determines which rows to retain.

    Returns
    -------
    CSVLogger
        Configured logger.
    """
    keep_rows_through = None
    if checkpoint_path is not None:
        # mmap reads only the step, not the weights and optimizer state.
        checkpoint = torch.load(checkpoint_path, map_location='cpu', mmap=True, weights_only=True)
        keep_rows_through = checkpoint['global_step']
    return rolling_da.loggers.CSVLogger(output_dir, name=None, keep_rows_through=keep_rows_through)


def train(
    exp_alt_id,
    accelerator,
    devices,
    num_nodes,
    output_dir=None,
    checkpoint_path=None,
):
    """Fit the denoiser, resuming from ``checkpoint_path`` when given.

    Raises ``TaskPreempted`` after saving ``output_dir/checkpoints/last.ckpt`` when
    the Cobalt walltime is near; rerunning resumes from that checkpoint. The same
    file is saved by the backstop interval and when training ends.

    Parameters
    ----------
    exp_alt_id : str
        Training experiment identifier.
    accelerator : str
        Lightning accelerator.
    devices : int
        Devices per node.
    num_nodes : int
        Number of nodes.
    output_dir : pathlib.Path or None, optional
        Output directory; None uses the experiment's run directory.
    checkpoint_path : str or path-like or None, optional
        Training checkpoint to resume.

    Raises
    ------
    TaskPreempted
        If a checkpoint is saved before the walltime deadline.
    """
    torch.set_float32_matmul_precision('high')

    if output_dir is None:
        output_dir = rolling_da.utils.RUN_DIR/exp_alt_id

    parameters = rolling_da.utils.experiment_alt_id_to_dict(exp_alt_id)
    prob_path = rolling_da.prob_path.configure_prob_path(parameters)
    diffusion_frames = rolling_da.prob_path.configure_diffusion_frames(parameters)

    if isinstance(diffusion_frames, rolling_da.prob_path.ERDMDiffusionFrames) and parameters['denoiser']['patch_size_time'] != 1:
        raise ValueError('ERDM requires patch_size_time=1')
    diffda = is_diffda(parameters)
    if diffda:
        check_diffda_frames(parameters, diffusion_frames)

    autoencoder_parameters = rolling_da.utils.experiment_alt_id_to_dict(
        parameters['autoencoder_checkpoint']['training_experiment_alt_id']
    )['autoencoder']
    source_paths = {
        k: rolling_da.utils.saved_dataset_file_path(parameters['dataset_sources'][f'{k}_dataset_alt_id'])
        for k in ('latent_era5', 'latent_statistics')
    }
    dm = configure_data_module(parameters, autoencoder_parameters, source_paths)
    backbone = rolling_da.ml_models.configure_model(parameters)
    denoiser = rolling_da.ml_models.configure_denoiser(backbone, prob_path)

    checkpoint_dir = output_dir/'checkpoints'
    callbacks = [
        # Before the checkpointer, so the row at a stop step is logged.
        rolling_da.callbacks.LogStats(rows=LOG_ROWS),
        # Saves last.ckpt by the save rule (ROLLING_DA_CHECKPOINT_EVERY backstop) and
        # before the walltime, and once more when training ends.
        rolling_da.callbacks.TrainingCheckpointer(checkpoint_dir/'last.ckpt'),
        rolling_da.callbacks.TrainingLossSample(output_dir/'training_loss_sample.pt', rows=LOG_ROWS),
        rolling_da.callbacks.ModelCheckpoint(
            dirpath=checkpoint_dir,
            filename='best',
            monitor='val_loss',
            mode='min',
            save_top_k=1,
            save_weights_only=True,
            enable_version_counter=False,
        ),
    ]
    # use_learning_rate_finder = False
    # if use_learning_rate_finder:
    #     callbacks.append(
    #         rolling_da.callbacks.LearningRateFinder(output_dir/'learning_rate_finder.csv'),
    #     )

    trainer = configure_trainer(
        parameters, accelerator, devices, num_nodes,
        logger=configure_logger(output_dir, checkpoint_path),
        callbacks=callbacks,
    )
    module = Train(parameters, denoiser, prob_path, diffusion_frames)
    if 'denoiser_checkpoint' in parameters:
        saved_weights_path = rolling_da.ml_models.latest_task_checkpoint(
            parameters['denoiser_checkpoint']['training_experiment_alt_id'],
            parameters['denoiser_checkpoint']['training_checkpoint'],
            '.ckpt',
            run_dir=rolling_da.utils.RUN_DIR,
        )
        checkpoint = torch.load(saved_weights_path, map_location='cpu', weights_only=True)
        module.load_state_dict(checkpoint.get('state_dict', checkpoint), strict=True)
    trainer.fit(module, datamodule=dm, ckpt_path=checkpoint_path)
    # trainer.validate(module, datamodule=dm, ckpt_path=output_dir/'checkpoints/last.ckpt')

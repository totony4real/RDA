from dataclasses import dataclass
import datetime
import math
from pathlib import Path
import shutil

import lightning.pytorch as pl
import numpy as np
import polars
import torch
import zarr
from einops import rearrange, reduce

from rolling_da.appa.data.const import (
    CONTEXT_VARIABLES,
    ERA5_ATMOSPHERIC_VARIABLES,
    ERA5_VARIABLES,
    SUB_PRESSURE_LEVELS,
)
import rolling_da.callbacks
import rolling_da.assimilation
from rolling_da.assimilation import (
    Checkpointer,
    CheckpointPolicy,
    checkpoint_path,
    parameter,
    parameters_hash,
    resume_checkpoint,
    setup_data_modules,
    teardown_data_modules,
)
import rolling_da.loggers
import rolling_da.ml_models
import rolling_da.utils


def _channel_metadata():
    variables = []
    levels = []
    for variable in ERA5_VARIABLES:
        variable_levels = (
            SUB_PRESSURE_LEVELS
            if variable in ERA5_ATMOSPHERIC_VARIABLES
            else (None,)
        )
        for level in variable_levels:
            variables.append(variable)
            levels.append(level)
    return variables, levels


METHOD_NAME = 'Trajectory decoding'
# Groups naming a sampled model; a decoded experiment carries at most one (a
# climatological ensemble samples none).
MODEL_GROUPS = ('denoiser_checkpoint', 'diffda_checkpoint')
DIAGNOSTICS = 'diagnostics.csv'
LIVE_DIAGNOSTICS = 'diagnostics.live.csv'


@dataclass(frozen=True, kw_only=True)
class DecodingConfig:
    parameters: dict
    autoencoder_alt_id: str
    autoencoder_parameters: dict
    source_paths: dict
    window_stride: int


def decoding_config(alt_id, parameters):
    """Read what decoding an experiment's trajectories needs from its ``parameters``.

    An experiment that sampled a model (``denoiser_checkpoint``, or
    ``diffda_checkpoint`` for DiffDA) is read by
    :func:`assimilation.config_from_parameters`, and the model's training experiment
    sets the frame stride, as in :func:`assimilation.prepare_data`. A climatological
    ensemble (:mod:`rolling_da.climatological_ensemble`) samples no model and gives
    its own ``autoencoder_checkpoint`` and ``dataset_window->window_stride``.

    Parameters
    ----------
    alt_id : str
        Experiment identifier.
    parameters : mapping
        Experiment parameter groups.

    Returns
    -------
    DecodingConfig
        Resolved decoding configuration.

    Raises
    ------
    ValueError
        If the experiment carries more than one model group.
    """
    rolling_da.assimilation.check_retired_groups(parameters)
    model_groups = [group for group in MODEL_GROUPS if group in parameters]
    if len(model_groups) > 1:
        raise ValueError(f'{alt_id} carries both {model_groups}; it must carry at most one')
    if model_groups:
        config = rolling_da.assimilation.config_from_parameters(
            alt_id, parameters, METHOD_NAME, observes=False, model_group=model_groups[0],
        )
        return DecodingConfig(
            parameters=parameters,
            autoencoder_alt_id=config.autoencoder_alt_id,
            autoencoder_parameters=config.autoencoder_parameters,
            source_paths=config.source_paths,
            window_stride=parameter(
                config.denoiser_parameters, 'dataset_window', 'window_stride', int,
            ),
        )
    autoencoder_alt_id, autoencoder_parameters = (
        rolling_da.assimilation.referenced_experiment(parameters, 'autoencoder_checkpoint')
    )
    return DecodingConfig(
        parameters=parameters,
        autoencoder_alt_id=autoencoder_alt_id,
        autoencoder_parameters=autoencoder_parameters,
        source_paths=rolling_da.assimilation.dataset_source_paths(
            parameters, rolling_da.assimilation.SOURCE_DATASETS,
        ),
        window_stride=parameter(parameters, 'dataset_window', 'window_stride', int),
    )


def write_diagnostics(output_dir, rows):
    """Write committed diagnostic rows atomically.

    Parameters
    ----------
    output_dir : str or path-like
        Directory for ``diagnostics.csv``.
    rows : sequence of mapping
        Committed diagnostic rows.
    """
    path = Path(output_dir)/DIAGNOSTICS
    temporary_path = path.with_name(f'.{path.name}.tmp')
    frame = polars.DataFrame(rows, infer_schema_length=None)
    try:
        frame.select(sorted(frame.columns)).write_csv(temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def create_store(path, member_ids, timestamps, latitudes, longitudes):
    """Create an empty decoded-trajectory store at ``path``, replacing any there.

    ``analyses`` is ``(member, time, channel, latitude, longitude)`` and ``truth``
    ``(time, channel, latitude, longitude)``, both in physical units.

    Parameters
    ----------
    path : str or path-like
        Destination store path.
    member_ids : sequence of int
        Ensemble member identifiers.
    timestamps : torch.Tensor
        Per-frame date features.
    latitudes, longitudes : array-like
        Physical grid coordinates.

    Returns
    -------
    zarr.Group
        Created store group.
    """
    path = Path(path)
    if path.exists():
        shutil.rmtree(path)
    store = zarr.open_group(path, mode='w')
    variables, levels = _channel_metadata()
    member_count, frame_count = len(member_ids), len(timestamps)
    channel_count = len(variables)
    height = len(latitudes)
    width = len(longitudes)
    store.create_array(
        'analyses',
        shape=(member_count, frame_count, channel_count, height, width),
        chunks=(1, 1, channel_count, height, width),
        dtype='float32',
        dimension_names=('member', 'time', 'channel', 'latitude', 'longitude'),
    )
    store.create_array(
        'truth',
        shape=(frame_count, channel_count, height, width),
        chunks=(1, channel_count, height, width),
        dtype='float32',
        dimension_names=('time', 'channel', 'latitude', 'longitude'),
    )
    parsed_times = np.asarray([
        np.datetime64(datetime.datetime(*values, tzinfo=datetime.UTC).replace(
            tzinfo=None,
        ))
        for values in timestamps.tolist()
    ])
    level_values = [-1 if level is None else level for level in levels]
    coordinates = {
        'member': (np.asarray(member_ids), ('member',)),
        'time': (parsed_times, ('time',)),
        'channel': (np.arange(channel_count), ('channel',)),
        'latitude': (np.asarray(latitudes), ('latitude',)),
        'longitude': (np.asarray(longitudes), ('longitude',)),
        'variable': (np.asarray(variables), ('channel',)),
        'level_hpa': (np.asarray(level_values), ('channel',)),
    }
    for name, (values, dimensions) in coordinates.items():
        store.create_array(
            name,
            data=values,
            dimension_names=dimensions,
        )
    store.attrs.update({
        'schema_version': 1,
        'state_units': 'physical',
        'surface_level_sentinel': -1,
        'channel_variables': variables,
        'channel_levels_hpa': level_values,
    })
    return store


def publish_store(temporary_path, output_dir):
    """Mark a temporary decoded store complete and publish it.

    Parameters
    ----------
    temporary_path : str or path-like
        Temporary store path.
    output_dir : str or path-like
        Directory receiving ``decoded_trajectories.zarr``.
    """
    temporary_path = Path(temporary_path)
    zarr.open_group(temporary_path, mode='r+').attrs['complete'] = True
    zarr.consolidate_metadata(temporary_path)
    final_path = Path(output_dir)/'decoded_trajectories.zarr'
    if final_path.exists():
        shutil.rmtree(final_path)
    temporary_path.rename(final_path)


def _metric_values(ensemble, truth):
    """Compute ensemble metrics including spatial energy score.

    Parameters
    ----------
    ensemble : torch.Tensor
        Physical ensemble with members first.
    truth : torch.Tensor
        Matching physical truth.

    Returns
    -------
    dict
        Ensemble metric values.
    """
    ensemble_mean = ensemble.mean(dim=0)
    error = ensemble_mean - truth
    ensemble_flat = ensemble.flatten(1)
    member_count = ensemble.shape[0]
    # A single member (a deterministic forecast) has no spread term: CRPS is its MAE.
    crps_spread = (
        0.5 * (torch.cdist(ensemble_flat, ensemble_flat, p=1) / ensemble_flat.shape[1]).sum()
        / (member_count * (member_count - 1))
        if member_count > 1 else 0.0
    )
    return {
        'rmse': error.square().mean().sqrt().item(),
        'spread': reduce(
            (ensemble - ensemble_mean).square(),
            'B ... -> B', 'mean',
        ).mean().sqrt().item(),
        'bias': error.mean().item(),
        'energy_score': (
            reduce((ensemble - truth).square(), 'B ... -> B', 'sum').sqrt().mean()
            - 0.5 * torch.cdist(ensemble_flat, ensemble_flat).mean()
        ).item(),
        'crps': float(
            reduce((ensemble - truth).abs(), 'B ... ->', 'mean') - crps_spread
        ),
    }


def _diagnostic_rows(
    standardized,
    standardized_truth,
    physical,
    physical_truth,
    *,
    frame_index,
    timestamp,
    variables,
    levels,
):
    timestamp_string = datetime.datetime(
        *timestamp.tolist(), tzinfo=datetime.UTC,
    ).isoformat()
    common = {
        'time_index': frame_index,
        'datetime': timestamp_string,
        'phase': 'initialized' if frame_index == 0 else 'analysis',
        'ensemble_size': len(standardized),
    }
    aggregate = _metric_values(standardized, standardized_truth)
    aggregate['spread_skill_ratio'] = (
        aggregate['spread'] / aggregate['rmse']
        if aggregate['rmse'] else float('nan')
    )
    rows = [{
        **common,
        'space': 'standardized',
        'channel_index': None,
        'variable': 'all',
        'level_hpa': None,
        **aggregate,
    }]
    for channel_index, (variable, level) in enumerate(zip(variables, levels)):
        metrics = _metric_values(
            physical[:, channel_index], physical_truth[channel_index],
        )
        metrics['spread_skill_ratio'] = (
            metrics['spread'] / metrics['rmse']
            if metrics['rmse'] else float('nan')
        )
        rows.append({
            **common,
            'space': 'physical',
            'channel_index': channel_index,
            'variable': variable,
            'level_hpa': level,
            **metrics,
        })
    return rows


class DecodeTrajectory(pl.LightningModule):
    """Decode an ensemble's latent trajectories, one frame per validation step.

    Each frame is a boundary of :class:`assimilation.Checkpointer`: rank 0 writes
    the frame into ``.decoded_trajectories.zarr.tmp`` and keeps its diagnostic rows,
    and a checkpoint records the last committed frame and the rows, so a rerun
    resumes at the next frame in the same temporary store. Once every frame is
    written, ``diagnostics.csv`` is written and the store is renamed to
    ``decoded_trajectories.zarr``.

    Parameters
    ----------
    autoencoder : torch.nn.Module
        Autoencoder used to decode latent frames.
    analyses : torch.Tensor
        Latent ensemble trajectories.
    member_ids : sequence of int
        Ensemble member identifiers.
    timestamps : torch.Tensor
        Per-frame date features.
    latent_mean, latent_effective_std : torch.Tensor
        Latent normalization statistics.
    physical_data_module : LightningDataModule
        Source of physical truth and context.
    latitudes, longitudes : array-like
        Physical grid coordinates.
    physical_mean, physical_std : torch.Tensor
        Physical normalization statistics.
    output_dir : str or path-like
        Destination for decoded output and diagnostics.
    decode_batch_size : int
        Number of members decoded together.
    parameters_digest : str
        Parameter digest stored in checkpoint metadata.
    checkpoint_policy : CheckpointPolicy or None, optional
        Checkpoint and deadline policy.
    """

    def __init__(
        self,
        autoencoder,
        analyses,
        member_ids,
        timestamps,
        latent_mean,
        latent_effective_std,
        physical_data_module,
        latitudes,
        longitudes,
        physical_mean,
        physical_std,
        output_dir,
        decode_batch_size,
        parameters_digest,
        checkpoint_policy=None,
    ):
        super().__init__()
        self.autoencoder = autoencoder
        self.analyses = analyses
        self.member_ids = member_ids
        self.timestamps = timestamps
        self.physical_data_module = physical_data_module
        self.latitudes = latitudes
        self.longitudes = longitudes
        self.output_dir = Path(output_dir)
        self.temporary_path = self.output_dir/'.decoded_trajectories.zarr.tmp'
        self.decode_batch_size = decode_batch_size
        self.variables, self.levels = _channel_metadata()
        self._set_up_data_modules = []
        self._store = None
        self.register_buffer('latent_mean', latent_mean, persistent=False)
        self.register_buffer(
            'latent_effective_std', latent_effective_std, persistent=False,
        )
        self.register_buffer('physical_mean', physical_mean, persistent=False)
        self.register_buffer('physical_std', physical_std, persistent=False)
        # The frozen autoencoder is reloaded from its training checkpoint, never saved.
        self.strict_loading = False
        self.checkpointer = Checkpointer(
            checkpoint_path(self.output_dir),
            checkpoint_policy or CheckpointPolicy(),
            parameters_digest,
        )
        self._resume = None
        self._start_frame = 0
        self._committed = None
        self._rows = []

    @property
    def frame_count(self):
        return len(self.timestamps)

    def on_load_checkpoint(self, checkpoint):
        self._resume = checkpoint['assimilation']
        self._start_frame = self._resume['committed'] + 1

    def on_save_checkpoint(self, checkpoint):
        checkpoint['state_dict'] = {}
        checkpoint['assimilation'] = {
            **self.checkpointer.metadata(),
            'committed': self._committed,
            'rows': list(self._rows),
        }

    def val_dataloader(self):
        # Every rank decodes its members with the frame's context, so all load.
        loader, self._set_up_data_modules = setup_data_modules(
            dict(physical=self.physical_data_module),
            self.frame_count,
            load=True,
            method_name=METHOD_NAME,
            start=self._start_frame,
        )
        return loader

    def on_validation_start(self):
        resume, self._resume = self._resume, None
        self._rows = [] if resume is None else list(resume['rows'])
        self._committed = None if resume is None else resume['committed']
        if self.trainer.is_global_zero:
            self._store = (
                self._create_store() if resume is None else self._open_store()
            )
        self.checkpointer.start(self.trainer, None if resume is None else resume['timings'])

    def _open_store(self):
        if not self.temporary_path.is_dir():
            raise FileNotFoundError(
                f'Resuming at frame {self._start_frame} needs {self.temporary_path}; '
                f'delete {self.checkpointer.path.parent} to start fresh'
            )
        return zarr.open_group(self.temporary_path, mode='r+')

    def _create_store(self):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        return create_store(
            self.temporary_path, self.member_ids, self.timestamps,
            self.latitudes, self.longitudes,
        )

    def _gather_ensemble(self, local):
        member_count = len(self.member_ids)
        maximum_local_count = math.ceil(member_count / self.trainer.world_size)
        padded = local.new_zeros((maximum_local_count, *local.shape[1:]))
        padded[:len(local)] = local
        gathered = (
            padded.unsqueeze(0)
            if self.trainer.world_size == 1
            else self.all_gather(padded)
        )
        if not self.trainer.is_global_zero:
            return None
        ensemble = local.new_empty((member_count, *local.shape[1:]))
        for rank in range(self.trainer.world_size):
            indices = list(range(rank, member_count, self.trainer.world_size))
            ensemble[indices] = gathered[rank, :len(indices)]
        return ensemble

    def validation_step(self, batch, batch_idx):
        frame = self._start_frame + batch_idx
        rows = self._decode_frame(batch['physical'], frame)
        if self.trainer.is_global_zero:
            self._rows.extend({**row, 'step': frame} for row in rows)
        self._committed = frame
        self.checkpointer.boundary(frame, final=frame + 1 == self.frame_count)
        return rows

    def _decode_frame(self, batch, frame):
        """Decode and write one frame.

        Parameters
        ----------
        batch : mapping
            Physical truth and context for the frame.
        frame : int
            Frame index.

        Returns
        -------
        list or None
            Diagnostic rows on rank zero; None on other ranks.

        Raises
        ------
        ValueError
            If the physical datetime does not match the trajectory's.
        """
        timestamp = batch['time'][0, 0].to(torch.int64)
        expected_timestamp = self.timestamps[frame].to(timestamp.device)
        if not torch.equal(timestamp, expected_timestamp):
            raise ValueError(
                f'Physical datetime {timestamp.tolist()} does not match trajectory '
                f'datetime {expected_timestamp.tolist()}'
            )
        standardized_truth = batch['state'][0, 0].to(
            device=self.device, dtype=self.latent_mean.dtype,
        )
        context = rearrange(
            batch['context'][0, 0].to(
                device=self.device, dtype=self.latent_mean.dtype,
            ),
            'C H W -> (H W) C',
        ).contiguous()
        local_indices = list(range(
            self.trainer.global_rank,
            len(self.member_ids),
            self.trainer.world_size,
        ))
        decoded_batches = []
        for offset in range(0, len(local_indices), self.decode_batch_size):
            indices = local_indices[offset:offset + self.decode_batch_size]
            normalized = self.analyses[indices, frame].to(self.device)
            latent = normalized * self.latent_effective_std + self.latent_mean
            latent = rearrange(latent, 'B H W C -> B (H W) C')
            batch_timestamp = timestamp[None].expand(len(indices), -1)
            batch_context = context[None].expand(len(indices), -1, -1)
            decoded = self.autoencoder.decode(
                latent, batch_timestamp, batch_context,
            )
            decoded_batches.append(rearrange(
                decoded, 'B (H W) C -> B C H W',
                H=len(self.latitudes), W=len(self.longitudes),
            ))
        local = torch.cat(decoded_batches) if decoded_batches else (
            standardized_truth.new_empty((0, *standardized_truth.shape))
        )
        standardized = self._gather_ensemble(local)
        if not self.trainer.is_global_zero:
            return None

        physical = standardized * self.physical_std + self.physical_mean
        physical_truth = (
            standardized_truth * self.physical_std[0] + self.physical_mean[0]
        )
        self._store['analyses'][:, frame] = physical.detach().cpu().numpy()
        self._store['truth'][frame] = physical_truth.detach().cpu().numpy()
        return _diagnostic_rows(
            standardized,
            standardized_truth,
            physical,
            physical_truth,
            frame_index=frame,
            timestamp=timestamp,
            variables=self.variables,
            levels=self.levels,
        )

    def on_validation_epoch_end(self):
        if self._committed != self.frame_count - 1:
            raise RuntimeError(
                f'{METHOD_NAME} committed frame {self._committed}, not all '
                f'{self.frame_count} frames'
            )
        self.trainer.strategy.barrier('decoded-trajectory-written')
        if self.trainer.is_global_zero:
            write_diagnostics(self.output_dir, self._rows)
            self._store = None
            publish_store(self.temporary_path, self.output_dir)
        self.checkpointer.finish()

    def on_validation_end(self):
        teardown_data_modules(self._set_up_data_modules)


def decode_trajectory(
    exp_alt_id,
    accelerator,
    devices,
    input_dir,
    output_dir,
    num_nodes=1,
    checkpoint_policy=None,
):
    if num_nodes != 1:
        raise ValueError('Trajectory decoding currently supports one node')
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    artifact = torch.load(
        input_dir/'trajectories.pt', map_location='cpu', weights_only=True,
    )
    member_ids = artifact['member_ids']
    analyses = artifact['analyses']
    timestamps = torch.load(
        input_dir/'timestamps.pt', map_location='cpu', weights_only=True,
    )
    if analyses.ndim != 5 or analyses.shape[:2] != (
        len(member_ids), len(timestamps),
    ):
        raise ValueError('Trajectory artifact has an invalid shape')
    expected_member_ids = torch.arange(len(member_ids))
    if not torch.equal(member_ids, expected_member_ids):
        raise ValueError('Trajectory member IDs must be contiguous')
    if timestamps.ndim != 2 or timestamps.shape[1] != 4:
        raise ValueError('Timestamps must have shape (time, 4)')
    if not torch.isfinite(analyses).all():
        raise ValueError('Trajectories contain non-finite values')

    parameters = rolling_da.utils.experiment_alt_id_to_dict(exp_alt_id)
    config = decoding_config(exp_alt_id, parameters)
    autoencoder_config = config.autoencoder_parameters['autoencoder']
    autoencoder = rolling_da.ml_models.load_autoencoder(
        config.autoencoder_parameters,
        config.autoencoder_alt_id,
        parameter(parameters, 'autoencoder_checkpoint', 'training_checkpoint', str),
    )
    if tuple(analyses.shape[2:]) != tuple(autoencoder.latent_shape):
        raise ValueError('Trajectories do not match autoencoder latent shape')

    # The normalization the trajectories were sampled in: the latent data module's.
    latent_dates, latent_mean, latent_effective_std, _, latent_shape = (
        rolling_da.assimilation.configure_latent_data_module(
            config.source_paths['latent_era5'],
            config.source_paths['latent_statistics'],
            tuple(timestamps[0].tolist()),
            len(timestamps),
            0,
            config.window_stride,
            parameter(
                config.autoencoder_parameters, 'autoencoder', 'autoencoder_latent_noise_level', float,
            ),
        )
    )
    if not torch.equal(latent_dates, timestamps.to(latent_dates)):
        raise ValueError(
            f'Trajectory timestamps are not latent ERA5 dates {config.window_stride} '
            'samples apart'
        )
    if tuple(analyses.shape[2:]) != tuple(latent_shape):
        raise ValueError('Latent statistics do not match trajectory channels')
    latent_mean = latent_mean.to(analyses.dtype)
    latent_effective_std = latent_effective_std.to(analyses.dtype)
    if (
        not torch.isfinite(latent_mean).all()
        or not torch.isfinite(latent_effective_std).all()
        or (latent_effective_std <= 0).any()
    ):
        raise ValueError('Latent statistics contain invalid values')

    physical_path = config.source_paths['physical_era5']
    physical_data_module = rolling_da.assimilation.configure_physical_data_module(
        physical_path,
        config.source_paths['physical_statistics'],
        timestamps,
        sample_stride=config.window_stride,
    )
    latitudes, longitudes, channel_count, context_channel_count = (
        rolling_da.assimilation.physical_metadata(physical_path)
    )
    variables, _ = _channel_metadata()
    if channel_count != len(variables):
        raise ValueError('Physical channel metadata does not match ERA5 data')
    if channel_count != autoencoder_config['in_channels']:
        raise ValueError('Physical channel count does not match autoencoder')
    if context_channel_count != autoencoder_config['autoencoder_context_channels']:
        raise ValueError('Physical context count does not match autoencoder')

    module = DecodeTrajectory(
        autoencoder,
        analyses,
        member_ids,
        timestamps,
        latent_mean,
        latent_effective_std,
        physical_data_module,
        latitudes,
        longitudes,
        physical_data_module.transform.state_mean.to(analyses.dtype),
        physical_data_module.transform.state_std.to(analyses.dtype),
        output_dir,
        decode_batch_size=1,
        parameters_digest=parameters_hash(parameters),
        checkpoint_policy=checkpoint_policy or CheckpointPolicy.from_environment(),
    )
    trainer = pl.Trainer(
        accelerator=accelerator,
        devices=devices,
        num_nodes=num_nodes,
        callbacks=[rolling_da.callbacks.LogValidationMetrics()],
        logger=rolling_da.loggers.CSVLogger(
            output_dir,
            name=None,
            flush_logs_every_n_steps=1,
            name_metrics_file=LIVE_DIAGNOSTICS,
        ),
        enable_checkpointing=False,
        inference_mode=True,
        use_distributed_sampler=False,
    )
    trainer.validate(
        module, ckpt_path=resume_checkpoint(output_dir, parameters),
    )

"""Shared setup for assimilation methods.

Every assimilation method is assembled from the same layers, each a plain function
returning a plain dataclass:

1. :func:`load_config` reads the experiment and its denoiser and autoencoder.
2. :func:`load_models` loads the frozen denoiser and autoencoder.
3. :func:`configure_inference` reads the inference parameters.
4. :func:`prepare_data` loads dates, latent statistics and data modules.
5. :func:`derive_seeds` and :func:`build_observation_operator` build observations.
6. :func:`run_validation` runs the method's LightningModule, which writes
   :func:`write_outputs`.

Only the method module differs between methods. Each parameter group is read by
exactly one ``configure_*`` function, so methods never index a group's keys.
"""
import datetime
import hashlib
import json
import math
import numbers
import os
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass, field, fields
from typing import Protocol
from pathlib import Path

import lightning.pytorch as pl
import numpy as np
import polars
import torch
import xarray as xr
from einops import rearrange
from lightning.pytorch.utilities.combined_loader import CombinedLoader
from torch.utils.data import DataLoader, Subset

from rolling_da.appa.data.const import (
    CONTEXT_VARIABLES,
    ERA5_VARIABLES,
    SUB_PRESSURE_LEVELS,
)
import rolling_da.appa.data.transforms
import rolling_da.appa.diffusion
import rolling_da.appa.observations
import rolling_da.callbacks
import rolling_da.climatology
import rolling_da.cluster
import rolling_da.conditioning
import rolling_da.datasets
import rolling_da.loggers
import rolling_da.ml_models
import rolling_da.prob_path
import rolling_da.train
import rolling_da.utils
from rolling_da.cobalt import TaskPreempted, cobalt_seconds_until_stop


LATENT_GRID_SHAPE = (16, 32)
RETIRED_PARAMETER_GROUPS = ('denoiser_inference_test',)
SOURCE_DATASETS = ('physical_era5', 'physical_statistics', 'latent_era5', 'latent_statistics')
MASK_ARTIFACTS = ('station_mask.pt', 'satellite_mask.pt')


# Parameter access ----------------------------------------------------------


parameter = rolling_da.utils.parameter


def datetime_tuple(value):
    """Extract year, month, day and hour from a date.

    Parameters
    ----------
    value : datetime.datetime or str
        Datetime or ISO 8601 string.

    Returns
    -------
    tuple of int
        Year, month, day and hour.

    Raises
    ------
    ValueError
        If the string cannot be parsed.
    """
    if isinstance(value, datetime.datetime):
        parsed = value
    else:
        try:
            parsed = datetime.datetime.fromisoformat(str(value).replace('Z', '+00:00'))
        except ValueError:
            raise ValueError(f'Invalid datetime {value!r}') from None
    return parsed.year, parsed.month, parsed.day, parsed.hour


def date_isoformat(date):
    """Format date features as a UTC ISO 8601 string.

    Parameters
    ----------
    date : torch.Tensor
        Year, month, day and hour.

    Returns
    -------
    str
        UTC ISO 8601 timestamp.
    """
    return datetime.datetime(
        *date.detach().cpu().tolist(), tzinfo=datetime.timezone.utc,
    ).isoformat()


# Config --------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class AssimilationConfig:
    alt_id: str
    method_name: str
    parameters: dict
    denoiser_alt_id: str
    denoiser_parameters: dict
    autoencoder_alt_id: str
    autoencoder_parameters: dict
    source_paths: dict
    # The group naming the sampled model: ``denoiser_checkpoint``, or ``diffda_checkpoint``.
    model_group: str = 'denoiser_checkpoint'


def check_retired_groups(parameters):
    """Reject retired parameter groups.

    Parameters
    ----------
    parameters : mapping
        Experiment parameter groups.

    Raises
    ------
    ValueError
        If a retired group is present.
    """
    retired = [group for group in RETIRED_PARAMETER_GROUPS if group in parameters]
    if retired:
        raise ValueError(
            f'Experiment carries retired parameter groups {retired}; move their '
            'values to denoiser_inference and remove them'
        )


def _referenced(load, parameters, group, name):
    """Load a referenced item and annotate lookup errors with the parameter name.

    Parameters
    ----------
    load : callable
        Loader accepting an alternative ID.
    parameters : mapping
        Experiment parameter groups.
    group, name : str
        Group and field naming the referenced item.

    Returns
    -------
    tuple
        Alternative ID and loaded item.

    Raises
    ------
    ValueError
        If the parameter or referenced item is invalid.
    """
    alt_id = parameter(parameters, group, name, str)
    try:
        return alt_id, load(alt_id)
    except ValueError as exc:
        raise ValueError(f'Parameter {group}->{name}: {exc}') from None


def referenced_experiment(parameters, group):
    """Load a referenced training experiment.

    Parameters
    ----------
    parameters : mapping
        Experiment parameter groups.
    group : str
        Group containing ``training_experiment_alt_id``.

    Returns
    -------
    tuple
        Experiment alternative ID and parameter dictionary.
    """
    return _referenced(
        rolling_da.utils.experiment_alt_id_to_dict, parameters, group, 'training_experiment_alt_id',
    )


def dataset_source_paths(parameters, names):
    """Resolve named dataset sources to paths.

    Parameters
    ----------
    parameters : mapping
        Experiment parameter groups.
    names : iterable of str
        Dataset source names.

    Returns
    -------
    dict
        Dataset paths keyed by source name.
    """
    return {
        name: _referenced(
            rolling_da.utils.saved_dataset_file_path,
            parameters, 'dataset_sources', f'{name}_dataset_alt_id',
        )[1]
        for name in names
    }


def load_config(alt_id, method_name, observes=True, model_group='denoiser_checkpoint'):
    """Read an assimilation experiment and the experiments its models came from.

    A method that assimilates no observations (``observes=False``, such as
    forecasting) needs neither station metadata nor the soft mask's climatology.
    ``model_group`` names the sampled model's training experiment: the denoiser, or
    for DiffDA assimilation the DiffDA model (``diffda_checkpoint``).

    Parameters
    ----------
    alt_id : str
        Assimilation experiment identifier.
    method_name : str
        Method name used in validation errors.
    observes : bool, optional
        Whether observation-specific data sources are needed.
    model_group : str, optional
        Parameter group naming the sampled model.

    Returns
    -------
    AssimilationConfig
        Resolved experiment configuration.
    """
    return config_from_parameters(
        alt_id, rolling_da.utils.experiment_alt_id_to_dict(alt_id), method_name,
        observes=observes, model_group=model_group,
    )


def config_from_parameters(alt_id, parameters, method_name, observes=True, model_group='denoiser_checkpoint'):
    """Resolve an assimilation configuration from supplied parameters.

    Parameters
    ----------
    alt_id : str
        Assimilation experiment identifier.
    parameters : mapping
        Experiment parameter groups, possibly amended by the caller.
    method_name : str
        Method name used in validation errors.
    observes : bool, optional
        Whether observation-specific data sources are needed.
    model_group : str, optional
        Parameter group naming the sampled model.

    Returns
    -------
    AssimilationConfig
        Resolved configuration.

    Raises
    ------
    ValueError
        If referenced models or latent statistics are incompatible.
    """
    check_retired_groups(parameters)
    denoiser_alt_id, denoiser_parameters = referenced_experiment(parameters, model_group)
    autoencoder_alt_id, autoencoder_parameters = referenced_experiment(
        parameters, 'autoencoder_checkpoint',
    )
    denoiser_autoencoder_alt_id = parameter(
        denoiser_parameters, 'autoencoder_checkpoint', 'training_experiment_alt_id', str,
    )
    if autoencoder_alt_id != denoiser_autoencoder_alt_id:
        raise ValueError(
            f'{method_name} autoencoder_checkpoint->training_experiment_alt_id '
            f'{autoencoder_alt_id} differs from the denoiser\'s {denoiser_autoencoder_alt_id}'
        )

    dataset_names = list(SOURCE_DATASETS)
    if observes and 'station_observations' in parameters:
        dataset_names.append('station_metadata')
    if observes and 'soft_mask' in parameters:
        dataset_names.append('physical_climatology')
    source_paths = dataset_source_paths(parameters, dataset_names)
    denoiser_statistics = rolling_da.utils.saved_dataset_file_path(
        parameter(denoiser_parameters, 'dataset_sources', 'latent_statistics_dataset_alt_id', str)
    )
    if Path(source_paths['latent_statistics']).resolve() != Path(denoiser_statistics).resolve():
        raise ValueError(f'{method_name} latent statistics differ from denoiser training')
    return AssimilationConfig(
        alt_id=alt_id,
        method_name=method_name,
        parameters=parameters,
        denoiser_alt_id=denoiser_alt_id,
        denoiser_parameters=denoiser_parameters,
        autoencoder_alt_id=autoencoder_alt_id,
        autoencoder_parameters=autoencoder_parameters,
        source_paths=source_paths,
        model_group=model_group,
    )


# Models --------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class AssimilationModels:
    denoiser: torch.nn.Module
    prob_path: torch.nn.Module
    diffusion_frames: rolling_da.prob_path.DiffusionFrames
    autoencoder: torch.nn.Module


def load_denoiser(
    denoiser_parameters,
    denoiser_alt_id,
    checkpoint_target,
    frames_type,
    method_name,
    run_dir=rolling_da.utils.RUN_DIR,
):
    """Load a frozen denoiser and its diffusion schedule.

    Parameters
    ----------
    denoiser_parameters : mapping
        Denoiser training parameters.
    denoiser_alt_id : str
        Training experiment identifier.
    checkpoint_target : str
        Checkpoint selector.
    frames_type : type
        Required diffusion-frame class.
    method_name : str
        Method name used in validation errors.
    run_dir : str or path-like, optional
        Experiment storage root.

    Returns
    -------
    tuple
        Frozen denoiser, probability path and diffusion frames.
    """
    prob_path, diffusion_frames = denoiser_schedule(denoiser_parameters, frames_type, method_name)
    denoiser = load_denoiser_weights(
        denoiser_parameters, prob_path, diffusion_frames, denoiser_alt_id, checkpoint_target, run_dir,
    )
    return denoiser, prob_path, diffusion_frames


def denoiser_schedule(denoiser_parameters, frames_type, method_name):
    """Configure and validate a denoiser's probability path and frames.

    Parameters
    ----------
    denoiser_parameters : mapping
        Denoiser training parameters.
    frames_type : type
        Required diffusion-frame class.
    method_name : str
        Method name used in validation errors.

    Returns
    -------
    tuple
        Probability path and diffusion frames.

    Raises
    ------
    ValueError
        If the diffusion frames have the wrong type.
    """
    prob_path = rolling_da.prob_path.configure_prob_path(denoiser_parameters)
    diffusion_frames = rolling_da.prob_path.configure_diffusion_frames(denoiser_parameters)
    if not isinstance(diffusion_frames, frames_type):
        raise ValueError(
            f'{method_name} requires {frames_type.__name__}, but the denoiser uses '
            f'{type(diffusion_frames).__name__}'
        )
    return prob_path, diffusion_frames


def load_denoiser_weights(
    denoiser_parameters, prob_path, diffusion_frames, denoiser_alt_id, checkpoint_target, run_dir,
):
    """Build a frozen denoiser and load its training checkpoint.

    Parameters
    ----------
    denoiser_parameters : mapping
        Denoiser training parameters.
    prob_path : ProbabilityPath
        Denoiser probability path.
    diffusion_frames : DiffusionFrames
        Temporal diffusion schedule.
    denoiser_alt_id : str
        Training experiment identifier.
    checkpoint_target : str
        Checkpoint selector.
    run_dir : str or path-like
        Experiment storage root.

    Returns
    -------
    torch.nn.Module
        Frozen denoiser in evaluation mode.
    """
    backbone = rolling_da.ml_models.configure_model(denoiser_parameters)
    denoiser = rolling_da.ml_models.configure_denoiser(backbone, prob_path)
    module = rolling_da.train.Train(denoiser_parameters, denoiser, prob_path, diffusion_frames)
    checkpoint_path = rolling_da.ml_models.latest_task_checkpoint(
        denoiser_alt_id, checkpoint_target, '.ckpt', run_dir=run_dir,
    )
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    module.load_state_dict(checkpoint.get('state_dict', checkpoint), strict=True)
    return denoiser.eval().requires_grad_(False)


def load_models(config, frames_type, run_dir=rolling_da.utils.RUN_DIR):
    """Load the frozen denoiser and autoencoder named by an experiment.

    Parameters
    ----------
    config : AssimilationConfig
        Resolved experiment configuration.
    frames_type : type
        Required diffusion-frame class.
    run_dir : str or path-like, optional
        Experiment storage root.

    Returns
    -------
    AssimilationModels
        Loaded models and diffusion schedule.

    Raises
    ------
    ValueError
        If the autoencoder's latent shape or the denoiser's channel count does not
        match.
    """
    parameters = config.parameters
    denoiser, prob_path, diffusion_frames = load_denoiser(
        config.denoiser_parameters,
        config.denoiser_alt_id,
        parameter(parameters, config.model_group, 'training_checkpoint', str),
        frames_type,
        config.method_name,
        run_dir=run_dir,
    )
    autoencoder = rolling_da.ml_models.load_autoencoder(
        config.autoencoder_parameters,
        config.autoencoder_alt_id,
        parameter(parameters, 'autoencoder_checkpoint', 'training_checkpoint', str),
        run_dir=run_dir,
    )
    latent_channels = parameter(
        config.autoencoder_parameters, 'autoencoder', 'autoencoder_latent_channels', int,
    )
    expected_latent_shape = (*LATENT_GRID_SHAPE, latent_channels)
    if tuple(autoencoder.latent_shape) != expected_latent_shape:
        raise ValueError(
            f'Expected autoencoder latent shape {expected_latent_shape}, '
            f'got {tuple(autoencoder.latent_shape)}'
        )
    if parameter(config.denoiser_parameters, 'denoiser', 'in_channels', int) != latent_channels:
        raise ValueError('Denoiser and autoencoder latent channel counts differ')
    return AssimilationModels(
        denoiser=denoiser,
        prob_path=prob_path,
        diffusion_frames=diffusion_frames,
        autoencoder=autoencoder,
    )


# Parameter-group constructors ---------------------------------------------


@dataclass(frozen=True, kw_only=True)
class InferenceConfig:
    """Values of the ``denoiser_inference`` group and derived settings.

    Parameters
    ----------
    ensemble_size, batch_size, frame_count : int
        Ensemble size, sampling batch size and number of inference frames.
    first_datetime : str
        First inference date and hour.
    rng_seed : int
        Experiment random seed.
    window_sampling_steps : float
        Sampling steps per model window.
    sampling_steps_per_frame : int or None
        Derived rolling-sampler steps per frame, or None for uniform sampling.
    initial_state_noise_scale : float
        Standard deviation of initial latent-state noise.
    """
    ensemble_size: int
    batch_size: int
    frame_count: int
    first_datetime: str
    rng_seed: int
    window_sampling_steps: float
    sampling_steps_per_frame: int | None
    # Standard deviation of the noise added to the first frame's latent truth.
    initial_state_noise_scale: float

    @property
    def first_date(self):
        return datetime_tuple(self.first_datetime)


def configure_inference(parameters, diffusion_frames):
    """Read ``denoiser_inference``; derive the rolling sampler's steps per frame.

    ``sampling_steps_per_frame`` is ``None`` for frames that sample whole
    trajectories, which use ``window_sampling_steps`` directly.

    Parameters
    ----------
    parameters : mapping
        Experiment parameter groups.
    diffusion_frames : DiffusionFrames
        Model's temporal diffusion schedule.

    Returns
    -------
    InferenceConfig
        Validated inference settings.

    Raises
    ------
    ValueError
        If a frame, ensemble, batch or step count is not positive, the seed is negative,
        the noise scale is negative or non-finite, or ``first_datetime`` cannot be
        parsed.
    """
    group = 'denoiser_inference'
    frame_count = parameter(parameters, group, 'inference_frame_count', int)
    ensemble_size = parameter(parameters, group, 'ensemble_size', int)
    batch_size = parameter(parameters, group, 'batch_size', int)
    first_datetime = parameter(parameters, group, 'first_datetime', str)
    rng_seed = parameter(parameters, group, 'rng_seed', int)
    window_sampling_steps = parameter(parameters, group, 'window_sampling_steps', float)
    initial_state_noise_scale = parameter(parameters, group, 'initial_state_noise_scale', float)
    if frame_count < 1:
        raise ValueError('inference_frame_count must be positive')
    if ensemble_size < 1:
        raise ValueError('ensemble_size must be positive')
    if batch_size < 1:
        raise ValueError('denoiser_inference->batch_size must be positive')
    if rng_seed < 0:
        raise ValueError('rng_seed must be non-negative')
    if not math.isfinite(window_sampling_steps) or window_sampling_steps <= 0:
        raise ValueError('window_sampling_steps must be finite and positive')
    if not math.isfinite(initial_state_noise_scale) or initial_state_noise_scale < 0:
        raise ValueError('initial_state_noise_scale must be finite and non-negative')
    try:
        datetime_tuple(first_datetime)
    except ValueError as exc:
        raise ValueError(f'Parameter {group}->first_datetime: {exc}') from None

    sampling_steps_per_frame = None
    if isinstance(diffusion_frames, rolling_da.prob_path.RollingDiffusionFrames):
        # Truncation matches the filtering entrypoint this replaces.
        sampling_steps_per_frame = int(diffusion_frames.sampling_steps_per_frame(
            diffusion_frames.frame_count,
            diffusion_frames.clean_frame_count,
            window_sampling_steps,
        ))
        if sampling_steps_per_frame <= 0:
            raise ValueError('sampling_steps_per_frame must be a positive integer')
    return InferenceConfig(
        ensemble_size=ensemble_size,
        batch_size=batch_size,
        frame_count=frame_count,
        first_datetime=first_datetime,
        rng_seed=rng_seed,
        window_sampling_steps=window_sampling_steps,
        sampling_steps_per_frame=sampling_steps_per_frame,
        initial_state_noise_scale=initial_state_noise_scale,
    )


MMPSConfig = rolling_da.conditioning.MMPSSettings
CONDITIONING_GROUPS = ('mmps', 'soft_mask')


def mmps_config(parameters):
    """Read and validate the ``mmps`` parameter group.

    Parameters
    ----------
    parameters : mapping
        Experiment parameter groups.

    Returns
    -------
    MMPSConfig
        Validated MMPS settings.

    Raises
    ------
    ValueError
        If the coefficient or clip is negative or non-finite, or the iteration count is
        not positive.
    """
    config = MMPSConfig(
        coefficient=parameter(parameters, 'mmps', 'mmps_coefficient', float),
        clip=parameter(parameters, 'mmps', 'mmps_clip', float),
        tweedie_covariance=parameter(parameters, 'mmps', 'mmps_tweedie_covariance', bool),
        iterations=parameter(parameters, 'mmps', 'mmps_iterations', int),
    )
    if not math.isfinite(config.coefficient) or config.coefficient < 0:
        raise ValueError('mmps_coefficient must be finite and non-negative')
    if not math.isfinite(config.clip) or config.clip < 0:
        raise ValueError('mmps_clip must be finite and non-negative')
    if config.iterations < 1:
        raise ValueError('mmps_iterations must be positive')
    return config


def configure_mmps(parameters, denoiser, operator, observation, variance):
    """Wrap a denoiser with configured MMPS guidance.

    Parameters
    ----------
    parameters : mapping
        Experiment parameter groups.
    denoiser : torch.nn.Module
        Denoiser to guide.
    operator : callable
        Observation operator.
    observation, variance : torch.Tensor
        Observed values and error variance.

    Returns
    -------
    torch.nn.Module
        MMPS-guided denoiser.
    """
    settings = mmps_config(parameters)
    return rolling_da.conditioning.MMPSConditioning(
        settings, (settings.term(operator, observation, variance),),
    ).wrap_denoiser(denoiser)


def soft_mask_config(parameters):
    """Read and validate the ``soft_mask`` parameter group.

    Parameters
    ----------
    parameters : mapping
        Experiment parameter groups.

    Returns
    -------
    SoftMaskSettings
        Validated soft-mask settings.

    Raises
    ------
    ValueError
        If sigma is negative or non-finite, the kernel size is not a positive odd
        number, the resample count is not positive, the kriging range is not finite and
        positive, or the drift is unknown.
    """
    config = rolling_da.conditioning.SoftMaskSettings(
        sigma=parameter(parameters, 'soft_mask', 'soft_mask_sigma', float),
        kernel_size=parameter(parameters, 'soft_mask', 'soft_mask_kernel_size', int),
        resample_count=parameter(parameters, 'soft_mask', 'soft_mask_resample_count', int),
        kriging_range=parameter(parameters, 'soft_mask', 'soft_mask_kriging_range', float),
        kriging_drift=parameter(parameters, 'soft_mask', 'soft_mask_kriging_drift', str),
    )
    if not math.isfinite(config.sigma) or config.sigma < 0:
        raise ValueError('soft_mask_sigma must be finite and non-negative')
    if config.kernel_size < 1 or config.kernel_size % 2 == 0:
        raise ValueError('soft_mask_kernel_size must be a positive odd number of cells')
    if config.resample_count < 1:
        raise ValueError('soft_mask_resample_count must be positive')
    if not math.isfinite(config.kriging_range) or config.kriging_range <= 0:
        raise ValueError('soft_mask_kriging_range must be finite and positive')
    if config.kriging_drift not in rolling_da.conditioning.KRIGING_DRIFTS:
        raise ValueError(
            f'soft_mask_kriging_drift must be one of {rolling_da.conditioning.KRIGING_DRIFTS}, '
            f'got {config.kriging_drift!r}'
        )
    return config


def conditioning_kind(parameters):
    """Identify the experiment's conditioning group.

    Parameters
    ----------
    parameters : mapping
        Experiment parameter groups.

    Returns
    -------
    str
        The selected ``mmps`` or ``soft_mask`` group name.

    Raises
    ------
    ValueError
        If the experiment does not carry exactly one conditioning group.
    """
    present = [group for group in CONDITIONING_GROUPS if group in parameters]
    if len(present) != 1:
        raise ValueError(
            f'Expected exactly one conditioning group of {list(CONDITIONING_GROUPS)}, found {present}'
        )
    return present[0]


@dataclass(frozen=True)
class MMPSBuilder:
    """Build a window's MMPS conditioning in a picklable callable.

    Parameters
    ----------
    settings : MMPSConfig
        MMPS guidance and solver settings.
    """
    settings: MMPSConfig

    def __call__(self, conditioner, frames):
        operator = frames.operator
        if frames.state is not None:
            operator = rolling_da.conditioning.ObservedState(operator, frames.state)
        return rolling_da.conditioning.MMPSConditioning(self.settings, (
            self.settings.term(operator, frames.observation, frames.variance),
        ))


@dataclass(frozen=True)
class SoftMaskBuilder:
    """Build a window's observation soft mask, caching fields by frame.

    Parameters
    ----------
    settings : SoftMaskSettings
        Soft-mask and kriging settings.
    grid : Grid
        Physical observation grid.
    operator : ObservationOperator
        Physical observation selections.
    climatology : Climatology
        Physical climatology used for the known field.
    dates : torch.Tensor
        Per-frame date features.
    autoencoder : torch.nn.Module
        Autoencoder used to correct latent estimates.
    latent_mean, latent_effective_std : torch.Tensor
        Latent normalization statistics.
    """
    settings: 'rolling_da.conditioning.SoftMaskSettings'
    grid: 'rolling_da.conditioning.Grid'
    operator: 'rolling_da.appa.observations.ObservationOperator'
    climatology: 'rolling_da.climatology.Climatology'
    dates: torch.Tensor
    autoencoder: torch.nn.Module
    latent_mean: torch.Tensor
    latent_effective_std: torch.Tensor

    def __call__(self, conditioner, frames):
        conditioning = rolling_da.conditioning
        device = frames.timestamps.device
        fields = []
        for frame_index, observation in zip(frames.frame_indices, frames.observations):
            if frame_index not in conditioner.fields:
                built = conditioning.frame_field(
                    self.settings, self.operator, self.grid, frame_index, observation,
                    self.climatology.frame(self.dates[frame_index].tolist()),
                )
                conditioner.fields[frame_index] = conditioning.FrameField(
                    built.mask.to(device), built.known.to(device),
                )
            fields.append(conditioner.fields[frame_index])
        return conditioning.ObservationSoftMask(
            tuple(fields),
            self.autoencoder,
            self.latent_mean.to(device),
            self.latent_effective_std.to(device),
            frames.timestamps,
            frames.context,
            self.settings.resample_count,
            frames.state,
        )


def configure_conditioning(parameters, models, data):
    """Build the method's :class:`~rolling_da.conditioning.ObservationConditioner`.

    It reads the ``mmps`` or ``soft_mask`` group, whichever the experiment carries.
    The soft mask needs the data's grid coordinates and climatology.

    Parameters
    ----------
    parameters : mapping
        Experiment parameter groups.
    models : AssimilationModels
        Loaded models.
    data : AssimilationData
        Prepared grid, dates, observations and normalization.

    Returns
    -------
    ObservationConditioner
        Window conditioning factory.

    Raises
    ------
    ValueError
        If soft-mask conditioning lacks grid coordinates or a climatology, or the
        coordinates do not match the physical grid.
    """
    conditioning = rolling_da.conditioning
    if conditioning_kind(parameters) == 'mmps':
        return conditioning.ObservationConditioner('mmps', 1, MMPSBuilder(mmps_config(parameters)))

    settings = soft_mask_config(parameters)
    if data.latitudes is None or data.longitudes is None:
        raise ValueError('soft_mask conditioning needs the physical grid coordinates')
    if getattr(data, 'climatology', None) is None:
        raise ValueError(
            'soft_mask conditioning needs dataset_sources->physical_climatology_dataset_alt_id'
        )
    grid = conditioning.Grid(data.latitudes, data.longitudes)
    if grid.shape != tuple(data.physical_grid_shape):
        raise ValueError('Grid coordinates do not match the physical grid shape')
    return conditioning.ObservationConditioner('soft_mask', settings.resample_count, SoftMaskBuilder(
        settings, grid, data.observation_operator, data.climatology, data.dates,
        models.autoencoder, data.latent_mean, data.latent_effective_std,
    ))


def trajectory_geometry(frame_count, blanket_size, blanket_overlap_frac):
    """Calculate a padded trajectory's frame count and blanket stride.

    Parameters
    ----------
    frame_count : int
        Requested trajectory length.
    blanket_size : int
        Number of frames in each blanket.
    blanket_overlap_frac : float
        Fraction of blanket frames that overlap.

    Returns
    -------
    tuple of int
        Padded frame count and blanket stride.

    Raises
    ------
    ValueError
        If the frame count or blanket size is not positive, or the overlap fraction is
        outside ``[0, 1)``.
    """
    if frame_count < 1:
        raise ValueError('inference_frame_count must be positive')
    if blanket_size < 1:
        raise ValueError('blanket_size must be positive')
    if not 0 <= blanket_overlap_frac < 1:
        raise ValueError('blanket_overlap_frac must be between in [0, 1)')
    blanket_overlap = int(blanket_size * blanket_overlap_frac)
    blanket_stride = blanket_size - blanket_overlap
    padded_frame_count = max(frame_count, blanket_size)
    remainder = (padded_frame_count - blanket_size) % blanket_stride
    if remainder:
        padded_frame_count += blanket_stride - remainder
    return padded_frame_count, blanket_stride


def configure_initial_state_guidance(parameters, inference):
    """Read ``reanalysis->initial_state_guidance``: the MMPS variance of the first frame, or ``None``.

    With guidance, reanalysis also observes its first frame's latent state: the
    latent truth plus ``initial_state_noise_scale`` noise, with that scale squared as
    the variance. It needs MMPS conditioning and a positive scale.

    Parameters
    ----------
    parameters : mapping
        Experiment parameter groups.
    inference : InferenceConfig
        Inference settings including initial-state noise scale.

    Returns
    -------
    float or None
        Initial-state observation variance, or None when guidance is disabled.

    Raises
    ------
    ValueError
        If guidance is requested without MMPS conditioning or with a non-positive
        initial-state noise scale.
    """
    if not parameter(parameters, 'reanalysis', 'initial_state_guidance', bool):
        return None
    if conditioning_kind(parameters) != 'mmps':
        raise ValueError('reanalysis->initial_state_guidance needs mmps conditioning')
    if inference.initial_state_noise_scale <= 0:
        raise ValueError(
            'reanalysis->initial_state_guidance needs a positive denoiser_inference->initial_state_noise_scale'
        )
    return inference.initial_state_noise_scale ** 2


def configure_trajectory(parameters, inference, diffusion_frames):
    """Configure padded trajectory geometry from the ``reanalysis`` group.

    Parameters
    ----------
    parameters : mapping
        Experiment parameter groups.
    inference : InferenceConfig
        Inference frame count.
    diffusion_frames : DiffusionFrames
        Model's temporal diffusion schedule.

    Returns
    -------
    tuple of int
        Padded frame count and blanket stride.
    """
    return trajectory_geometry(
        inference.frame_count,
        diffusion_frames.frame_count,
        parameter(parameters, 'reanalysis', 'blanket_overlap_frac', float),
    )


# Data ----------------------------------------------------------------------


@dataclass(kw_only=True)
class AssimilationData:
    """Inputs every assimilation method shares for one experiment.

    Parameters
    ----------
    dates : torch.Tensor
        Date features for the prepared frames.
    assimilation_frame_count : int
        Number of frames to assimilate.
    latent_mean, latent_effective_std : torch.Tensor
        Latent normalization statistics.
    physical_data_module : LightningDataModule
        Source of physical truth and context.
    physical_grid_shape : tuple of int
        Physical latitude and longitude dimensions.
    physical_channel_count, context_channel_count : int
        Numbers of physical state and context channels.
    latent_data_module : LightningDataModule
        Source of latent truth.
    latent_shape : tuple of int
        Latent grid height, width and channels.
    latitudes, longitudes : torch.Tensor or None, optional
        Physical grid coordinates.
    climatology : Climatology or None, optional
        Physical climatology for observation soft masks.
    """
    dates: torch.Tensor
    assimilation_frame_count: int
    latent_mean: torch.Tensor
    latent_effective_std: torch.Tensor
    physical_data_module: pl.LightningDataModule
    physical_grid_shape: tuple[int, int]
    physical_channel_count: int
    context_channel_count: int
    latent_data_module: pl.LightningDataModule
    latent_shape: tuple[int, int, int]
    latitudes: torch.Tensor | None = None
    longitudes: torch.Tensor | None = None
    climatology: 'rolling_da.climatology.Climatology | None' = None


@dataclass(kw_only=True)
class FilteringData(AssimilationData):
    observation_operator: rolling_da.appa.observations.ObservationOperator
    seeds: 'Seeds'


@dataclass(kw_only=True)
class ReanalysisData(AssimilationData):
    padded_frame_count: int
    blanket_size: int
    blanket_stride: int
    observation_operator: rolling_da.appa.observations.ObservationOperator
    seeds: 'Seeds'
    member_id: int


def extend_data(data, data_type, **values):
    """Copy shared data fields into a method-specific data object.

    Parameters
    ----------
    data : AssimilationData
        Shared data.
    data_type : type
        Destination data class.
    **values
        Method-specific field values.

    Returns
    -------
    AssimilationData
        New instance of ``data_type``.
    """
    shared = {field.name: getattr(data, field.name) for field in fields(AssimilationData)}
    return data_type(**{**shared, **values})


def filter_date_count(inference, diffusion_frames):
    """Calculate the number of dates needed for filtering and its lookahead.

    Parameters
    ----------
    inference : InferenceConfig
        Inference frame count.
    diffusion_frames : DiffusionFrames
        Rolling window schedule.

    Returns
    -------
    int
        Number of required dates.
    """
    return (
        inference.frame_count
        + diffusion_frames.frame_count
        - diffusion_frames.clean_frame_count
        - 1
    )


def configure_latent_data_module(
    path,
    stats_path,
    first_datetime,
    assimilation_frame_count,
    extra_date_count,
    sample_stride,
    latent_noise_level,
):
    if sample_stride < 1 or not float(sample_stride).is_integer():
        raise ValueError('sample_stride must be a positive integer')
    sample_stride = int(sample_stride)
    required_count = assimilation_frame_count + extra_date_count
    with xr.open_dataset(path, engine='h5netcdf', phony_dims='sort') as dataset:
        dates = np.asarray(dataset['dates'].values)
        matches = np.nonzero((dates == first_datetime).all(axis=1))[0]
        if len(matches) != 1:
            raise ValueError(
                f'Expected one latent first datetime {first_datetime}, found {len(matches)}'
            )
        indices = matches.item() + np.arange(required_count) * sample_stride
        if len(indices) and indices[-1] >= len(dates):
            raise ValueError('Latent dataset does not contain enough future timestamps')
        selected_dates = torch.as_tensor(dates[indices], dtype=torch.int64)
        latent_shape = dataset['latents'].shape[1:]

    if latent_shape[0] != math.prod(LATENT_GRID_SHAPE):
        raise ValueError(
            f'Expected {math.prod(LATENT_GRID_SHAPE)} latent positions, found {latent_shape[0]}'
        )
    start = datetime.datetime(*selected_dates[0].tolist(), tzinfo=datetime.UTC)
    end = datetime.datetime(
        *selected_dates[assimilation_frame_count - 1].tolist(), tzinfo=datetime.UTC,
    )
    data_module = rolling_da.datasets.WindowsDataset(
        Path(path),
        Path(stats_path),
        dict(val_start=start, val_end=end),
        frame_count=1,
        window_stride=1,
        sample_stride=sample_stride,
        batch_size=1,
        latent_noise_level=latent_noise_level,
        num_workers=0,
    )
    if latent_shape[-1] != len(data_module.stats_mean):
        raise ValueError('Latent statistics do not match latent channel count')
    return (
        selected_dates,
        data_module.stats_mean,
        data_module.stats_std,
        data_module,
        (*LATENT_GRID_SHAPE, latent_shape[-1]),
    )


def configure_physical_data_module(path, stats_path, dates, sample_stride=1):
    start = dates[0].tolist()
    end = dates[-1].tolist()
    transform = rolling_da.appa.data.transforms.StandardizeTransform(
        stats_path,
        state_variables=ERA5_VARIABLES,
        context_variables=CONTEXT_VARIABLES,
        levels=SUB_PRESSURE_LEVELS,
    )
    return rolling_da.datasets.ERA5FramesDataset(
        path,
        batch_size=1,
        frame_count=1,
        sample_stride=sample_stride,
        start_and_end_datetimes=dict(
            val_start=datetime.datetime(*start, tzinfo=datetime.UTC),
            val_end=datetime.datetime(*end, tzinfo=datetime.UTC),
        ),
        state_variables=ERA5_VARIABLES,
        context_variables=CONTEXT_VARIABLES,
        levels=SUB_PRESSURE_LEVELS,
        transform=transform,
    )


def physical_metadata(path):
    """Read physical grid coordinates and channel counts.

    Parameters
    ----------
    path : str or path-like
        Physical ERA5 Zarr store.

    Returns
    -------
    tuple
        Latitudes, longitudes, state channel count and context channel count.

    Raises
    ------
    ValueError
        If physical ERA5 lacks a requested variable.
    """
    with xr.open_zarr(path) as dataset:
        missing = set(ERA5_VARIABLES + CONTEXT_VARIABLES) - set(dataset.data_vars)
        if missing:
            raise ValueError(f'Physical ERA5 is missing variables: {sorted(missing)}')
        latitudes = torch.as_tensor(dataset.latitude.values)
        longitudes = torch.as_tensor(dataset.longitude.values)
        level_count = len(dataset.sel(level=SUB_PRESSURE_LEVELS).level)
        physical_channel_count = sum(
            level_count if 'level' in dataset[name].dims else 1
            for name in ERA5_VARIABLES
        )
        context_channel_count = sum(
            level_count if 'level' in dataset[name].dims else 1
            for name in CONTEXT_VARIABLES
        )
    return latitudes, longitudes, physical_channel_count, context_channel_count


def prepare_data(config, inference, date_count):
    """Load ``date_count`` dates from the start date, and the data modules.

    Data modules cover the ``inference.frame_count`` assimilation frames; the extra
    dates give the method's lookahead. With satellite observations of a single
    frame, one more date is loaded so the orbit has a frame interval.

    Parameters
    ----------
    config : AssimilationConfig
        Resolved experiment configuration.
    inference : InferenceConfig
        Inference dates and frame count.
    date_count : int
        Number of dates required, including lookahead.

    Returns
    -------
    AssimilationData
        Prepared dates, data modules and normalization.

    Raises
    ------
    ValueError
        If there are fewer dates than frames, or the physical, context or latent channel
        counts do not match the autoencoder.
    """
    frame_count = inference.frame_count
    if date_count < frame_count:
        raise ValueError('An assimilation needs at least one date per assimilation frame')
    if 'satellite_observations' in config.parameters and frame_count == 1:
        date_count = max(date_count, 2)
    autoencoder = config.autoencoder_parameters
    stride = parameter(config.denoiser_parameters, 'dataset_window', 'window_stride', int)
    (
        dates,
        latent_mean,
        latent_effective_std,
        latent_data_module,
        latent_shape,
    ) = configure_latent_data_module(
        config.source_paths['latent_era5'],
        config.source_paths['latent_statistics'],
        inference.first_date,
        frame_count,
        date_count - frame_count,
        stride,
        parameter(autoencoder, 'autoencoder', 'autoencoder_latent_noise_level', float),
    )
    latitudes, longitudes, physical_channel_count, context_channel_count = (
        physical_metadata(config.source_paths['physical_era5'])
    )
    physical_data_module = configure_physical_data_module(
        config.source_paths['physical_era5'],
        config.source_paths['physical_statistics'],
        dates[:frame_count],
        sample_stride=stride,
    )
    if physical_channel_count != parameter(autoencoder, 'autoencoder', 'in_channels', int):
        raise ValueError('Physical channel count does not match autoencoder')
    if context_channel_count != parameter(autoencoder, 'autoencoder', 'autoencoder_context_channels', int):
        raise ValueError('Physical context count does not match autoencoder')
    if latent_shape[-1] != parameter(autoencoder, 'autoencoder', 'autoencoder_latent_channels', int):
        raise ValueError('Latent channel count does not match autoencoder')
    return AssimilationData(
        dates=dates,
        assimilation_frame_count=frame_count,
        latent_mean=latent_mean,
        latent_effective_std=latent_effective_std,
        physical_data_module=physical_data_module,
        physical_grid_shape=(len(latitudes), len(longitudes)),
        physical_channel_count=physical_channel_count,
        context_channel_count=context_channel_count,
        latent_data_module=latent_data_module,
        latent_shape=latent_shape,
        latitudes=latitudes,
        longitudes=longitudes,
        climatology=(
            rolling_da.climatology.Climatology(
                config.source_paths['physical_climatology'],
                config.source_paths['physical_statistics'],
                latitudes,
                longitudes,
            )
            if 'physical_climatology' in config.source_paths else None
        ),
    )


def latent_truth(config, frame_count):
    """Reload the normalized latent truth of the first ``frame_count`` assimilation frames.

    Reads the same latent data module :func:`prepare_data` builds, so frame ``i``
    equals the truth :func:`check_frame` gave the method. Returns the truth
    ``(frames, *latent_shape)`` and its dates ``(frames, 4)``.

    Parameters
    ----------
    config : AssimilationConfig
        Resolved experiment configuration.
    frame_count : int
        Number of frames to load.

    Returns
    -------
    truth, dates : torch.Tensor
        Normalized latent truth and matching date features.

    Raises
    ------
    ValueError
        If a latent frame is misdated, or the frame count or shape is wrong.
    """
    first_date = datetime_tuple(parameter(config.parameters, 'denoiser_inference', 'first_datetime', str))
    dates, _, _, data_module, latent_shape = configure_latent_data_module(
        config.source_paths['latent_era5'],
        config.source_paths['latent_statistics'],
        first_date,
        frame_count,
        0,
        parameter(config.denoiser_parameters, 'dataset_window', 'window_stride', int),
        parameter(config.autoencoder_parameters, 'autoencoder', 'autoencoder_latent_noise_level', float),
    )
    data_module.setup('validate')
    try:
        frames = []
        for frame_index, batch in enumerate(data_module.val_dataloader()):
            if not torch.equal(batch['datetime'][0, 0].to(dates), dates[frame_index]):
                raise ValueError(f'Latent ERA5 frame {frame_index} is not dated {dates[frame_index].tolist()}')
            frames.append(batch['x'][0, 0])
    finally:
        data_module.teardown('validate')
    if len(frames) != frame_count or tuple(frames[0].shape) != tuple(latent_shape):
        raise ValueError(f'Latent ERA5 gave {len(frames)} frames, not {frame_count} of shape {latent_shape}')
    return torch.stack(frames), dates


# Observations and seeds ----------------------------------------------------


def seed_from(sequence):
    """Draw a nonnegative 63-bit seed from a seed sequence.

    Parameters
    ----------
    sequence : numpy.random.SeedSequence
        Seed sequence.

    Returns
    -------
    int
        Nonnegative 63-bit seed.
    """
    return int(sequence.generate_state(1, dtype=np.uint64)[0] % (2**63 - 1))


# Bump when any stream's derivation changes; checkpoints refuse to resume across it.
SEEDING_VERSION = 2
# Fixed per stream, so adding a stream never shifts an existing one.
STREAM_IDS = {'station_mask': 0, 'observation': 1, 'member': 2, 'initial_state': 3}


def _words(value):
    """Encode a non-negative integer as uint32 words prefixed by their count.

    The prefix makes a sequence of encoded keys injective, so different key tuples
    never produce the same entropy.

    Parameters
    ----------
    value : int
        Nonnegative integer to encode.

    Returns
    -------
    list of int
        Word count followed by little-endian uint32 words.

    Raises
    ------
    ValueError
        If a key is not a non-negative integer.
    """
    if not isinstance(value, numbers.Integral) or isinstance(value, bool) or value < 0:
        raise ValueError(f'Seed keys must be non-negative integers, got {value!r}')
    value = int(value)
    words = []
    while True:
        words.append(value & 0xFFFFFFFF)
        value >>= 32
        if not value:
            return [len(words), *words]


def stream_seed(rng_seed, stream, *keys):
    """Derive a seed for a named and keyed experiment random stream.

    Parameters
    ----------
    rng_seed : int
        Experiment random seed.
    stream : str
        Stream name.
    *keys : int
        Nonnegative keys distinguishing realizations within the stream.

    Returns
    -------
    int
        Derived random seed.

    Raises
    ------
    ValueError
        If ``stream`` is not in ``STREAM_IDS`` or a key is not a non-negative integer.
    """
    if stream not in STREAM_IDS:
        raise ValueError(f'Unknown random stream {stream!r}; add it to STREAM_IDS')
    entropy = _words(rng_seed) + [STREAM_IDS[stream]]
    for key in keys:
        entropy += _words(key)
    return seed_from(np.random.SeedSequence(entropy))


def start_key(first_datetime):
    """Encode a start date as an integer seed key.

    Parameters
    ----------
    first_datetime : datetime.datetime or str
        Start date and hour.

    Returns
    -------
    int
        Date represented as ``YYYYMMDDHH``.
    """
    year, month, day, hour = datetime_tuple(first_datetime)
    return ((year * 100 + month) * 100 + day) * 100 + hour


@dataclass(frozen=True, kw_only=True)
class Seeds:
    """Seeds of one experiment and start date, all drawn from :func:`stream_seed`.

    Observation noise depends only on the experiment seed, start date and frame, and
    a member's noise only on the experiment seed, start date and member ID, so no
    result depends on the method, the rank count or the order frames are visited.
    Station locations do not depend on the start date. A member's noised initial
    state (reanalysis guidance) has its own stream, keyed like the member's.

    Parameters
    ----------
    rng_seed : int
        Experiment random seed.
    start : int
        Integer key for the start date.
    """
    rng_seed: int
    start: int

    @property
    def station(self):
        return stream_seed(self.rng_seed, 'station_mask')

    def observation(self, frame_index):
        return stream_seed(self.rng_seed, 'observation', self.start, frame_index)

    def member(self, member_id):
        return stream_seed(self.rng_seed, 'member', self.start, member_id)

    def initial_state(self, member_id):
        return stream_seed(self.rng_seed, 'initial_state', self.start, member_id)

    def provenance(self):
        """Return the seed provenance recorded in output artifacts.

        Returns
        -------
        dict
            Seeding version, experiment seed and start-date key.
        """
        return {'seeding_version': SEEDING_VERSION, 'rng_seed': self.rng_seed, 'start_seed': self.start}


def noised_initial_state(truth, scale, seed):
    """``truth`` plus ``scale`` times standard normal noise drawn on the CPU from ``seed``.

    Drawn on the CPU so the noise does not depend on the device or on any sampling stream.

    Parameters
    ----------
    truth : torch.Tensor
        Initial latent truth.
    scale : float
        Noise standard deviation.
    seed : int
        CPU random generator seed.

    Returns
    -------
    torch.Tensor
        Truth plus independently sampled noise.
    """
    generator = torch.Generator().manual_seed(seed)
    noise = torch.randn(truth.shape, generator=generator, dtype=torch.float32)
    return truth + scale * noise.to(truth)


def derive_seeds(rng_seed, first_datetime):
    return Seeds(rng_seed=rng_seed, start=start_key(first_datetime))


class FrameObservations(Protocol):
    def __call__(self, frame_index: int, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample observations for one frame.

        Parameters
        ----------
        frame_index : int
            Frame index.
        state : torch.Tensor
            Physical state of shape ``(positions, channels)``.

        Returns
        -------
        observation, variance : torch.Tensor
            Observation values and corresponding error variances.
        """


@dataclass
class SampledObservations:
    """Observations sampled on the fly, each frame from its own seeded generator.

    Realizations depend only on the experiment seed, start date and frame index,
    on the device ``state`` is on; a CPU run does not reproduce a GPU run's noise.

    Parameters
    ----------
    operator : ObservationOperator
        Observation selections and error model.
    rng_seed : int
        Experiment random seed.
    start_seed : int
        Start-date seed key.
    """
    operator: rolling_da.appa.observations.ObservationOperator
    rng_seed: int
    start_seed: int
    _operators: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    def __call__(self, frame_index, state):
        operator = self._operators.get(state.device)
        if operator is None:
            operator = self._operators[state.device] = self.operator.to(state.device)
        seed = stream_seed(self.rng_seed, 'observation', self.start_seed, frame_index)
        generator = torch.Generator(device=state.device).manual_seed(seed)
        observation, variance = operator.sample(state[None], frame_index, generator)
        return observation[0], variance


def sampled_observations(data):
    """Build the sampled observation provider for prepared data.

    Parameters
    ----------
    data : FilteringData or ReanalysisData
        Data containing the observation operator and seeds.

    Returns
    -------
    SampledObservations
        Seeded frame observation provider.
    """
    return SampledObservations(data.observation_operator, data.seeds.rng_seed, data.seeds.start)


def _channel_indices(parameters, group, channel_count, label):
    channel_indices = torch.arange(
        parameter(parameters, group, 'variable_low', int),
        parameter(parameters, group, 'variable_high', int) + 1,
    )
    if (
        len(channel_indices) == 0
        or channel_indices[0] < 0
        or channel_indices[-1] >= channel_count
    ):
        raise ValueError(
            f'{label} channel range {group}->variable_low..variable_high is outside '
            'the physical state'
        )
    return channel_indices


def build_observation_operator(config, data, inference, seeds):
    """Build an experiment's station and satellite observation operator.

    Parameters
    ----------
    config : AssimilationConfig
        Resolved experiment configuration.
    data : AssimilationData
        Prepared physical grid and dates.
    inference : InferenceConfig
        Inference settings.
    seeds : Seeds
        Seeds used to select observation locations.

    Returns
    -------
    ObservationOperator
        Configured observation sources and error models.

    Raises
    ------
    ValueError
        If neither observation group is given, no station maps to the grid, the
        satellite timestamps are not evenly spaced in whole hours, or a satellite
        parameter is out of range.
    RuntimeError
        If the satellite mask count does not match the assimilation dates.
    """
    parameters = config.parameters
    stations = parameters.get('station_observations')
    satellites = parameters.get('satellite_observations')
    if stations is None and satellites is None:
        raise ValueError('At least one of station_observations and satellite_observations is required')
    frame_count = inference.frame_count
    sources = []
    if stations is not None:
        station_indices = rolling_da.appa.observations.create_observation_mask(
            polars.read_csv(config.source_paths['station_metadata']),
            data.latitudes,
            data.longitudes,
            num_stations=parameter(parameters, 'station_observations', 'num_stations', int),
            seed=seeds.station,
        )
        channel_indices = _channel_indices(
            parameters, 'station_observations', data.physical_channel_count, 'Station',
        )
        if len(station_indices) == 0:
            raise ValueError('No station locations map to the physical grid')
        sources.append(rolling_da.appa.observations.ObservationSource(
            name='station',
            spatial_indices=(station_indices,),
            channel_indices=channel_indices,
            variance=parameter(parameters, 'station_observations', 'observation_variance', float),
            artifact_metadata={'station_seed': seeds.station},
        ))

    if satellites is not None:
        group = 'satellite_observations'
        channel_indices = _channel_indices(
            parameters, group, data.physical_channel_count, 'Satellite',
        )
        orbit_dates = [
            datetime.datetime(*date.tolist())
            for date in data.dates[:max(frame_count, 2)]
        ]
        intervals = [
            (end - start).total_seconds() / 3600
            for start, end in zip(orbit_dates, orbit_dates[1:])
        ]
        interval_hours = intervals[0]
        if interval_hours <= 0 or not interval_hours.is_integer():
            raise ValueError('Satellite assimilation interval must be whole hours')
        if any(interval != interval_hours for interval in intervals[1:]):
            raise ValueError('Satellite assimilation timestamps must be evenly spaced')
        orbital_altitude = parameter(parameters, group, 'orbital_altitude', float)
        obs_freq = parameter(parameters, group, 'obs_freq', int)
        fov = parameter(parameters, group, 'fov', float)
        if not math.isfinite(orbital_altitude) or orbital_altitude <= 0:
            raise ValueError(f'{group}->orbital_altitude must be finite and positive')
        if obs_freq < 1:
            raise ValueError(f'{group}->obs_freq must be positive')
        if not 0 < fov <= 180:
            raise ValueError(f'{group}->fov must be in (0, 180]')
        satellite_indices = rolling_da.appa.observations.create_past_hour_satellite_masks(
            frame_count=frame_count,
            frame_interval_hours=int(interval_hours),
            orbital_altitude=orbital_altitude,
            inclination=parameter(parameters, group, 'inclination', float),
            initial_phase=parameter(parameters, group, 'initial_phase', float),
            obs_freq=obs_freq,
            fov=fov,
            latitudes=data.latitudes,
            longitudes=data.longitudes,
        )
        if len(satellite_indices) != frame_count:
            raise RuntimeError('Satellite mask count does not match assimilation dates')
        sources.append(rolling_da.appa.observations.ObservationSource(
            name='satellite',
            spatial_indices=satellite_indices,
            channel_indices=channel_indices,
            variance=parameter(parameters, group, 'observation_variance', float),
            frame_dependent=True,
            artifact_metadata={'parameters': satellites},
        ))
    return rolling_da.appa.observations.ObservationOperator(tuple(sources))


# Method helpers ------------------------------------------------------------


def check_frame(batch, expected_date, data):
    """Check one combined physical and latent frame against its expected date.

    Returns the physical state and context as ``(positions, channels)`` and the latent
    truth, on the batch's device.

    Parameters
    ----------
    batch : mapping
        Combined physical and latent data batch.
    expected_date : torch.Tensor
        Expected frame date.
    data : AssimilationData
        Expected grid and channel metadata.

    Returns
    -------
    tuple of torch.Tensor
        Physical state, physical context and latent truth.

    Raises
    ------
    ValueError
        If a frame has an unexpected shape or date, or the physical grid does not match
        its coordinates.
    """
    physical = batch['physical']
    latent = batch['latent']
    if physical['state'].shape[:3] != (1, 1, data.physical_channel_count):
        raise ValueError('Physical ERA5 frame has an unexpected state shape')
    if physical['context'].shape[:3] != (1, 1, data.context_channel_count):
        raise ValueError('Physical ERA5 frame has an unexpected context shape')
    if tuple(latent['x'].shape[2:]) != tuple(data.latent_shape):
        raise ValueError('Latent ERA5 frame has an unexpected shape')
    for label, date in (('Physical', physical['time']), ('Latent', latent['datetime'])):
        date = date[0, 0].to(device=expected_date.device, dtype=expected_date.dtype)
        if not torch.equal(date, expected_date):
            raise ValueError(
                f'{label} ERA5 datetime {date.tolist()} does not match '
                f'expected datetime {expected_date.tolist()}'
            )
    state = rearrange(physical['state'][0, 0], 'C H W -> (H W) C').contiguous()
    if len(state) != math.prod(data.physical_grid_shape):
        raise ValueError('Physical ERA5 grid does not match its coordinates')
    context = rearrange(physical['context'][0, 0], 'C H W -> (H W) C').contiguous()
    return state, context, latent['x'][0, 0]


def source_residual_rmse(operator, frame_index, residual):
    """Calculate residual RMSE by observation source.

    Parameters
    ----------
    operator : ObservationOperator
        Observation source selections.
    frame_index : int
        Frame index.
    residual : torch.Tensor
        Residual vector in operator order.

    Returns
    -------
    dict
        Source-specific RMSE metrics.
    """
    return {
        f'{name}_residual_rmse': residual[source_slice].square().mean().sqrt().item()
        for name, source_slice in operator.source_slices(frame_index).items()
    }


def setup_data_modules(data_modules, frame_count, *, load, method_name, start=0):
    """Set up validation data modules and combine their loaders from frame ``start``.

    Ranks that do not ``load`` get placeholder loaders of the same length, so every
    rank runs the same validation steps. A resumed task passes the first frame it
    has not committed as ``start``; batch ``i`` is then frame ``start + i``. Returns
    the loader and the modules set up, which :func:`teardown_data_modules` takes.

    Parameters
    ----------
    data_modules : mapping
        Data modules keyed by loader name.
    frame_count : int
        Total number of frames.
    load : bool
        Whether this rank loads data instead of placeholders.
    method_name : str
        Method name used in errors.
    start : int, optional
        First uncommitted frame.

    Returns
    -------
    tuple
        Combined loader and list of data modules set up.

    Raises
    ------
    ValueError
        If the start frame is out of range or a dataloader length does not match the
        assimilation dates.
    """
    if not 0 <= start <= frame_count:
        raise ValueError(f'{method_name} cannot start at frame {start} of {frame_count}')
    if not load:
        return CombinedLoader({
            name: DataLoader(range(start, frame_count), batch_size=1, shuffle=False)
            for name in data_modules
        }, mode='min_size'), []
    set_up = []
    loaders = {}
    for name, data_module in data_modules.items():
        data_module.setup('validate')
        set_up.append(data_module)
        loaders[name] = data_module.val_dataloader()
    if any(len(loader) != frame_count for loader in loaders.values()):
        raise ValueError(f'{method_name} dataloader lengths do not match assimilation dates')
    if start:
        loaders = {
            name: DataLoader(
                Subset(loader.dataset, range(start, frame_count)),
                batch_size=1,
                shuffle=False,
                collate_fn=loader.collate_fn,
                num_workers=loader.num_workers,
            )
            for name, loader in loaders.items()
        }
    return CombinedLoader(loaders, mode='min_size'), set_up


def teardown_data_modules(set_up):
    while set_up:
        set_up.pop().teardown('validate')


# Outputs -------------------------------------------------------------------


def atomic_torch_save(value, path):
    """Atomically save a PyTorch value.

    Parameters
    ----------
    value : object
        Value to serialize.
    path : str or path-like
        Destination path.
    """
    path = Path(path)
    temporary_path = path.with_name(f'.{path.name}.tmp')
    try:
        torch.save(value, temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def write_outputs(output_dir, *, member_ids, analyses, timestamps, operator, provenance):
    """Write the output contract every assimilation method shares.

    ``trajectories.pt`` is written last, so its presence means the outputs are
    complete. Mask files of sources the operator does not have are removed.

    Parameters
    ----------
    output_dir : str or path-like
        Destination directory.
    member_ids : sequence of int
        Ensemble member identifiers.
    analyses : torch.Tensor
        Latent ensemble trajectories.
    timestamps : torch.Tensor
        Per-frame date features.
    operator : ObservationOperator
        Observation sources whose masks are written.
    provenance : mapping
        Seed provenance included in output artifacts.

    Raises
    ------
    ValueError
        If the member IDs or timestamps do not match the analyses.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    member_ids = torch.as_tensor(member_ids).detach().cpu()
    analyses = analyses.detach().cpu()
    timestamps = timestamps.detach().cpu()
    if len(member_ids) != len(analyses):
        raise ValueError('Every analysis trajectory needs one member ID')
    if analyses.shape[1] != len(timestamps):
        raise ValueError('Analyses and timestamps cover different frames')
    atomic_torch_save(timestamps, output_dir/'timestamps.pt')
    payloads = {} if operator is None else operator.artifact_payloads(timestamps, provenance)
    for name in MASK_ARTIFACTS:
        if name not in payloads:
            (output_dir/name).unlink(missing_ok=True)
    for name, payload in payloads.items():
        atomic_torch_save(payload, output_dir/name)
    atomic_torch_save(
        {'member_ids': member_ids, 'analyses': analyses},
        output_dir/'trajectories.pt',
    )


def latent_crps(ensemble, truth):
    """Fair CRPS of ``ensemble`` (members first) against ``truth``, averaged over elements.

    ``mean |x_i - y| - sum_ij |x_i - x_j| / (2 M (M - 1))``, the estimator
    ``trajectory_decoding`` uses. The pair sum comes from the sorted members,
    ``sum_ij |x_i - x_j| = 2 sum_k (2k - M + 1) x_(k)``, so it needs no M x M
    tensor. One member gives the mean absolute error.

    Parameters
    ----------
    ensemble : torch.Tensor
        Ensemble with members in the first dimension.
    truth : torch.Tensor
        Truth matching the remaining ensemble dimensions.

    Returns
    -------
    torch.Tensor
        Mean fair CRPS over state elements.

    Raises
    ------
    ValueError
        If the ensemble is empty.
    """
    member_count = len(ensemble)
    if member_count < 1:
        raise ValueError('CRPS needs at least one ensemble member')
    skill = (ensemble - truth).abs().mean()
    if member_count == 1:
        return skill
    ordered = ensemble.flatten(1).sort(dim=0).values
    weights = 2 * torch.arange(member_count, device=ordered.device, dtype=ordered.dtype) - member_count + 1
    pair_sum = 2 * (weights[:, None] * ordered).sum(dim=0)
    return skill - pair_sum.mean() / (2 * member_count * (member_count - 1))


def ensemble_latent_diagnostics(ensemble, truth):
    """Calculate latent ensemble diagnostics for one frame.

    Parameters
    ----------
    ensemble : torch.Tensor
        Ensemble with members in the first dimension.
    truth : torch.Tensor
        Matching latent truth.

    Returns
    -------
    dict
        Latent CRPS, ensemble-mean RMSE and spread.
    """
    mean = ensemble.mean(dim=0)
    return {
        'latent_ensemble_mean_rmse': (mean - truth).square().mean().sqrt().item(),
        'latent_spread': (ensemble - mean).square().mean().sqrt().item(),
        'latent_crps': latent_crps(ensemble, truth).item(),
    }


# Runner --------------------------------------------------------------------


LIVE_METRICS = 'metrics.live.csv'


def write_metrics(output_dir, rows):
    """Write ``metrics.csv`` from committed per-frame rows, atomically.

    Rows come from checkpoints as well as the current run, so a resumed task
    never duplicates them; the live CSV logger only serves monitoring.

    Parameters
    ----------
    output_dir : str or path-like
        Destination directory.
    rows : sequence of mapping
        Committed per-frame metric rows.
    """
    path = Path(output_dir)/'metrics.csv'
    temporary_path = path.with_name(f'.{path.name}.tmp')
    try:
        polars.DataFrame(rows).write_csv(temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


MATMUL_PRECISIONS = ('highest', 'high', 'medium')


def configure_matmul_precision(parameters):
    """Set PyTorch's float32 matmul precision from the ``matmul_precision`` group.

    An experiment opts in by carrying the group: ``high`` lets float32 matrix
    multiplies use TF32 on GPUs that have it, ``medium`` bfloat16. Experiments
    without the group keep PyTorch's default, ``highest`` (full float32), so their
    results are unchanged. Returns the precision set.

    Parameters
    ----------
    parameters : mapping
        Experiment parameter groups.

    Returns
    -------
    str
        Float32 matmul precision setting.

    Raises
    ------
    ValueError
        If the precision is not one of ``MATMUL_PRECISIONS``.
    """
    if 'matmul_precision' not in parameters:
        precision = 'highest'
    else:
        precision = parameter(parameters, 'matmul_precision', 'float32_matmul_precision', str)
        if precision not in MATMUL_PRECISIONS:
            raise ValueError(
                f'matmul_precision->float32_matmul_precision must be one of {MATMUL_PRECISIONS}, got {precision!r}'
            )
    torch.set_float32_matmul_precision(precision)
    return precision


def run_validation(
    module, output_dir, parameters, accelerator, devices, num_nodes=1, callbacks=(), ckpt_path=None,
):
    """Run an assimilation module through Lightning's validation loop.

    With ``ckpt_path`` the module restores its state from that checkpoint first.
    The module stops itself before the deadline by raising ``TaskPreempted``.

    Parameters
    ----------
    module : lightning.pytorch.LightningModule
        Assimilation module.
    output_dir : str or path-like
        Output and logging directory.
    parameters : mapping
        Experiment parameter groups.
    accelerator : str
        Lightning accelerator.
    devices : int
        Devices per node.
    num_nodes : int, optional
        Number of nodes.
    callbacks : sequence, optional
        Additional Lightning callbacks.
    ckpt_path : str or path-like or None, optional
        Checkpoint to resume.

    Returns
    -------
    lightning.pytorch.Trainer
        Trainer after validation.
    """
    configure_matmul_precision(parameters)
    trainer = pl.Trainer(
        accelerator=accelerator,
        devices=devices,
        num_nodes=num_nodes,
        callbacks=[rolling_da.callbacks.LogValidationMetrics(), *callbacks],
        plugins=rolling_da.cluster.cluster_plugins(num_nodes),
        precision=parameter(parameters, 'trainer', 'precision', str),
        log_every_n_steps=1,
        logger=rolling_da.loggers.CSVLogger(
            output_dir, name=None, flush_logs_every_n_steps=1, name_metrics_file=LIVE_METRICS,
        ),
        enable_checkpointing=False,
        inference_mode=False,
        use_distributed_sampler=False,
    )
    trainer.validate(module, ckpt_path=ckpt_path)
    return trainer


# Checkpointing ---------------------------------------------------------------


CHECKPOINT_FORMAT = 1


def checkpoint_path(output_dir):
    return Path(output_dir)/'checkpoint'/'last.ckpt'


def parameters_hash(parameters):
    """Hash experiment parameters for checkpoint compatibility.

    Parameters
    ----------
    parameters : mapping
        Experiment parameter groups.

    Returns
    -------
    str
        Parameter digest.
    """
    encoded = json.dumps(parameters, sort_keys=True, default=str)
    return hashlib.sha256(encoded.encode('utf-8')).hexdigest()


def resume_checkpoint(output_dir, parameters, *, scope=None):
    """Return the checkpoint a task resumes from, or ``None`` to start fresh.

    Reads only the checkpoint's ``assimilation`` metadata; tensors stay unread.
    Refuses to resume under a different seeding version or parameters, or for a
    different ``scope`` (the share of the work a task does, such as its chunks).

    Parameters
    ----------
    output_dir : str or path-like
        Task output directory.
    parameters : mapping
        Current experiment parameters.
    scope : object, optional
        Expected checkpoint scope.

    Returns
    -------
    pathlib.Path or None
        Compatible checkpoint path, or None when no checkpoint exists.

    Raises
    ------
    ValueError
        If checkpoint metadata is incompatible.
    """
    path = checkpoint_path(output_dir)
    if not path.is_file():
        return None
    checkpoint = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
    metadata = checkpoint.get('assimilation')
    if metadata is None or metadata.get('format') != CHECKPOINT_FORMAT:
        raise ValueError(f'{path} is not an assimilation checkpoint; delete {path.parent} to start fresh')
    if metadata['seeding_version'] != SEEDING_VERSION:
        raise ValueError(
            f'{path} was saved under seeding version {metadata["seeding_version"]}, not '
            f'{SEEDING_VERSION}; delete {path.parent} to start fresh'
        )
    if metadata['parameters_hash'] != parameters_hash(parameters):
        raise ValueError(
            f'{path} was saved with different experiment parameters; delete '
            f'{path.parent} to start fresh'
        )
    if metadata.get('scope') != scope:
        raise ValueError(
            f'{path} was saved for {metadata.get("scope")}, not {scope}; delete '
            f'{path.parent} to start fresh'
        )
    return path


def _minutes_from_environment(name, default):
    value = os.environ.get(name)
    return default if value in (None, '') else float(value)


@dataclass(frozen=True)
class CheckpointPolicy:
    """When a task saves checkpoints and when it stops before its deadline.

    ``seconds_until_stop`` returns the seconds until the task must have exited (the
    job's deadline minus ``--stop-before``), or ``None`` without a deadline.
    ``checkpoint_every`` is the backstop interval in seconds, ``None`` for none.
    ``interrupt(boundary)`` can force a stop, as a deadline would.

    Parameters
    ----------
    checkpoint_every : float or None, optional
        Backstop save interval in seconds; None disables it.
    window : int, optional
        Number of recent boundary durations to retain.
    safety : float, optional
        Multiplier applied to the longest recent boundary duration.
    seconds_until_stop : callable, optional
        Deadline source returning seconds remaining or None.
    interrupt : callable or None, optional
        Predicate accepting a boundary index and requesting a stop.
    clock : callable, optional
        Monotonic clock returning seconds.
    """
    checkpoint_every: float | None = 3600.0
    window: int = 5
    safety: float = 1.25
    seconds_until_stop: Callable[[], float | None] = cobalt_seconds_until_stop
    interrupt: Callable[[int], bool] | None = None
    clock: Callable[[], float] = time.monotonic

    @classmethod
    def from_environment(cls, default_minutes=60.0):
        """Read ``ROLLING_DA_CHECKPOINT_EVERY`` minutes (0 turns it off).

        ``workflow submit`` exports it only when ``--checkpoint-every`` is given;
        otherwise the caller's ``default_minutes`` applies (60 for assimilation, 15
        for training).

        Parameters
        ----------
        default_minutes : float, optional
            Backstop interval when the environment variable is unset.

        Returns
        -------
        CheckpointPolicy
            Policy with the configured interval in seconds.
        """
        minutes = _minutes_from_environment('ROLLING_DA_CHECKPOINT_EVERY', default_minutes)
        return cls(checkpoint_every=minutes * 60 if minutes > 0 else None)


@dataclass
class SaveRule:
    """Decide whether one more boundary and a save still fit before the deadline.

    After boundary ``b`` the task saves and stops when the time left ``r`` satisfies
    ``r < safety * max(recent durations) + longest save``.

    Parameters
    ----------
    window : int, optional
        Number of boundary durations to retain.
    safety : float, optional
        Multiplier applied to the longest boundary duration.
    durations : list of float, optional
        Previously measured boundary durations in seconds.
    save_time : float, optional
        Longest measured save duration in seconds.
    """
    window: int = 5
    safety: float = 1.25
    durations: list = field(default_factory=list)
    save_time: float = 0.0

    def record_boundary(self, duration):
        self.durations = [*self.durations, float(duration)][-self.window:]

    def record_save(self, duration):
        self.save_time = max(self.save_time, float(duration))

    def must_stop(self, remaining):
        if remaining is None:
            return False
        return remaining < self.safety * max(self.durations, default=0.0) + self.save_time

    def state_dict(self):
        return {'durations': list(self.durations), 'save_time': self.save_time}

    def load_state_dict(self, state):
        self.durations = list(state['durations'])[-self.window:]
        self.save_time = float(state['save_time'])


class Checkpointer:
    """Save checkpoints at boundaries by the save rule; stop before the deadline.

    A boundary is one unit of committed work: a filtering cycle or a reanalysis
    solver step. Every rank calls :meth:`boundary` at the same boundary; durations
    are max-reduced and rank 0's decision is broadcast.

    Parameters
    ----------
    path : str or path-like
        Checkpoint destination.
    policy : CheckpointPolicy
        Deadline and backstop policy.
    parameters_digest : str or None
        Parameter digest stored in checkpoint metadata.
    scope : object, optional
        Additional checkpoint scope stored in metadata.
    """

    def __init__(self, path, policy, parameters_digest, *, scope=None):
        self.path = Path(path)
        self.policy = policy
        self.parameters_digest = parameters_digest
        self.scope = scope
        self.rule = SaveRule(policy.window, policy.safety)
        self.state = 'running'
        self.trainer = None

    def start(self, trainer, timings=None):
        self.trainer = trainer
        self.rule = SaveRule(self.policy.window, self.policy.safety)
        if timings is not None:
            self.rule.load_state_dict(timings)
        seconds = self.policy.seconds_until_stop() if trainer.is_global_zero else None
        seconds = trainer.strategy.broadcast(seconds)
        now = self.policy.clock()
        self.deadline = None if seconds is None else now + seconds
        self.boundary_started = now
        self.last_save = now
        self.saves = 0
        self.state = 'running'

    def restart_clock(self):
        """Exclude setup work from the next boundary's duration."""
        self.boundary_started = self.policy.clock()

    def _max(self, value):
        tensor = torch.tensor(float(value), device=self.trainer.strategy.root_device)
        return self.trainer.strategy.reduce(tensor, reduce_op='max').item()

    def _remaining(self, now):
        return None if self.deadline is None else self.deadline - now

    def _save(self, state):
        self.state = state
        started = self.policy.clock()
        self.trainer.save_checkpoint(self.path)
        self.rule.record_save(self._max(self.policy.clock() - started))
        self.saves += 1
        self.last_save = self.policy.clock()

    def boundary(self, index, *, final=False):
        """Commit boundary ``index``; raise ``TaskPreempted`` after a final save.

        The last boundary of a task (``final``) saves nothing: outputs follow it.

        Parameters
        ----------
        index : int
            Index of the completed boundary.
        final : bool, optional
            Whether this is the final boundary.

        Raises
        ------
        TaskPreempted
            After saving when the policy requires the task to stop.
        """
        now = self.policy.clock()
        self.rule.record_boundary(self._max(now - self.boundary_started))
        if final:
            return
        decision = None
        if self.trainer.is_global_zero:
            stop = self.rule.must_stop(self._remaining(now)) or bool(
                self.policy.interrupt is not None and self.policy.interrupt(index)
            )
            backstop = (
                self.policy.checkpoint_every is not None
                and now - self.last_save >= self.policy.checkpoint_every
            )
            decision = (stop or backstop or self.saves == 0, stop)
        save, stop = self.trainer.strategy.broadcast(decision)
        if save:
            first = self.saves == 0
            self._save('preempted' if stop else 'running')
            if first and not stop:
                # The first save measured the save time; check the rule again with it.
                late = None
                if self.trainer.is_global_zero:
                    late = self.rule.must_stop(self._remaining(self.policy.clock()))
                if self.trainer.strategy.broadcast(late):
                    stop = True
                    self._save('preempted')
        if stop:
            raise TaskPreempted(f'Saved {self.path} after boundary {index} before the deadline')
        self.boundary_started = self.policy.clock()

    def metadata(self):
        return {
            'format': CHECKPOINT_FORMAT,
            'seeding_version': SEEDING_VERSION,
            'parameters_hash': self.parameters_digest,
            'scope': self.scope,
            'state': self.state,
            'timings': self.rule.state_dict(),
        }

    def finish(self):
        """Remove the checkpoint once outputs are written."""
        if self.trainer.is_global_zero:
            shutil.rmtree(self.path.parent, ignore_errors=True)
        self.trainer.strategy.barrier('assimilation-checkpoint-finish')


def gather_members(module, member_ids, states, member_count):
    """Gather per-member tensors from every rank, indexed by member ID.

    ``states`` maps names to tensors whose first dimension follows ``member_ids``.
    Ranks may hold different numbers of members, including none; every rank must
    call this. Returns, on every rank, a dict of CPU tensors of length
    ``member_count``.

    Parameters
    ----------
    module : lightning.pytorch.LightningModule
        Module providing the distributed gather operation.
    member_ids : sequence of int
        IDs of members held by this rank.
    states : mapping
        Per-member tensors keyed by state name.
    member_count : int
        Total number of ensemble members.

    Returns
    -------
    dict
        CPU tensors indexed by member ID on every rank.

    Raises
    ------
    RuntimeError
        If the gathered state does not hold every member exactly once.
    """
    world_size = module.trainer.world_size
    capacity = math.ceil(member_count / world_size)
    device = module.device
    padded = {'member_ids': torch.full((capacity,), -1, dtype=torch.int64, device=device)}
    padded['member_ids'][:len(member_ids)] = torch.as_tensor(member_ids, dtype=torch.int64)
    for name, tensor in states.items():
        buffer = torch.zeros((capacity, *tensor.shape[1:]), dtype=tensor.dtype, device=device)
        buffer[:len(tensor)] = tensor.to(device)
        padded[name] = buffer
    gathered = module.all_gather(padded)
    if world_size == 1:
        gathered = {name: tensor[None] for name, tensor in gathered.items()}
    ids = gathered.pop('member_ids').reshape(-1).cpu()
    valid = ids >= 0
    order = ids[valid].argsort()
    if not torch.equal(ids[valid][order], torch.arange(member_count)):
        raise RuntimeError('Gathered checkpoint state does not hold every member exactly once')
    return {
        name: tensor.reshape(-1, *tensor.shape[2:]).cpu()[valid][order]
        for name, tensor in gathered.items()
    }

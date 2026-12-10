"""Soft-mask tuning: choose the soft mask's kriging, then its width, on the validation split.

A ``soft_mask_tuning`` experiment carries a validation run's observation and data
groups, ``dataset_sources->forecast_experiment_alt_id`` naming the forecast whose
lead-1 frames stage 2 blends (such as the one a DiffDA model corrects), and the
``soft_mask_tuning`` group; no ``soft_mask`` (its values are what is searched) and no
model group (the forecast's model is the one its data are checked against).
For each start date in ``tuning_first_datetimes`` it scores every
``tuning_frame_stride``-th assimilation frame, with the stations, swaths and noise the
validation run for that date sees.

1. **Kriging.** For each (``kernel_size``, ``kriging_range``, ``kriging_drift``)
   candidate, the known field K of :func:`~rolling_da.conditioning.frame_field`
   against the truth: latitude-weighted squared error over every grid cell, per
   channel. A candidate's score averages each source's channels, then the sources.
2. **Width.** With the chosen kriging, one soft-mask blend of the decoded lead-1
   forecast per ``sigma``, re-encoded as ``correct_estimate`` does, against the true
   latent (every element weighing equally, as ``latent_crps`` does), with the
   no-blend and hard-mask baselines, the latitude-weighted physical error of the
   decoded blend, and the error-minimizing blend weight per distance bin.

Per-date passes run as Lightning validation loops on one device, a frame per
boundary, and resume exactly from their checkpoint. Sinks combine the dates and rank
candidates by their per-frame differences from the best.
"""
import copy
import dataclasses
import itertools
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import lightning.pytorch as pl
import numpy as np
import polars
import torch
from einops import rearrange

import rolling_da.conditioning
import rolling_da.ml_models
import rolling_da.utils
from rolling_da import diffda
from rolling_da.assimilation import (
    CheckpointPolicy,
    Checkpointer,
    build_observation_operator,
    checkpoint_path,
    configure_inference,
    configure_latent_data_module,
    configure_physical_data_module,
    config_from_parameters,
    datetime_tuple,
    derive_seeds,
    parameter,
    parameters_hash,
    prepare_data,
    resume_checkpoint,
    run_validation,
    SampledObservations,
    setup_data_modules,
    teardown_data_modules,
)
from rolling_da.conditioning import KRIGING_DRIFTS, SoftMaskSettings

METHOD_NAME = 'Soft-mask tuning'
GROUP = 'soft_mask_tuning'

KRIGING_SCORES = 'kriging_scores.csv'
KRIGING_RESULT = 'kriging.json'
KRIGING_SUMMARY = 'kriging_summary.csv'
SIGMA_SCORES = 'sigma_scores.csv'
SIGMA_PHYSICAL = 'sigma_physical.csv'
OPTIMAL_WEIGHTS = 'optimal_weights.csv'
CHANNEL_SOURCES = 'channel_sources.json'
RESULT = 'result.json'
SIGMA_SUMMARY = 'sigma_summary.csv'

CLIMATOLOGY = 'climatology'
NO_BLEND = 'none'
HARD_MASK = 'hard'
# Blends re-encoded at once in stage 2.
ENCODE_BATCH = 4


# Parameters ------------------------------------------------------------------------


@dataclass(frozen=True)
class KrigingCandidate:
    kernel_size: int
    kriging_range: float
    kriging_drift: str

    @property
    def label(self):
        return f'kernel_size={self.kernel_size},kriging_range={self.kriging_range:g},kriging_drift={self.kriging_drift}'

    def settings(self, sigma=0.0):
        """Construct soft-mask settings for this kriging candidate.

        The known field does not depend on ``sigma``.

        Parameters
        ----------
        sigma : float, optional
            Soft-mask width.

        Returns
        -------
        SoftMaskSettings
            Settings using this candidate and one resampling step.
        """
        return SoftMaskSettings(
            sigma=sigma, kernel_size=self.kernel_size, resample_count=1,
            kriging_range=self.kriging_range, kriging_drift=self.kriging_drift,
        )

    def as_dict(self):
        return dataclasses.asdict(self)


def sigma_label(sigma):
    return f'sigma={sigma:g}'


@dataclass(frozen=True)
class TuningConfig:
    """Parsed and checked ``soft_mask_tuning`` settings.

    Parameters
    ----------
    first_datetimes : tuple
        Validation start dates.
    frame_stride : int
        Stride between scored frames.
    kernel_sizes : tuple of int
        Candidate kriging kernel sizes.
    kriging_ranges : tuple of float
        Candidate kriging ranges.
    kriging_drifts : tuple of str
        Candidate kriging drift models.
    sigmas : tuple of float
        Candidate soft-mask widths.
    distance_bins : tuple
        Distance-bin edges for diagnostic scores.
    top_k : int
        Number of top sigma candidates to retain.
    """
    first_datetimes: tuple
    frame_stride: int
    kernel_sizes: tuple
    kriging_ranges: tuple
    kriging_drifts: tuple
    sigmas: tuple
    distance_bins: tuple
    top_k: int

    @property
    def candidates(self):
        return tuple(
            KrigingCandidate(kernel_size, kriging_range, drift)
            for kernel_size, kriging_range, drift in itertools.product(
                self.kernel_sizes, self.kriging_ranges, self.kriging_drifts,
            )
        )

    def scored_frames(self, frame_count):
        return tuple(range(0, frame_count, self.frame_stride))


def _list(parameters, name, kind):
    value = parameter(parameters, GROUP, name, str)
    if value.strip() == rolling_da.utils.PLACEHOLDER:
        raise ValueError(f'{GROUP}->{name} must be given')
    items = [item.strip() for item in value.split(',')]
    if not items or any(not item for item in items):
        raise ValueError(f'{GROUP}->{name} must list values separated by commas, got {value!r}')
    try:
        parsed = tuple(kind(item) for item in items)
    except ValueError:
        raise ValueError(f'{GROUP}->{name} must list {kind.__name__} values, got {value!r}') from None
    if len(set(parsed)) != len(parsed):
        raise ValueError(f'{GROUP}->{name} lists a value twice: {value!r}')
    return parsed


def tuning_config(parameters):
    """Read and validate the ``soft_mask_tuning`` parameter group.

    Parameters
    ----------
    parameters : mapping
        Experiment parameter groups.

    Returns
    -------
    TuningConfig
        Validated tuning settings.

    Raises
    ------
    ValueError
        If a tuning date cannot be parsed or a tuning parameter is out of range.
    """
    first_datetimes = _list(parameters, 'tuning_first_datetimes', str)
    for value in first_datetimes:
        try:
            datetime_tuple(value)
        except ValueError as exc:
            raise ValueError(f'{GROUP}->tuning_first_datetimes: {exc}') from None
    config = TuningConfig(
        first_datetimes=first_datetimes,
        frame_stride=parameter(parameters, GROUP, 'tuning_frame_stride', int),
        kernel_sizes=_list(parameters, 'tuning_kernel_sizes', int),
        kriging_ranges=_list(parameters, 'tuning_kriging_ranges', float),
        kriging_drifts=_list(parameters, 'tuning_kriging_drifts', str),
        sigmas=_list(parameters, 'tuning_sigmas', float),
        distance_bins=_list(parameters, 'tuning_distance_bins', float),
        top_k=parameter(parameters, GROUP, 'tuning_top_k', int),
    )
    if config.frame_stride < 1:
        raise ValueError(f'{GROUP}->tuning_frame_stride must be positive')
    if any(size < 1 or size % 2 == 0 for size in config.kernel_sizes):
        raise ValueError(f'{GROUP}->tuning_kernel_sizes must be positive odd cell counts')
    if any(not math.isfinite(value) or value <= 0 for value in config.kriging_ranges):
        raise ValueError(f'{GROUP}->tuning_kriging_ranges must be finite and positive')
    if any(drift not in KRIGING_DRIFTS for drift in config.kriging_drifts):
        raise ValueError(f'{GROUP}->tuning_kriging_drifts must be among {KRIGING_DRIFTS}')
    if any(not math.isfinite(value) or value < 0 for value in config.sigmas):
        raise ValueError(f'{GROUP}->tuning_sigmas must be finite and non-negative')
    bins = config.distance_bins
    if len(bins) < 2 or any(not math.isfinite(edge) or edge < 0 for edge in bins) or any(
        low >= high for low, high in zip(bins, bins[1:])
    ):
        raise ValueError(f'{GROUP}->tuning_distance_bins must be at least two increasing non-negative edges')
    if config.top_k < 1:
        raise ValueError(f'{GROUP}->tuning_top_k must be positive')
    return config


MODEL_GROUPS = ('denoiser_checkpoint', 'diffda_checkpoint')


def check_experiment(parameters):
    """Refuse an experiment that cannot be tuned.

    It needs the tuning group and ``dataset_sources->forecast_experiment_alt_id``,
    the forecast whose lead-1 frames stage 2 blends. It carries no ``soft_mask``
    group (its values are what is tuned) and no model group: the forecast's model is
    the one its data are checked against.

    Parameters
    ----------
    parameters : mapping
        Experiment parameter groups.

    Returns
    -------
    TuningConfig
        Validated tuning settings.

    Raises
    ------
    ValueError
        If required groups are missing or incompatible groups are present.
    """
    if 'soft_mask' in parameters:
        raise ValueError(
            f'A {GROUP} experiment must not carry a soft_mask group: its values are what is tuned'
        )
    if GROUP not in parameters:
        raise ValueError(f'A {GROUP} experiment needs a {GROUP} group')
    if rolling_da.utils.forecast_experiment_alt_id(parameters) is None:
        raise ValueError(f'A {GROUP} experiment needs dataset_sources->forecast_experiment_alt_id')
    carried = [group for group in MODEL_GROUPS if group in parameters]
    if carried:
        raise ValueError(
            f'A {GROUP} experiment must not carry {", ".join(carried)}: '
            'dataset_sources->forecast_experiment_alt_id decides the model'
        )
    return tuning_config(parameters)


# Per-date setup --------------------------------------------------------------------


@dataclass(frozen=True)
class DateSetup:
    config: object
    tuning: TuningConfig
    inference: object
    seeds: object
    data: object
    operator: object
    frames: tuple
    # The experiment's parameters as stored: checkpoints are saved and resumed under them.
    experiment_parameters: dict
    forecast: object  # diffda.ForecastSource, without residual statistics


def date_setup(alt_id, first_datetime):
    """Load an experiment's configuration with its start date replaced by ``first_datetime``.

    Observations are then exactly those of a validation run starting at that date.
    The configuration takes the forecast model's ``denoiser_checkpoint``, so the
    autoencoder and latent statistics are checked against the model whose forecasts
    stage 2 blends, and the forecast store against the experiment's latent statistics.

    Parameters
    ----------
    alt_id : str
        Tuning experiment identifier.
    first_datetime : str
        Start date to substitute.

    Returns
    -------
    DateSetup
        Prepared tuning setup for the requested date.

    Raises
    ------
    ValueError
        If ``first_datetime`` is not a tuning date.
    """
    parameters = copy.deepcopy(rolling_da.utils.experiment_alt_id_to_dict(alt_id))
    tuning = check_experiment(parameters)
    if first_datetime not in tuning.first_datetimes:
        raise ValueError(f'{first_datetime} is not one of {GROUP}->tuning_first_datetimes')
    experiment_parameters = copy.deepcopy(parameters)
    forecast = diffda.forecast_store(parameters)
    parameters['denoiser_checkpoint'] = copy.deepcopy(forecast.setup.config.parameters['denoiser_checkpoint'])
    parameters['denoiser_inference']['first_datetime'] = first_datetime
    config = config_from_parameters(alt_id, parameters, METHOD_NAME)
    diffda.check_latent_statistics(
        forecast, config.source_paths['latent_statistics'],
        parameter(config.autoencoder_parameters, 'autoencoder', 'autoencoder_latent_noise_level', float),
    )
    climatology_path = rolling_da.utils.saved_dataset_file_path(
        parameter(parameters, 'dataset_sources', 'physical_climatology_dataset_alt_id', str),
    )
    config = dataclasses.replace(
        config,
        parameters=parameters,
        source_paths={**config.source_paths, 'physical_climatology': climatology_path},
    )
    inference = configure_inference(parameters, diffusion_frames=None)
    seeds = derive_seeds(inference.rng_seed, inference.first_datetime)
    data = prepare_data(config, inference, inference.frame_count)
    operator = build_observation_operator(config, data, inference, seeds)
    return DateSetup(
        config=config, tuning=tuning, inference=inference, seeds=seeds, data=data,
        operator=operator, frames=tuning.scored_frames(inference.frame_count),
        experiment_parameters=experiment_parameters, forecast=forecast,
    )


def scored_data_modules(setup, *, latent):
    """Build data modules containing only scored frames.

    Parameters
    ----------
    setup : object
        Prepared tuning setup.
    latent : bool
        Whether to include latent truth.

    Returns
    -------
    dict
        Data modules keyed by data type.

    Raises
    ------
    ValueError
        If the latent dates do not match the scored frames.
    """
    config, data = setup.config, setup.data
    stride = parameter(config.denoiser_parameters, 'dataset_window', 'window_stride', int)
    step = stride * setup.tuning.frame_stride
    dates = data.dates[list(setup.frames)]
    modules = {'physical': configure_physical_data_module(
        config.source_paths['physical_era5'], config.source_paths['physical_statistics'],
        dates, sample_stride=step,
    )}
    if latent:
        latent_dates, *_, module, _ = configure_latent_data_module(
            config.source_paths['latent_era5'],
            config.source_paths['latent_statistics'],
            setup.inference.first_date,
            len(setup.frames),
            0,
            step,
            parameter(config.autoencoder_parameters, 'autoencoder', 'autoencoder_latent_noise_level', float),
        )
        if not torch.equal(latent_dates, dates):
            raise ValueError('Latent ERA5 dates do not match the scored frames')
        modules['latent'] = module
    return modules


def latitude_weights(latitudes, longitude_count):
    """Calculate latitude-major cosine-of-latitude cell weights.

    Parameters
    ----------
    latitudes : array-like
        Latitudes in degrees.
    longitude_count : int
        Number of longitude cells per latitude.

    Returns
    -------
    torch.Tensor
        Cell weights of shape ``(positions,)``.
    """
    weights = torch.cos(torch.deg2rad(torch.as_tensor(latitudes, dtype=torch.float64))).clamp(min=0)
    return weights.repeat_interleave(longitude_count)


def channel_sources(operator, frame_index=0):
    """Find the channels observed by each source.

    Parameters
    ----------
    operator : ObservationOperator
        Observation sources.
    frame_index : int, optional
        Frame index for source selections.

    Returns
    -------
    dict
        Channel indices keyed by observation source.
    """
    return {
        source.name: sorted(source.selection(frame_index)[1].tolist()) for source in operator.sources
    }


def _physical_frame(batch, expected_date, data):
    physical = batch['physical']
    date = physical['time'][0, 0].to(expected_date)
    if not torch.equal(date, expected_date):
        raise ValueError(f'Physical ERA5 datetime {date.tolist()} does not match {expected_date.tolist()}')
    state = rearrange(physical['state'][0, 0], 'C H W -> (H W) C').contiguous()
    context = rearrange(physical['context'][0, 0], 'C H W -> (H W) C').contiguous()
    if state.shape != (math.prod(data.physical_grid_shape), data.physical_channel_count):
        raise ValueError('Physical ERA5 frame has an unexpected shape')
    return state, context


# Per-frame scores (pure) -----------------------------------------------------------


def kriging_frame_errors(candidates, operator, grid, frame_index, observation, climatology, truth, weights):
    """Latitude-weighted squared error of each known field, per channel.

    Returns ``(len(candidates) + 1, channels)``: the climatology first, then each
    candidate's known field, each summed over every grid cell with ``weights``.

    Parameters
    ----------
    candidates : sequence of KrigingCandidate
        Candidate kriging settings.
    operator : ObservationOperator
        Observation sources.
    grid : Grid
        Physical grid.
    frame_index : int
        Frame index.
    observation : torch.Tensor
        Observation vector.
    climatology, truth : torch.Tensor
        Physical climatology and truth, shape ``(positions, channels)``.
    weights : torch.Tensor
        Latitude weights per position.

    Returns
    -------
    torch.Tensor
        Weighted squared errors by candidate and channel.
    """
    climatology = torch.as_tensor(climatology, dtype=torch.float64).cpu()
    truth = torch.as_tensor(truth, dtype=torch.float64).cpu()
    weights = torch.as_tensor(weights, dtype=torch.float64).cpu()
    observation = torch.as_tensor(observation, dtype=torch.float64).cpu()
    fields = [climatology]
    for candidate in candidates:
        built = rolling_da.conditioning.frame_field(
            candidate.settings(), operator, grid, frame_index, observation, climatology,
        )
        fields.append(built.known.double())
    return torch.stack([
        (weights[:, None] * (field - truth).square()).sum(dim=0) for field in fields
    ])


def blend(mask, known, prior):
    """Blend a known field with a prior using a soft mask.

    Parameters
    ----------
    mask : torch.Tensor
        Blend weights.
    known, prior : torch.Tensor
        Known and prior fields.

    Returns
    -------
    torch.Tensor
        ``mask * known + (1 - mask) * prior``.
    """
    return mask * known + (1 - mask) * prior


def optimal_weight_sums(prior, known, truth, distance, weights, edges):
    """Sums giving the error-minimizing blend weight in each distance bin.

    ``prior``, ``known`` and ``truth`` are ``(positions, channels)`` and ``distance``
    ``(positions,)``. Bin 0 holds the observed cells (distance 0); bin ``b`` > 0 the
    cells with ``edges[b - 1] <= d < edges[b]`` and ``d > 0``. Returns
    ``(bins, 3)``: the weighted sums of ``(P - T)(P - K)`` and ``(P - K)^2``, and the
    weight. Their ratio ``w*`` minimizes ``sum (w K + (1 - w) P - T)^2`` in a bin.

    Parameters
    ----------
    prior, known, truth : torch.Tensor
        Physical fields, shape ``(positions, channels)``.
    distance : torch.Tensor
        Observation distance by position.
    weights : torch.Tensor
        Latitude weights by position.
    edges : sequence
        Distance-bin edges.

    Returns
    -------
    torch.Tensor
        Weighted numerator, denominator and weight per bin, shape ``(bins, 3)``.
    """
    prior, known, truth = (torch.as_tensor(value, dtype=torch.float64).cpu() for value in (prior, known, truth))
    distance = torch.as_tensor(distance, dtype=torch.float64).cpu()
    weights = torch.as_tensor(weights, dtype=torch.float64).cpu()
    gap = prior - known
    numerator = (weights[:, None] * (prior - truth) * gap).sum(dim=1)
    denominator = (weights[:, None] * gap.square()).sum(dim=1)
    cell_weight = weights * prior.shape[1]
    bins = [distance == 0]
    for low, high in zip(edges, edges[1:]):
        bins.append((distance > 0) & (distance >= low) & (distance < high))
    return torch.stack([
        torch.stack((numerator[selected].sum(), denominator[selected].sum(), cell_weight[selected].sum()))
        for selected in bins
    ])


def sigma_frame_errors(
    sigmas, autoencoder, forecast, truth_latent, latent_mean, latent_std, date, context,
    known, distances, kernel_size, truth, weights, encode_batch=ENCODE_BATCH,
):
    """Score one soft-mask blend of the decoded forecast per sigma, and the baselines.

    ``forecast`` and ``truth_latent`` are normalized latents ``(H, W, C)``; ``known``,
    ``distances`` and ``truth`` are ``(positions, channels)`` in physical space.
    Candidates are, in order, no blend, the hard mask (sigma 0) and each of
    ``sigmas``. Returns the decoded forecast ``(positions, channels)``, the latent
    squared error ``(candidates,)`` with its element count, and the latitude-weighted
    physical squared error of each decoded blend ``(candidates, channels)``.

    Parameters
    ----------
    sigmas : sequence of float
        Candidate mask widths.
    autoencoder : torch.nn.Module
        Autoencoder used to decode and encode.
    forecast, truth_latent : torch.Tensor
        Normalized latent forecast and truth.
    latent_mean, latent_std : torch.Tensor
        Latent normalization statistics.
    date, context : torch.Tensor
        Frame date features and physical context.
    known, distances : torch.Tensor
        Known physical field and observation distances.
    kernel_size : int
        Soft-mask kernel size.
    truth : torch.Tensor
        Physical truth.
    weights : torch.Tensor
        Latitude weights per position.
    encode_batch : int, optional
        Number of blends encoded at once.

    Returns
    -------
    tuple
        Decoded forecast, latent squared errors and element count, and weighted
        physical squared errors.
    """
    device = forecast.device
    height, width = forecast.shape[:2]

    def encode(physical):
        latent = autoencoder.encode(
            physical, date[None].expand(len(physical), -1), context[None].expand(len(physical), -1, -1),
        )
        return (latent - latent_mean) / latent_std

    def decode(normalized):
        return autoencoder.decode(
            normalized * latent_std + latent_mean,
            date[None].expand(len(normalized), -1),
            context[None].expand(len(normalized), -1, -1),
        )

    prior = decode(rearrange(forecast, 'H W C -> 1 (H W) C'))[0]
    known = known.to(prior)
    distances = distances.to(device)
    masks = [torch.zeros_like(prior), rolling_da.conditioning.mask_from_distance(distances, 0, kernel_size).to(prior)]
    masks.extend(
        rolling_da.conditioning.mask_from_distance(distances, sigma, kernel_size).to(prior) for sigma in sigmas
    )
    target = rearrange(truth_latent, 'H W C -> (H W) C').to(prior)
    truth = truth.to(prior)
    weights = weights.to(prior)
    latent_errors, physical_errors = [], []
    for start in range(0, len(masks), encode_batch):
        batch = torch.stack([blend(mask, known, prior) for mask in masks[start:start + encode_batch]])
        latent = encode(batch)
        latent_errors.append((latent - target).double().square().sum(dim=(1, 2)))
        physical_errors.append((weights[:, None] * (decode(latent) - truth).square()).double().sum(dim=1))
    return prior, torch.cat(latent_errors), target.numel(), torch.cat(physical_errors)


# Per-date passes -------------------------------------------------------------------


class TuningPass(pl.LightningModule):
    """One stage's pass over the scored frames of one start date, a frame per boundary.

    Subclasses score a frame (:meth:`score`), returning a dict of tensors appended per
    frame, and write the outputs (:meth:`write`). The pass runs on one device.

    Parameters
    ----------
    setup : object
        Prepared tuning configuration, data and observations.
    output_dir : str or path-like
        Output and checkpoint directory.
    scope : mapping
        Checkpoint scope identifying the stage and start date.
    latent : bool
        Whether the stage needs latent truth.
    checkpoint_policy : CheckpointPolicy or None, optional
        Checkpoint and deadline policy.
    data_modules : mapping or None, optional
        Override for the scored data modules.
    """

    def __init__(self, setup, output_dir, *, scope, latent, checkpoint_policy=None, data_modules=None):
        super().__init__()
        self.setup_ = setup
        self.output_dir = Path(output_dir)
        self.data_modules = data_modules if data_modules is not None else scored_data_modules(setup, latent=latent)
        self.observations = SampledObservations(setup.operator, setup.seeds.rng_seed, setup.seeds.start)
        self.grid = rolling_da.conditioning.Grid(setup.data.latitudes, setup.data.longitudes)
        self.weights = latitude_weights(setup.data.latitudes, len(setup.data.longitudes))
        self.checkpointer = Checkpointer(
            checkpoint_path(output_dir), checkpoint_policy or CheckpointPolicy(),
            parameters_hash(setup.experiment_parameters), scope=scope,
        )
        self.strict_loading = False
        self._resume = None
        self._start = 0
        self._committed = -1
        self._results = {}
        self._set_up = []

    def on_load_checkpoint(self, checkpoint):
        self._resume = checkpoint['assimilation']
        self._start = self._resume['committed'] + 1

    def on_save_checkpoint(self, checkpoint):
        checkpoint['state_dict'] = {}
        checkpoint['assimilation'] = {
            **self.checkpointer.metadata(),
            'committed': self._committed,
            'results': {name: torch.stack(values) for name, values in self._results.items()},
        }

    def on_validation_start(self):
        if self.trainer.world_size != 1:
            raise ValueError(f'{METHOD_NAME} runs each start date on one device')
        resume, self._resume = self._resume, None
        self._results = {}
        if resume is not None:
            self._committed = resume['committed']
            self._results = {name: list(values.unbind(0)) for name, values in resume['results'].items()}
        self.checkpointer.start(self.trainer, None if resume is None else resume['timings'])

    def val_dataloader(self):
        loader, self._set_up = setup_data_modules(
            self.data_modules, len(self.setup_.frames), load=True, method_name=METHOD_NAME, start=self._start,
        )
        return loader

    def validation_step(self, batch, batch_idx):
        position = self._start + batch_idx
        frame = self.setup_.frames[position]
        for name, value in self.score(frame, batch).items():
            self._results.setdefault(name, []).append(value.detach().double().cpu())
        self._committed = position
        self.checkpointer.boundary(position, final=position + 1 == len(self.setup_.frames))

    def observe(self, frame, batch):
        date = self.setup_.data.dates[frame]
        state, context = _physical_frame(batch, date.to(self.device), self.setup_.data)
        observation, _ = self.observations(frame, state)
        climatology = self.setup_.data.climatology.frame(date.tolist())
        return date, state, context, observation, climatology

    def on_validation_epoch_end(self):
        if self._committed != len(self.setup_.frames) - 1:
            raise RuntimeError(f'{METHOD_NAME} ended before scoring every frame')
        results = {name: torch.stack(values) for name, values in self._results.items()}
        self.output_dir.mkdir(parents=True, exist_ok=True)
        _write_json(self.output_dir/CHANNEL_SOURCES, channel_sources(self.setup_.operator))
        self.write(results)
        self.checkpointer.finish()

    def on_validation_end(self):
        teardown_data_modules(self._set_up)

    def frame_keys(self):
        date = self.setup_.inference.first_datetime
        return [(date, frame) for frame in self.setup_.frames]


class KrigingPass(TuningPass):
    """Score each kriging candidate's known field against truth.

    Parameters
    ----------
    setup : object
        Prepared tuning configuration, data and observations.
    output_dir : str or path-like
        Output and checkpoint directory.
    checkpoint_policy : CheckpointPolicy or None, optional
        Checkpoint and deadline policy.
    data_modules : mapping or None, optional
        Override for the scored data modules.
    """

    def __init__(self, setup, output_dir, checkpoint_policy=None, *, data_modules=None):
        self.candidates = setup.tuning.candidates
        super().__init__(
            setup, output_dir, latent=False, checkpoint_policy=checkpoint_policy, data_modules=data_modules,
            scope={'stage': 'kriging', 'first_datetime': setup.inference.first_datetime},
        )

    def score(self, frame, batch):
        _, state, _, observation, climatology = self.observe(frame, batch)
        errors = kriging_frame_errors(
            self.candidates, self.setup_.operator, self.grid, frame, observation, climatology,
            state, self.weights,
        )
        return {'errors': errors, 'weight': self.weights.sum()[None]}

    def write(self, results):
        labels = [(CLIMATOLOGY, None)] + [(candidate.label, candidate) for candidate in self.candidates]
        rows = []
        for (date, frame), errors, weight in zip(self.frame_keys(), results['errors'], results['weight']):
            for (label, candidate), channel_errors in zip(labels, errors):
                for channel, error in enumerate(channel_errors.tolist()):
                    rows.append({
                        'first_datetime': date, 'frame': frame, 'candidate': label,
                        'kernel_size': None if candidate is None else candidate.kernel_size,
                        'kriging_range': None if candidate is None else candidate.kriging_range,
                        'kriging_drift': None if candidate is None else candidate.kriging_drift,
                        'channel': channel, 'squared_error': error, 'weight': weight.item(),
                    })
        _write_csv(self.output_dir/KRIGING_SCORES, polars.DataFrame(rows, schema=KRIGING_SCHEMA))


KRIGING_SCHEMA = {
    'first_datetime': polars.String, 'frame': polars.Int64, 'candidate': polars.String,
    'kernel_size': polars.Int64, 'kriging_range': polars.Float64, 'kriging_drift': polars.String,
    'channel': polars.Int64, 'squared_error': polars.Float64, 'weight': polars.Float64,
}


class SigmaPass(TuningPass):
    """Score re-encoded blends of the decoded lead-1 forecast for each sigma.

    Parameters
    ----------
    setup : object
        Prepared tuning configuration, data and observations.
    output_dir : str or path-like
        Output and checkpoint directory.
    kriging : KrigingCandidate
        Selected first-stage kriging settings.
    checkpoint_policy : CheckpointPolicy or None, optional
        Checkpoint and deadline policy.
    autoencoder : torch.nn.Module or None, optional
        Override for the loaded autoencoder.
    forecasts : torch.Tensor or None, optional
        Override for the loaded lead-1 forecasts.
    data_modules : mapping or None, optional
        Override for the scored data modules.
    """

    def __init__(
        self, setup, output_dir, kriging, checkpoint_policy=None, *,
        autoencoder=None, forecasts=None, data_modules=None,
    ):
        self.kriging = kriging
        super().__init__(
            setup, output_dir, latent=True, checkpoint_policy=checkpoint_policy, data_modules=data_modules,
            scope={'stage': 'sigma', 'first_datetime': setup.inference.first_datetime, 'kriging': kriging.as_dict()},
        )
        self.autoencoder = autoencoder if autoencoder is not None else load_autoencoder(setup.config)
        self.register_buffer('forecasts', forecasts if forecasts is not None else load_lead_one(setup), persistent=False)
        self.register_buffer('latent_mean', setup.data.latent_mean.float(), persistent=False)
        self.register_buffer('latent_std', setup.data.latent_effective_std.float(), persistent=False)
        self.sources = channel_sources(setup.operator)
        self.labels = [NO_BLEND, HARD_MASK] + [sigma_label(sigma) for sigma in setup.tuning.sigmas]

    def score(self, frame, batch):
        date, state, context, observation, climatology = self.observe(frame, batch)
        latent = batch['latent']
        if not torch.equal(latent['datetime'][0, 0].to(date), date):
            raise ValueError(f'Latent ERA5 frame is not dated {date.tolist()}')
        truth_latent = latent['x'][0, 0].float()
        built = rolling_da.conditioning.frame_field(
            self.kriging.settings(), self.setup_.operator, self.grid, frame, observation, climatology,
        )
        distances = rolling_da.conditioning.channel_distances(
            self.setup_.operator, self.grid, frame, state.shape[1],
        )
        position = self.setup_.frames.index(frame)
        prior, latent_errors, count, physical_errors = sigma_frame_errors(
            self.setup_.tuning.sigmas, self.autoencoder, self.forecasts[position], truth_latent,
            self.latent_mean, self.latent_std, date.to(self.device), context.float(), built.known,
            distances, self.kriging.kernel_size, state.float(), self.weights,
        )
        optimal = []
        for name, source in zip(self.sources, self.setup_.operator.sources):
            spatial, channels = source.selection(frame)
            channels = channels.cpu()
            optimal.append(optimal_weight_sums(
                prior[:, channels], built.known[:, channels], state[:, channels],
                rolling_da.conditioning.observation_distance(spatial.cpu(), self.grid), self.weights,
                self.setup_.tuning.distance_bins,
            ))
        return {
            'latent_errors': latent_errors,
            'count': latent_errors.new_tensor([count]),
            'physical_errors': physical_errors,
            'weight': self.weights.sum()[None],
            'optimal': torch.stack(optimal),
        }

    def write(self, results):
        sigmas = [None, 0.0, *self.setup_.tuning.sigmas]
        latent_rows, physical_rows, optimal_rows = [], [], []
        bins = self.setup_.tuning.distance_bins
        bounds = [(0.0, 0.0)] + list(zip(bins, bins[1:]))
        for index, (date, frame) in enumerate(self.frame_keys()):
            for label, sigma, latent_error, channel_errors in zip(
                self.labels, sigmas, results['latent_errors'][index], results['physical_errors'][index],
            ):
                latent_rows.append({
                    'first_datetime': date, 'frame': frame, 'candidate': label, 'sigma': sigma,
                    'squared_error': latent_error.item(), 'count': results['count'][index].item(),
                })
                for channel, error in enumerate(channel_errors.tolist()):
                    physical_rows.append({
                        'first_datetime': date, 'frame': frame, 'candidate': label, 'sigma': sigma,
                        'channel': channel, 'squared_error': error, 'weight': results['weight'][index].item(),
                    })
            for name, sums in zip(self.sources, results['optimal'][index]):
                for (low, high), (numerator, denominator, weight) in zip(bounds, sums.tolist()):
                    optimal_rows.append({
                        'first_datetime': date, 'frame': frame, 'source': name, 'bin_low': low, 'bin_high': high,
                        'numerator': numerator, 'denominator': denominator, 'weight': weight,
                    })
        _write_csv(self.output_dir/SIGMA_PHYSICAL, polars.DataFrame(physical_rows, schema=SIGMA_PHYSICAL_SCHEMA))
        _write_csv(self.output_dir/OPTIMAL_WEIGHTS, polars.DataFrame(optimal_rows, schema=OPTIMAL_SCHEMA))
        # Written last: its presence marks the pass finished.
        _write_csv(self.output_dir/SIGMA_SCORES, polars.DataFrame(latent_rows, schema=SIGMA_SCHEMA))


SIGMA_SCHEMA = {
    'first_datetime': polars.String, 'frame': polars.Int64, 'candidate': polars.String,
    'sigma': polars.Float64, 'squared_error': polars.Float64, 'count': polars.Float64,
}
SIGMA_PHYSICAL_SCHEMA = {
    'first_datetime': polars.String, 'frame': polars.Int64, 'candidate': polars.String,
    'sigma': polars.Float64, 'channel': polars.Int64, 'squared_error': polars.Float64, 'weight': polars.Float64,
}
OPTIMAL_SCHEMA = {
    'first_datetime': polars.String, 'frame': polars.Int64, 'source': polars.String,
    'bin_low': polars.Float64, 'bin_high': polars.Float64, 'numerator': polars.Float64,
    'denominator': polars.Float64, 'weight': polars.Float64,
}


def load_autoencoder(config):
    return rolling_da.ml_models.load_autoencoder(
        config.autoencoder_parameters,
        config.autoencoder_alt_id,
        parameter(config.parameters, 'autoencoder_checkpoint', 'training_checkpoint', str),
    )


def load_lead_one(setup):
    """The lead-1, member-0 forecasts whose targets are the scored frames, ``(frames, H, W, C)``.

    They come from ``dataset_sources->forecast_experiment_alt_id``, normalized as the
    experiment's latent data are (checked in :func:`date_setup`).

    Parameters
    ----------
    setup : object
        Prepared tuning setup and forecast source.

    Returns
    -------
    torch.Tensor
        Forecast frames of shape ``(frames, H, W, C)``.

    Raises
    ------
    ValueError
        If a date has no lead-1 forecast.
    """
    source = setup.forecast
    positions = {tuple(int(value) for value in date): position for position, date in enumerate(diffda.target_dates(source))}
    wanted = []
    for frame in setup.frames:
        date = tuple(setup.data.dates[frame].tolist())
        if date not in positions:
            raise ValueError(f'Forecast experiment {source.alt_id} has no lead-1 forecast of {date}')
        wanted.append(positions[date])
    return diffda.load_forecasts(source, wanted)


# Task entrypoints ------------------------------------------------------------------


def _devices(context):
    return ('gpu', 1) if context.devices else ('cpu', 1)


def kriging_task(context, first_datetime, checkpoint_policy=None):
    setup = date_setup(context.experiment.alt_id, first_datetime)
    module = KrigingPass(setup, context.output_dir, checkpoint_policy or CheckpointPolicy.from_environment())
    _run(module, setup, context)


def sigma_task(context, first_datetime, checkpoint_policy=None):
    setup = date_setup(context.experiment.alt_id, first_datetime)
    chosen = json.loads((Path(context.dependency_dirs['kriging'])/KRIGING_RESULT).read_text())['chosen']
    kriging = KrigingCandidate(int(chosen['kernel_size']), float(chosen['kriging_range']), str(chosen['kriging_drift']))
    module = SigmaPass(setup, context.output_dir, kriging, checkpoint_policy or CheckpointPolicy.from_environment())
    _run(module, setup, context)


def _run(module, setup, context):
    accelerator, devices = _devices(context)
    output_dir = Path(context.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_validation(
        module, output_dir, setup.config.parameters, accelerator, devices, 1,
        ckpt_path=resume_path(module),
    )


def resume_path(module):
    """Find a tuning pass's compatible checkpoint.

    Parameters
    ----------
    module : TuningPass
        Pass containing the checkpoint path, parameters and scope.

    Returns
    -------
    pathlib.Path or None
        Compatible checkpoint path, or None for a fresh run.
    """
    return resume_checkpoint(
        module.output_dir, module.setup_.experiment_parameters, scope=module.checkpointer.scope,
    )


# Ranking ---------------------------------------------------------------------------


def rank_candidates(scores, k, sigmas=None):
    """Rank candidates by their mean per-frame score, lower is better.

    ``scores`` maps each candidate to its per-frame scores, aligned across candidates.
    The reference is the candidate with the lowest mean (the smaller sigma on a tie
    when ``sigmas`` is given). Each candidate's standard error is that of its mean
    per-frame difference from the reference, treating frames as independent; it is
    tied when that mean difference is within one standard error. With ``sigmas``,
    tied candidates rank first by increasing sigma, and when ``k`` is at least 3 the
    list keeps a sigma below and one above the reference wherever the grid has them,
    replacing the lowest-ranked entries. Returns at most ``k`` dicts, best first.

    Parameters
    ----------
    scores : mapping
        Candidate scores aligned by frame.
    k : int
        Maximum number of candidates to retain.
    sigmas : mapping or None, optional
        Candidate sigma values for tie-breaking and coverage.

    Returns
    -------
    list of dict
        Ranked candidate summaries, best first.

    Raises
    ------
    ValueError
        If there are no candidates or their frame score counts differ or are zero.
    """
    labels = list(scores)
    if not labels:
        raise ValueError('No candidates to rank')
    values = {label: np.asarray(scores[label], dtype=np.float64) for label in labels}
    counts = {len(value) for value in values.values()}
    if len(counts) != 1 or counts == {0}:
        raise ValueError('Every candidate needs the same, non-zero number of frame scores')
    mean = {label: float(values[label].mean()) for label in labels}

    def sigma_of(label):
        return sigmas[label] if sigmas is not None else 0.0

    reference = min(labels, key=lambda label: (mean[label], sigma_of(label), labels.index(label)))
    entries = {}
    for label in labels:
        difference = values[label] - values[reference]
        frames = len(difference)
        error = float(difference.std(ddof=1) / math.sqrt(frames)) if frames > 1 else 0.0
        mean_difference = float(difference.mean())
        entries[label] = {
            'candidate': label, 'score': mean[label], 'difference': mean_difference,
            'standard_error': error, 'tied': mean_difference <= error,
        }
        if sigmas is not None:
            entries[label]['sigma'] = sigmas[label]
    if sigmas is None:
        order = sorted(labels, key=lambda label: (mean[label], labels.index(label)))
    else:
        tied = sorted((label for label in labels if entries[label]['tied']), key=lambda label: (sigma_of(label), mean[label]))
        rest = sorted((label for label in labels if not entries[label]['tied']), key=lambda label: (mean[label], sigma_of(label)))
        order = tied + rest
    top = order[:k]
    if sigmas is not None and k >= 3:
        below = lambda label: sigma_of(label) < sigma_of(reference)  # noqa: E731
        above = lambda label: sigma_of(label) > sigma_of(reference)  # noqa: E731
        for side, opposite in ((below, above), (above, below)):
            pool = [label for label in order if side(label)]
            if not pool or any(side(label) for label in top):
                continue
            # Replace the lowest-ranked entry that is neither the reference nor the
            # only one on the opposite side.
            for victim in reversed(top):
                if victim == reference or (opposite(victim) and sum(map(opposite, top)) == 1):
                    continue
                top[top.index(victim)] = pool[0]
                break
        top = [label for label in order if label in top]
    return [{**entries[label], 'rank': rank} for rank, label in enumerate(top, start=1)]


# Sinks -----------------------------------------------------------------------------


def _date_dirs(context, prefix):
    """Find per-date task output directories in name order.

    Parameters
    ----------
    context : TaskContext
        Sink task context containing dependency directories.
    prefix : str
        Prefix of per-date task names.

    Returns
    -------
    list
        Matching dependency directories.

    Raises
    ------
    ValueError
        If the task has no matching dependencies.
    """
    names = sorted(name for name in context.dependency_dirs if name.startswith(f'{prefix}_'))
    if not names:
        raise ValueError(f'{context.name} has no {prefix}_<k> dependencies')
    return [Path(context.dependency_dirs[name]) for name in names]


def _read_dates(context, prefix, filename):
    return polars.concat([polars.read_csv(directory/filename) for directory in _date_dirs(context, prefix)])


def _sources(context, prefix):
    tables = [json.loads((directory/CHANNEL_SOURCES).read_text()) for directory in _date_dirs(context, prefix)]
    if any(table != tables[0] for table in tables[1:]):
        raise ValueError('Start dates observe different channels')
    return tables[0]


def kriging_scores_per_frame(scores, sources):
    """Each candidate's score per frame: the mean over sources of their channels' mean error.

    A channel's error is its latitude-weighted mean squared error, ``squared_error /
    weight``. Returns columns ``first_datetime``, ``frame``, ``candidate``, ``score``.

    Parameters
    ----------
    scores : polars.DataFrame
        Per-channel kriging scores.
    sources : mapping
        Channels observed by each source.

    Returns
    -------
    polars.DataFrame
        Per-frame candidate scores.
    """
    membership = polars.DataFrame(
        [{'source': name, 'channel': channel} for name, channels in sources.items() for channel in channels],
        schema={'source': polars.String, 'channel': polars.Int64},
    )
    return (
        scores.join(membership, on='channel')
        .with_columns(error=polars.col('squared_error') / polars.col('weight'))
        .group_by('first_datetime', 'frame', 'candidate', 'source').agg(polars.col('error').mean())
        .group_by('first_datetime', 'frame', 'candidate').agg(score=polars.col('error').mean())
        .sort('first_datetime', 'frame', 'candidate')
    )


def _aligned(per_frame, value_column, candidates):
    pivot = per_frame.pivot(on='candidate', index=['first_datetime', 'frame'], values=value_column).sort('first_datetime', 'frame')
    missing = [label for label in candidates if label not in pivot.columns]
    if missing or pivot.select(candidates).null_count().sum_horizontal().item():
        raise ValueError(f'Candidates without a score for every frame: {missing}')
    return {label: pivot[label].to_numpy() for label in candidates}


def kriging_sink(context):
    """Combine date scores and write the chosen kriging settings.

    Parameters
    ----------
    context : TaskContext
        Sink task context and dependency directories.
    """
    output_dir = Path(context.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tuning = check_experiment(rolling_da.utils.experiment_alt_id_to_dict(context.experiment.alt_id))
    scores = _read_dates(context, 'kriging', KRIGING_SCORES)
    sources = _sources(context, 'kriging')
    per_frame = kriging_scores_per_frame(scores, sources)
    candidates = {candidate.label: candidate for candidate in tuning.candidates}
    aligned = _aligned(per_frame, 'score', [CLIMATOLOGY, *candidates])
    climatology = aligned.pop(CLIMATOLOGY)
    ranking = rank_candidates(aligned, tuning.top_k)
    for entry in ranking:
        entry.update(candidates[entry['candidate']].as_dict())
    summary = (
        scores.group_by('candidate', 'kernel_size', 'kriging_range', 'kriging_drift', 'channel')
        .agg(rmse=(polars.col('squared_error').sum() / polars.col('weight').sum()).sqrt())
        .sort('candidate', 'channel')
    )
    _write_csv(output_dir/KRIGING_SUMMARY, summary)
    _write_json(output_dir/KRIGING_RESULT, {
        'chosen': candidates[ranking[0]['candidate']].as_dict(),
        'top': ranking,
        'climatology_score': float(np.mean(climatology)),
        'frames': len(climatology),
        'standard_error_note': 'Frames are treated as independent; frames of one date are correlated, so standard errors understate the uncertainty.',
    })


def sigma_sink(context):
    """Combine date scores and write ranked sigma settings.

    Parameters
    ----------
    context : TaskContext
        Sink task context and dependency directories.
    """
    output_dir = Path(context.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tuning = check_experiment(rolling_da.utils.experiment_alt_id_to_dict(context.experiment.alt_id))
    scores = _read_dates(context, 'sigma', SIGMA_SCORES).with_columns(mse=polars.col('squared_error') / polars.col('count'))
    labels = {sigma_label(sigma): sigma for sigma in tuning.sigmas}
    aligned = _aligned(scores, 'mse', [NO_BLEND, HARD_MASK, *labels])
    baselines = {name: math.sqrt(float(np.mean(aligned.pop(name)))) for name in (NO_BLEND, HARD_MASK)}
    ranking = rank_candidates(aligned, tuning.top_k, sigmas=labels)
    for entry in ranking:
        entry['latent_rmse'] = math.sqrt(entry['score'])
        entry['gain_over_no_blend'] = baselines[NO_BLEND] - entry['latent_rmse']
        entry['gain_over_hard_mask'] = baselines[HARD_MASK] - entry['latent_rmse']
    physical = _read_dates(context, 'sigma', SIGMA_PHYSICAL)
    _write_csv(output_dir/SIGMA_PHYSICAL, (
        physical.group_by('candidate', 'sigma', 'channel')
        .agg(rmse=(polars.col('squared_error').sum() / polars.col('weight').sum()).sqrt())
        .sort('candidate', 'channel')
    ))
    _write_csv(output_dir/OPTIMAL_WEIGHTS, (
        _read_dates(context, 'sigma', OPTIMAL_WEIGHTS)
        .group_by('source', 'bin_low', 'bin_high')
        .agg(polars.col('numerator').sum(), polars.col('denominator').sum(), polars.col('weight').sum())
        .with_columns(optimal_weight=polars.when(polars.col('denominator') > 0).then(
            polars.col('numerator') / polars.col('denominator')))
        .sort('source', 'bin_low', 'bin_high')
    ))
    _write_csv(output_dir/SIGMA_SUMMARY, polars.DataFrame([
        {'candidate': label, 'sigma': labels[label], 'latent_rmse': math.sqrt(float(np.mean(values)))}
        for label, values in aligned.items()
    ]).sort('sigma'))
    kriging = json.loads((Path(context.dependency_dirs['kriging'])/KRIGING_RESULT).read_text())['chosen']
    _write_json(output_dir/RESULT, {
        'kriging': kriging,
        'sigmas': ranking,
        'baseline_latent_rmse': baselines,
        'frames': len(next(iter(aligned.values()))),
        'standard_error_note': 'Frames are treated as independent; frames of one date are correlated, so standard errors understate the uncertainty.',
    })


# Files -----------------------------------------------------------------------------


def _write_csv(path, frame):
    temporary = path.with_name(f'.{path.name}.tmp')
    frame.write_csv(temporary)
    os.replace(temporary, path)


def _write_json(path, value):
    temporary = path.with_name(f'.{path.name}.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True))
    os.replace(temporary, path)

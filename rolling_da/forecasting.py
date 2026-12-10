"""Forecast strategies as library functions.

Three strategies forecast ``lead_frames`` frames past an initial time from the
context frames up to it, all in the normalized latent space:

- ``rolling`` (RDA): a rolling window advances one frame at a time, its clean prefix
  starting as the given context, as filtering does but with no guidance.
- ``sliding_window`` (APPA): sample a full window whose first ``c`` frames are
  conditioned on the ``c`` most recent known frames, keep its ``frame_count - c`` new
  frames and slide forward by that many.
- ``full_trajectory`` (APPA): sample the context plus the lead, padded to the blanket
  geometry, jointly with overlapping blankets, conditioned on the context frames in
  the blankets that contain them.

Each strategy is resumable: it reports its state after every forecast step through
``on_step(step, state)``, and given that ``state`` back it continues exactly. The
``Forecast`` method (:mod:`rolling_da.forecast`) and DiffDA use these functions.
"""
import math
from dataclasses import dataclass
from functools import partial

import torch

import rolling_da.appa.diffusion
import rolling_da.conditioning
import rolling_da.prob_path
from rolling_da.utils import parameter

STRATEGIES = {
    'rolling': rolling_da.prob_path.RollingDiffusionFrames,
    'sliding_window': rolling_da.prob_path.UniformDiffusionFrames,
    'full_trajectory': rolling_da.prob_path.UniformDiffusionFrames,
}


@dataclass(frozen=True)
class ForecastModel:
    """Models and solver shared by forecast strategies.

    Parameters
    ----------
    denoiser : torch.nn.Module
        Latent denoiser.
    prob_path : torch.nn.Module
        Diffusion probability path.
    diffusion_frames : DiffusionFrames
        Temporal diffusion schedule.
    solver : callable
        Diffusion solver step.
    """
    denoiser: torch.nn.Module
    prob_path: torch.nn.Module
    diffusion_frames: rolling_da.prob_path.DiffusionFrames
    solver: object


def _model(denoiser, date):
    def model(noise_level, x):
        return denoiser(x, noise_level, date=date)
    return model


# Context conditioning ----------------------------------------------------------


@dataclass(frozen=True)
class ContextConditioning:
    """Condition a window's context frames on known latent values.

    With MMPS, the operator selects the context frames, the observation is the known
    frames and the variance is ``variance``. With the soft mask, the mask is 1 on the
    context frames: noised replacement, repeated ``resample_count`` times.

    Parameters
    ----------
    kind : str
        Conditioning kind, ``mmps`` or soft mask.
    mmps : MMPSSettings or None, optional
        Settings used for MMPS guidance.
    resample_count : int, optional
        Soft-mask solver-step repetitions.
    variance : float, optional
        MMPS observation variance for context frames.
    """
    kind: str
    mmps: object = None
    resample_count: int = 1
    variance: float = 1e-4

    def __call__(self, known, positions, frame_count):
        """Build conditioning for the known context frames of a window.

        Parameters
        ----------
        known : torch.Tensor
            Known values, with frame dimension second.
        positions : sequence of int
            Window positions corresponding to ``known``.
        frame_count : int
            Number of frames in the window.

        Returns
        -------
        Conditioning
            MMPS, latent soft-mask or no-op conditioning.

        Raises
        ------
        ValueError
            If the number of positions differs from the number of known frames.
        """
        positions = list(positions)
        if len(positions) != known.shape[1]:
            raise ValueError('Each known frame needs a window position')
        if not positions:
            return rolling_da.conditioning.NO_CONDITIONING
        if self.kind == 'mmps':
            observation = known.flatten(1)
            return rolling_da.conditioning.MMPSConditioning(self.mmps, (self.mmps.term(
                SelectFrames(tuple(positions)),
                observation,
                torch.full_like(observation, self.variance),
            ),))
        shape = (known.shape[0], frame_count, *known.shape[2:])
        values = known.new_zeros(shape)
        mask = known.new_zeros((1, frame_count) + (1,) * (known.ndim - 2))
        values[:, positions] = known
        mask[:, positions] = 1
        return rolling_da.conditioning.LatentSoftMask(values, mask, self.resample_count)


SelectFrames = rolling_da.conditioning.SelectFrames


# Strategies -------------------------------------------------------------------


def _generator_states(generators):
    return torch.stack([generator.get_state() for generator in generators])


def _restore_generators(generators, states):
    for generator, state in zip(generators, states):
        generator.set_state(state.clone())


def rolling_forecast(
    model, context, dates, lead_frames, generators, *, steps_per_frame, state=None, on_step=None,
):
    """RDA rolling forecast of ``lead_frames`` frames.

    ``context`` ``(B, clean_frame_count, H, W, C)`` holds the true frames up to the
    initial time. ``dates`` ``(B, D, 4)`` dates every frame from the first context
    frame on, with ``D >= lead_frames + frame_count - 1``. The frames not yet clean
    start as noised copies of the last true frame. A step generates one frame.

    Parameters
    ----------
    model : ForecastModel
        Forecast denoiser and sampling components.
    context : torch.Tensor
        Known context frames, shape ``(B, clean_frame_count, H, W, C)``.
    dates : torch.Tensor
        Per-frame date features, shape ``(B, D, 4)``.
    lead_frames : int
        Number of lead frames to produce.
    generators : sequence of torch.Generator
        Per-example sampling generators.
    steps_per_frame : int
        Rolling solver steps per frame.
    state : mapping or None, optional
        Saved sampling state for resumption.
    on_step : callable or None, optional
        Callback invoked after each sampling boundary.

    Returns
    -------
    torch.Tensor
        Forecast lead frames.

    Raises
    ------
    ValueError
        If the context frame count differs from the clean frame count or ``dates`` is
        too short.
    RuntimeError
        If a step does not generate exactly one frame.
    """
    frames = model.diffusion_frames
    frame_count, clean = frames.frame_count, frames.clean_frame_count
    if context.shape[1] != clean:
        raise ValueError(f'A rolling forecast needs {clean} context frames, got {context.shape[1]}')
    if dates.shape[1] < lead_frames + frame_count - 1:
        raise ValueError('A rolling forecast needs a date for every frame its window reaches')
    if state is None:
        window = torch.cat((context, context[:, -1:].expand(-1, frame_count - clean, *context.shape[2:])), dim=1)
        t_global = window.new_ones(len(window))
        noise_level = model.prob_path.noise_level(frames.batch_t(t_global))
        window = window + frames.sample_noise(
            noise_level, window.shape, generators=generators, dtype=window.dtype, device=window.device,
        )
        generated = window.new_zeros((len(window), 0, *window.shape[2:]))
    else:
        window = state['window'].to(context)
        t_global = state['t_global'].to(context)
        generated = state['generated'].to(context)
        _restore_generators(generators, state['generator'])
    for step in range(generated.shape[1], lead_frames):
        t_global, window, new = frames.sample(
            model.prob_path,
            _model(model.denoiser, dates[:, step:step + frame_count]),
            model.solver,
            steps_per_frame,
            t_global,
            window,
            generators=generators,
        )
        if new.shape[1] != 1:
            raise RuntimeError(f'A rolling forecast step generated {new.shape[1]} frames, not one')
        generated = torch.cat((generated, new.detach()), dim=1)
        window, t_global = window.detach(), t_global.detach()
        if on_step is not None:
            on_step(step + 1, {
                'window': window, 't_global': t_global, 'generated': generated,
                'generator': _generator_states(generators),
            })
    return generated


def sliding_window_forecast(
    model, context, dates, lead_frames, generators, *, sampling_steps, conditioning,
    state=None, on_step=None,
):
    """APPA sliding-window forecast of ``lead_frames`` frames.

    ``context`` ``(B, c, H, W, C)`` holds the known frames up to the initial time and
    ``dates`` ``(B, D, 4)`` dates frames from the first context frame on. Each window
    conditions its first ``c`` frames on the most recent known frames through
    ``conditioning`` (a :class:`ContextConditioning`), keeps its ``frame_count - c``
    new frames and slides by that many. A step is one window.

    Parameters
    ----------
    model : ForecastModel
        Forecast denoiser and sampling components.
    context : torch.Tensor
        Known context frames, shape ``(B, c, H, W, C)``.
    dates : torch.Tensor
        Per-frame date features, shape ``(B, D, 4)``.
    lead_frames : int
        Number of lead frames to produce.
    generators : sequence of torch.Generator
        Per-example sampling generators.
    sampling_steps : int
        Solver steps per window.
    conditioning : ContextConditioning
        Context conditioning factory.
    state : mapping or None, optional
        Saved sampling state for resumption.
    on_step : callable or None, optional
        Callback invoked after each sampling boundary.

    Returns
    -------
    torch.Tensor
        Forecast lead frames.

    Raises
    ------
    ValueError
        If the context frame count is out of range or ``dates`` is too short.
    """
    frames = model.diffusion_frames
    frame_count, context_count = frames.frame_count, context.shape[1]
    if not 1 <= context_count < frame_count:
        raise ValueError(f'forecast_context_frames must be between 1 and {frame_count - 1}')
    new_per_window = frame_count - context_count
    window_count = math.ceil(lead_frames / new_per_window)
    if dates.shape[1] < (window_count - 1) * new_per_window + frame_count:
        raise ValueError('A sliding-window forecast needs a date for every frame its windows cover')
    if state is None:
        known = context
        generated = context.new_zeros((len(context), 0, *context.shape[2:]))
    else:
        known = state['context'].to(context)
        generated = state['generated'].to(context)
        _restore_generators(generators, state['generator'])
    for window_index in range(generated.shape[1] // new_per_window, window_count):
        start = window_index * new_per_window
        window_conditioning = conditioning(known, range(context_count), frame_count)
        window = frames.sample_window(
            model.prob_path,
            _model(window_conditioning.wrap_denoiser(model.denoiser), dates[:, start:start + frame_count]),
            model.solver,
            sampling_steps,
            (len(context), frame_count, *context.shape[2:]),
            generators=generators,
            device=context.device,
            dtype=context.dtype,
            conditioning=window_conditioning,
        )
        generated = torch.cat((generated, window[:, context_count:]), dim=1)
        known = window[:, -context_count:]
        if on_step is not None:
            on_step(window_index + 1, {
                'context': known, 'generated': generated, 'generator': _generator_states(generators),
            })
    return generated[:, :lead_frames]


def full_trajectory_geometry(context_frames, lead_frames, blanket_size, blanket_overlap_frac):
    """Calculate full-trajectory forecast blanket geometry.

    Parameters
    ----------
    context_frames, lead_frames : int
        Number of context and forecast frames.
    blanket_size : int
        Frames per blanket.
    blanket_overlap_frac : float
        Fraction of blanket frames that overlap.

    Returns
    -------
    tuple of int
        Padded frame count and blanket stride.
    """
    from rolling_da.assimilation import trajectory_geometry

    return trajectory_geometry(context_frames + lead_frames, blanket_size, blanket_overlap_frac)


class ContextBlankets:
    """Denoise one blanket, conditioned on the context frames it contains.

    Parameters
    ----------
    model : ForecastModel
        Forecast denoiser and sampling components.
    context : torch.Tensor
        Known latent context frames.
    conditioning : ContextConditioning
        Factory for context conditioning.
    blanket_stride : int
        Distance between blanket starts.
    """

    def __init__(self, model, context, conditioning, blanket_stride):
        self.model = model
        self.context = context
        self.conditioning = conditioning
        self.blanket_stride = blanket_stride

    def __call__(self, window, noise_level, *, date, blanket_id):
        start = blanket_id * self.blanket_stride
        context_count = self.context.shape[1]
        positions = [frame - start for frame in range(context_count) if start <= frame < start + window.shape[1]]
        known = self.context[:, [start + position for position in positions]]
        blanket_conditioning = self.conditioning(known, positions, window.shape[1])
        return blanket_conditioning.wrap_denoiser(self.model.denoiser)(window, noise_level, date=date)


def full_trajectory_forecast(
    model, context, dates, lead_frames, generator, *, sampling_steps, blanket_overlap_frac,
    conditioning, rank=0, world_size=1, all_gather=None, broadcast=None, state=None, on_step=None,
):
    """APPA full-trajectory forecast of ``lead_frames`` frames for one example.

    ``context`` ``(1, c, H, W, C)`` is placed at the start of the trajectory, which is
    padded to the blanket geometry and sampled jointly as reanalysis samples, with
    blankets spread across ranks. Only blankets containing context frames are
    conditioned (MMPS); the soft mask projects the context at the trajectory level.
    ``dates`` ``(1, D, 4)`` needs a date for every padded frame. A step is one solver
    step; ``state`` holds the trajectory and generator after the steps taken.

    Parameters
    ----------
    model : ForecastModel
        Forecast denoiser and sampling components.
    context : torch.Tensor
        Known context, shape ``(1, c, H, W, C)``.
    dates : torch.Tensor
        Dates covering the padded trajectory, shape ``(1, D, 4)``.
    lead_frames : int
        Number of lead frames to produce.
    generator : torch.Generator
        Sampling generator.
    sampling_steps : int
        Number of solver steps.
    blanket_overlap_frac : float
        Fraction of blanket frames that overlap.
    conditioning : ContextConditioning
        Context conditioning factory.
    rank : int, optional
        Global rank.
    world_size : int, optional
        Number of ranks.
    all_gather, broadcast : callable or None, optional
        Distributed gather and broadcast operations.
    state : mapping or None, optional
        Saved sampling state for resumption.
    on_step : callable or None, optional
        Callback invoked after each solver step.

    Returns
    -------
    torch.Tensor
        Forecast lead frames.

    Raises
    ------
    ValueError
        If the batch holds more than one example, the context frame count is out of
        range, or ``dates`` is too short.
    """
    frames = model.diffusion_frames
    blanket_size = frames.frame_count
    context_count = context.shape[1]
    if context.shape[0] != 1:
        raise ValueError('A full-trajectory forecast samples one example at a time')
    if not 1 <= context_count < blanket_size:
        raise ValueError(f'forecast_context_frames must be between 1 and {blanket_size - 1}')
    padded, stride = full_trajectory_geometry(context_count, lead_frames, blanket_size, blanket_overlap_frac)
    if dates.shape[1] < padded:
        raise ValueError('A full-trajectory forecast needs a date for every padded frame')
    trajectory_denoiser = rolling_da.appa.diffusion.DistributedOverlappingTrajectoryDenoiser(
        ContextBlankets(model, context, conditioning, stride),
        blanket_size,
        stride,
        rank=rank,
        world_size=world_size,
        all_gather=all_gather,
    )
    date = dates[:, :padded]

    def trajectory_model(noise_level, trajectory):
        return trajectory_denoiser(trajectory, noise_level, date=date)

    start_step, initial_state = 0, None
    if state is not None:
        start_step = state['step']
        initial_state = state['trajectory'].to(context)
        generator.set_state(state['generator'].clone())

    def report(step, x):
        if on_step is not None:
            on_step(step, {'step': step, 'trajectory': x.detach(), 'generator': generator.get_state()})

    trajectory = frames.sample_trajectory(
        model.prob_path,
        trajectory_model,
        model.solver,
        sampling_steps,
        (1, padded, *context.shape[2:]),
        generator=generator,
        device=context.device,
        dtype=context.dtype,
        start_step=start_step,
        initial_state=initial_state,
        on_step=report,
        rank=rank,
        broadcast=broadcast,
        conditioning=conditioning(context, range(context_count), padded),
    )
    return trajectory[:, context_count:context_count + lead_frames]


# Configuration ----------------------------------------------------------------


@dataclass(frozen=True)
class ForecastConfig:
    strategy: str
    first_datetime: tuple
    last_datetime: tuple
    lead_frames: int
    member_count: int
    context_frames: int
    # The Forecast method noises the true context frames by this standard deviation.
    initial_state_noise_scale: float
    batch_size: int
    sampling_steps: int
    rng_seed: int

    @property
    def context_variance(self):
        """Return the MMPS variance of context frames.

        Returns
        -------
        float
            Initial-state noise scale squared.
        """
        return self.initial_state_noise_scale ** 2


def configure_forecast(parameters):
    """Read and validate the ``forecast`` parameter group.

    Parameters
    ----------
    parameters : mapping
        Experiment parameter groups.

    Returns
    -------
    ForecastConfig
        Validated forecast configuration.

    Raises
    ------
    ValueError
        If the strategy is unknown, a count is not positive, the dates are reversed, or
        the noise scale is not finite and positive.
    """
    from rolling_da.assimilation import datetime_tuple

    group = 'forecast'
    strategy = parameter(parameters, group, 'forecast_strategy', str)
    if strategy not in STRATEGIES:
        raise ValueError(f'forecast->forecast_strategy must be one of {sorted(STRATEGIES)}, not {strategy!r}')
    config = ForecastConfig(
        strategy=strategy,
        first_datetime=datetime_tuple(parameter(parameters, group, 'first_datetime')),
        last_datetime=datetime_tuple(parameter(parameters, group, 'last_datetime')),
        # inference_frame_count counts the initial state; the lead frames follow it.
        lead_frames=parameter(parameters, group, 'inference_frame_count', int) - 1,
        member_count=parameter(parameters, group, 'ensemble_size', int),
        context_frames=parameter(parameters, group, 'forecast_context_frames', int),
        initial_state_noise_scale=parameter(parameters, group, 'initial_state_noise_scale', float),
        batch_size=parameter(parameters, group, 'batch_size', int),
        # Truncated like reanalysis; for rolling, int(int(s) / n) == int(s / n), as in filtering.
        sampling_steps=int(parameter(parameters, group, 'window_sampling_steps', float)),
        rng_seed=parameter(parameters, group, 'rng_seed', int),
    )
    if config.lead_frames < 1:
        raise ValueError('forecast->inference_frame_count must be at least 2: the initial state and one lead frame')
    if config.last_datetime < config.first_datetime:
        raise ValueError('forecast->last_datetime must not precede forecast->first_datetime')
    for field, name in (
        ('member_count', 'ensemble_size'),
        ('context_frames', 'forecast_context_frames'), ('batch_size', 'batch_size'),
        ('sampling_steps', 'window_sampling_steps'),
    ):
        if getattr(config, field) < 1:
            raise ValueError(f'forecast->{name} must be positive')
    if not math.isfinite(config.initial_state_noise_scale) or config.initial_state_noise_scale <= 0:
        raise ValueError('forecast->initial_state_noise_scale must be finite and positive')
    return config


def configure_context_conditioning(parameters, context_variance):
    """Configure APPA forecast context conditioning.

    Parameters
    ----------
    parameters : mapping
        Experiment parameter groups.
    context_variance : float
        MMPS observation variance for context frames.

    Returns
    -------
    ContextConditioning
        Configured MMPS or soft-mask conditioning factory.
    """
    from rolling_da.assimilation import conditioning_kind, mmps_config, soft_mask_config

    if conditioning_kind(parameters) == 'mmps':
        return ContextConditioning('mmps', mmps=mmps_config(parameters), variance=context_variance)
    return ContextConditioning(
        'soft_mask', resample_count=soft_mask_config(parameters).resample_count, variance=context_variance,
    )


def check_strategy(config, diffusion_frames):
    """Check forecast strategy compatibility with the model's frames.

    Parameters
    ----------
    config : ForecastConfig
        Forecast strategy settings.
    diffusion_frames : DiffusionFrames
        Model's temporal diffusion schedule.

    Returns
    -------
    int or None
        Steps per frame for rolling forecasts, otherwise None.

    Raises
    ------
    ValueError
        If the context frame count or sampling steps do not suit the strategy and the
        model's frame schedule.
    """
    frame_count = diffusion_frames.frame_count
    if config.strategy == 'rolling':
        clean = diffusion_frames.clean_frame_count
        if clean < 1:
            raise ValueError('A rolling forecast needs a model with at least one clean frame')
        if config.context_frames != clean:
            raise ValueError(
                f'forecast_context_frames must equal the model\'s clean_frame_count ({clean}) '
                'for a rolling forecast'
            )
        steps_per_frame = int(config.sampling_steps / (frame_count - clean))
        if steps_per_frame < 1:
            raise ValueError(
                f'forecast->window_sampling_steps must be at least {frame_count - clean} for a rolling forecast'
            )
        return steps_per_frame
    if not 1 <= config.context_frames < frame_count:
        raise ValueError(f'forecast_context_frames must be between 1 and {frame_count - 1}')
    return None


def date_count(config, diffusion_frames, blanket_overlap_frac=None):
    """Calculate how many frame dates a forecast strategy needs.

    Parameters
    ----------
    config : ForecastConfig
        Forecast strategy settings.
    diffusion_frames : DiffusionFrames
        Model's temporal diffusion schedule.
    blanket_overlap_frac : float or None, optional
        Full-trajectory blanket overlap fraction.

    Returns
    -------
    int
        Number of dates from the first context frame.
    """
    frame_count, context = diffusion_frames.frame_count, config.context_frames
    lead = config.lead_frames
    if config.strategy == 'rolling':
        return max(context + lead, lead + frame_count - 1)
    if config.strategy == 'sliding_window':
        new = frame_count - context
        return max(context + lead, (math.ceil(lead / new) - 1) * new + frame_count)
    padded, _ = full_trajectory_geometry(context, lead, frame_count, blanket_overlap_frac)
    return padded

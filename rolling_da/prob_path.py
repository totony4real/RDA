import math
from enum import StrEnum
from functools import partial

import torch
import torch.nn as nn
from torch import Tensor
from einops import rearrange, reduce
from tqdm import tqdm

import rolling_da.utils
from rolling_da.conditioning import NO_CONDITIONING, conditioned_step, finish


def euler_step(
    model, noise_level, noise_level_next, x, noise_sampler=None,
):
    """Take one Euler probability-flow step in noise-level coordinates.

    Parameters
    ----------
    model : callable
        Denoiser accepting noise levels and the state.
    noise_level, noise_level_next : Tensor
        Current and next per-frame noise levels.
    x : Tensor
        Current state.
    noise_sampler : callable or None, optional
        Unused; accepted for the solver interface.

    Returns
    -------
    Tensor
        State after the Euler step.
    """
    denoised = model(noise_level, x)
    derivative = DiffusionFrames.map(torch.div)(x - denoised, noise_level)
    return x + DiffusionFrames.map(torch.mul)(
        noise_level_next - noise_level, derivative,
    )


def heun_step(
    model, noise_level, noise_level_next, x, noise_sampler=None,
):
    """Take one second-order Heun probability-flow step.

    Parameters
    ----------
    model : callable
        Denoiser accepting noise levels and the state.
    noise_level, noise_level_next : Tensor
        Current and next per-frame noise levels.
    x : Tensor
        Current state.
    noise_sampler : callable or None, optional
        Unused; accepted for the solver interface.

    Returns
    -------
    Tensor
        State after the Heun step.
    """
    denoised = model(noise_level, x)
    derivative = DiffusionFrames.map(torch.div)(x - denoised, noise_level)
    delta = noise_level_next - noise_level
    predicted = x + DiffusionFrames.map(torch.mul)(delta, derivative)
    denoised_next = model(noise_level_next, predicted)
    derivative_next = DiffusionFrames.map(torch.div)(
        predicted - denoised_next, noise_level_next,
    )
    return x + DiffusionFrames.map(torch.mul)(
        delta, (derivative + derivative_next) / 2,
    )


def predictor_corrector_step(
    model, noise_level, noise_level_next, x,
    *,
    predictor_step=euler_step, correction_step_count=2, langevin_step_size=0.1,
    noise_sampler=None,
):
    if noise_sampler is None:
        raise ValueError('predictor_corrector_step requires a noise_sampler')
    for _ in range(correction_step_count):
        denoised = model(noise_level, x)
        noise = DiffusionFrames.map(torch.mul)(
            noise_level, noise_sampler(x.shape, device=x.device, dtype=x.dtype),
        )
        x = (
            x
            + langevin_step_size * (denoised - x)
            + math.sqrt(2 * langevin_step_size) * noise
        )
    return predictor_step(
        model, noise_level, noise_level_next, x, noise_sampler=noise_sampler,
    )


def configure_solver(parameters):
    predictors = {
        'sampler_euler': euler_step,
        'sampler_heun': heun_step,
    }
    selected_predictors = [
        name for name in predictors if name in parameters
    ]
    if len(selected_predictors) != 1:
        raise ValueError(
            f'Expected exactly one predictor sampler group of {sorted(predictors)}, '
            f'found {selected_predictors}.',
        )
    predictor = predictors[selected_predictors[0]]
    if parameters.get('sampler_predictor_corrector') is None:
        return predictor

    group = 'sampler_predictor_corrector'
    correction_step_count = rolling_da.utils.parameter(parameters, group, 'correction_step_count', int)
    langevin_step_size = rolling_da.utils.parameter(parameters, group, 'langevin_step_size', float)
    if correction_step_count < 0:
        raise ValueError('correction_step_count must be non-negative')
    if not math.isfinite(langevin_step_size) or langevin_step_size <= 0:
        raise ValueError('langevin_step_size must be finite and positive')
    return partial(
        predictor_corrector_step,
        predictor_step=predictor,
        correction_step_count=correction_step_count,
        langevin_step_size=langevin_step_size,
    )



class ProbPath(StrEnum):
    VARIANCE_PRESERVING = 'prob_path_variance_preserving'
    RECTIFIED = 'prob_path_rectified'
    ELUCIDATED = 'prob_path_elucidated'


class DiffusionFrames(nn.Module):
    @staticmethod
    def map(f):
        return torch.vmap(torch.vmap(f))

    @staticmethod
    def sampling_steps_per_frame(frame_count, clean_frame_count, window_sampling_steps):
        return window_sampling_steps / (frame_count - clean_frame_count)

    @staticmethod
    def _randn(shape, generators=None, **kwargs):
        if generators is None:
            return torch.randn(shape, **kwargs)
        else:
            if 'generator' in kwargs:
                raise ValueError('Pass either generator or generators, not both.')
            if len(generators) != shape[0]:
                raise ValueError(
                    f'Expected one generator per batch member ({shape[0]}), got {len(generators)}.'
                )
            return rearrange([
                torch.randn(shape[1:], generator=generator, **kwargs)
                for generator in generators
            ], 'B ... -> B ...', B=shape[0])

    def sample_noise(self, noise_level, shape, generators=None, **kwargs):
        noise = self._randn(shape, generators=generators, **kwargs)
        return self.map(torch.mul)(noise_level, noise)

    def loss_weight(self, prob_path, noise_level):
        return prob_path.loss_weight(noise_level)

    def mse(self, error):
        return reduce(error.square(), 'B T C H W -> T', 'mean')

    def loss(self, prob_path, noise_level, x, xhat):
        loss_per_sample_frame = reduce((xhat - x).square(), 'B T C H W -> B T', 'mean')
        loss_per_frame = reduce(
            self.loss_weight(prob_path, noise_level) * loss_per_sample_frame,
            'B T -> T', 'mean',
        )
        mse_per_frame = reduce(loss_per_sample_frame, 'B T -> T', 'mean')
        return loss_per_frame, mse_per_frame


class UniformDiffusionFrames(DiffusionFrames):
    """Apply one diffusion time uniformly across every frame.

    Parameters
    ----------
    frame_count : int
        Number of frames in each model window.
    """

    def __init__(self, frame_count):
        super().__init__()
        self.frame_count = frame_count

    def t(self, t):
        return t.expand(self.frame_count)

    def batch_t(self, t):
        return torch.vmap(self.t)(t)

    def sample_window(
        self,
        prob_path,
        model,
        solver,
        sampling_steps,
        shape,
        *,
        generators,
        device,
        dtype,
        conditioning=NO_CONDITIONING,
    ):
        """Sample a batch of uniformly diffused windows, each from its own generator.

        Every step goes through ``conditioning`` (projection and RePaint repeats), and
        the final clean estimate is projected at noise level zero.

        Parameters
        ----------
        prob_path : ProbabilityPath
            Noise schedule.
        model : callable
            Denoiser accepting noise levels and a window.
        solver : callable
            Single diffusion solver step.
        sampling_steps : int
            Positive number of solver steps.
        shape : tuple of int
            Batch and window shape.
        generators : sequence of torch.Generator
            One random generator per window.
        device : torch.device or str
            Device for sampled noise.
        dtype : torch.dtype
            Dtype for sampled noise.
        conditioning : Conditioning, optional
            Projection and RePaint conditioning.

        Returns
        -------
        Tensor
            Final conditioned clean windows.

        Raises
        ------
        ValueError
            If the step count is invalid or the generator count differs from
            the batch size.
        """
        if sampling_steps < 1 or not float(sampling_steps).is_integer():
            raise ValueError('sampling_steps must be a positive integer')
        if len(generators) != shape[0]:
            raise ValueError('Each window needs its own generator')
        sampling_steps = int(sampling_steps)
        noise_sampler = partial(self._randn, generators=generators)
        times = torch.linspace(1, 0, sampling_steps + 1, device=device)
        frames = (shape[0], shape[1])
        x = self.map(torch.mul)(
            prob_path.noise_level(times[0].expand(*frames)),
            noise_sampler(shape, device=device, dtype=dtype),
        )
        for time, time_next in zip(times[:-1], times[1:]):
            x = conditioned_step(
                solver,
                model,
                conditioning,
                prob_path.noise_level(time.expand(*frames)),
                prob_path.noise_level(time_next.expand(*frames)),
                x,
                noise_sampler,
            ).detach()
        clean = model(prob_path.noise_level(times[-1].expand(*frames)), x).detach()
        return finish(conditioning, clean, noise_sampler).detach()

    def sample_trajectory(
        self,
        prob_path,
        model,
        solver,
        sampling_steps,
        shape,
        *,
        generator,
        device,
        dtype,
        start_step=0,
        initial_state=None,
        on_step=None,
        rank=0,
        broadcast=None,
        conditioning=NO_CONDITIONING,
    ):
        """Jointly sample one uniformly diffused trajectory on all ranks.

        A resumed sampler passes the number of solver steps already taken as
        ``start_step`` and the trajectory after them as ``initial_state``, with
        ``generator`` restored to its state at that point. ``on_step(step, x)`` is
        called on every rank after each solver step, with ``step`` counting the
        steps taken so far. Across ranks, ``rank`` is this process's global rank and
        ``broadcast(tensor, src)`` shares rank 0's noise, so every rank holds the same
        trajectory; without ``broadcast`` there is one process. ``conditioning``
        projects known values after each step and sets the RePaint repeats; its noise
        comes from the same synchronized stream.

        Parameters
        ----------
        prob_path : ProbabilityPath
            Noise schedule.
        model : callable
            Denoiser accepting noise levels and the trajectory.
        solver : callable
            Single diffusion solver step.
        sampling_steps : int
            Positive number of solver steps.
        shape : tuple of int
            Trajectory shape, with batch size one.
        generator : torch.Generator
            Random generator used on rank zero.
        device : torch.device or str
            Device for sampled noise.
        dtype : torch.dtype
            Dtype for sampled noise.
        start_step : int, optional
            Number of solver steps already completed.
        initial_state : Tensor or None, optional
            Trajectory state after ``start_step`` steps, required on resume.
        on_step : callable or None, optional
            Callback invoked as ``on_step(step, x)`` after each step.
        rank : int, optional
            Global rank of this process.
        broadcast : callable or None, optional
            Operation that broadcasts rank zero's noise.
        conditioning : Conditioning, optional
            Projection and RePaint conditioning.

        Returns
        -------
        Tensor
            Final conditioned clean trajectory.

        Raises
        ------
        ValueError
            If the shape, step count or resume state is invalid.
        """
        if len(shape) < 2 or shape[0] != 1:
            raise ValueError('Reanalysis sampling requires one trajectory member')
        if sampling_steps < 1 or not float(sampling_steps).is_integer():
            raise ValueError('sampling_steps must be a positive integer')
        sampling_steps = int(sampling_steps)
        def synchronized_standard_normal(noise_shape, *, device, dtype):
            if rank == 0:
                noise = torch.randn(
                    noise_shape,
                    generator=generator,
                    device=device,
                    dtype=dtype,
                )
            else:
                noise = torch.empty(
                    noise_shape, device=device, dtype=dtype,
                )
            if broadcast is not None:
                noise = broadcast(noise, src=0).to(device=device, dtype=dtype)
            return noise

        if not 0 <= start_step <= sampling_steps:
            raise ValueError('start_step must be between zero and sampling_steps')
        if (start_step > 0) != (initial_state is not None):
            raise ValueError('A resumed sampler needs both start_step and initial_state')
        times = torch.linspace(1, 0, sampling_steps + 1, device=device)
        if initial_state is None:
            initial_t = times[0].expand(shape[0], shape[1])
            initial_noise_level = prob_path.noise_level(initial_t)
            x = self.map(torch.mul)(
                initial_noise_level, synchronized_standard_normal(shape, device=device, dtype=dtype),
            )
        else:
            if tuple(initial_state.shape) != tuple(shape):
                raise ValueError('initial_state does not match the trajectory shape')
            x = initial_state.to(device=device, dtype=dtype)
        time_iteration = enumerate(
            zip(times[start_step:], times[start_step + 1:]), start=start_step + 1,
        )
        if rank == 0:
            time_iteration = tqdm(time_iteration, total=sampling_steps - start_step)
        for step, (time, time_next) in time_iteration:
            t = time.expand(shape[0], shape[1])
            t_next = time_next.expand(shape[0], shape[1])
            noise_level = prob_path.noise_level(t)
            noise_level_next = prob_path.noise_level(t_next)
            x = conditioned_step(
                solver,
                model,
                conditioning,
                noise_level,
                noise_level_next,
                x,
                synchronized_standard_normal,
            ).detach()
            if on_step is not None:
                on_step(step, x)
        clean = model(prob_path.noise_level(times[-1].expand(
            shape[0], shape[1],
        )), x).detach()
        return finish(conditioning, clean, synchronized_standard_normal).detach()


class RollingDiffusionFrames(DiffusionFrames):
    def __init__(self, frame_count, clean_frame_count, noise_clean_frames=False, prob_init=0.0):
        """Initialize a rolling diffusion schedule.

        Parameters
        ----------
        frame_count : int
            Number of frames in the window; at least two.
        clean_frame_count : int
            Number of clean frames, less than ``frame_count``.
        noise_clean_frames : bool, optional
            Whether to set clean frames' time to that of the first nonclean
            frame instead of zero.
        prob_init : float, optional
            Probability of training with ``t_init`` instead of ``t_lin``.

        Raises
        ------
        ValueError
            If the frame counts are invalid.
        """
        super().__init__()
        if frame_count < 2:
            raise ValueError('frame_count must be at least 2')
        if not 0 <= clean_frame_count < frame_count:
            raise ValueError('clean_frame_count must be between zero and frame_count - 1')
        self.frame_count = frame_count
        self.register_buffer('frame_index', torch.arange(frame_count), persistent=False)
        self.clean_frame_count = clean_frame_count
        self.noise_clean_frames = noise_clean_frames
        self.prob_init = prob_init

    def t_init(self, t):
        """Compute the initialization schedule's per-frame times.

        Parameters
        ----------
        t : Tensor
            Scalar global time.

        Returns
        -------
        Tensor
            Per-frame times clipped to the interval [0, 1].
        """
        t_res = (self.frame_index - self.clean_frame_count) / (self.frame_count - self.clean_frame_count) + t
        t_res = torch.where(
            self.frame_index >= self.clean_frame_count,
            t_res,
            t_res[self.clean_frame_count] if self.noise_clean_frames else 0.,
        )
        return t_res.clamp(min=0., max=1.)

    def t_lin(self, t):
        """Compute the linear schedule's per-frame times.

        Parameters
        ----------
        t : Tensor
            Scalar global time.

        Returns
        -------
        Tensor
            Per-frame times clipped to the interval [0, 1].
        """
        t_res = (self.frame_index + t - self.clean_frame_count) / (self.frame_count - self.clean_frame_count)
        if self.noise_clean_frames:
            t_res = torch.maximum(t_res, t_res[self.clean_frame_count])
            return t_res.clamp(min=0., max=1.)
        return t_res.clamp(min=0., max=1.)

    def batch_t(self, t):
        use_t_init = torch.rand_like(t) < self.prob_init
        t_init = torch.vmap(self.t_init)(t)
        t_lin = torch.vmap(self.t_lin)(t)
        t_res = torch.where(use_t_init[:, None], t_init, t_lin)
        return t_res

    def shift_and_append_noise(
        self, prob_path, t_global, shift, x_noise_level, x, generators=None,
        **kwargs,
    ):
        _, clean_frames, noiser_frames = torch.tensor_split(
            x, [shift, shift + self.clean_frame_count], dim=1,
        )

        t_post_shift = self.batch_t(t_global + shift)
        noise_level_post_shift = prob_path.noise_level(t_post_shift)

        if self.noise_clean_frames:
            clean_frames_noise_level = x_noise_level[:, shift:shift+self.clean_frame_count]
            target_noise_level = noise_level_post_shift[:, :self.clean_frame_count]
            noise_level_increment = (
                target_noise_level.square() - clean_frames_noise_level.square()
            ).sqrt()
            clean_frames_noise_increment = self.sample_noise(
                noise_level_increment,
                clean_frames.shape,
                generators=generators,
                dtype=x.dtype, device=x.device,
            )
            clean_frames = clean_frames + clean_frames_noise_increment

        fresh_noise = self.sample_noise(
            noise_level_post_shift[:, -shift:],
            (x.shape[0], shift, *x.shape[2:]),
            generators=generators,
            dtype=x.dtype, device=x.device,
        )
        return torch.cat((
            clean_frames,
            noiser_frames,
            fresh_noise,
        ), dim=1)

    def sample(
        self, prob_path, model, solver, average_steps_per_frame, t_global, x,
        generators=None, conditioning=NO_CONDITIONING,
    ):
        """Advance the rolling window until at least one frame becomes clean.

        Parameters
        ----------
        prob_path : ProbabilityPath
            Noise schedule.
        model : callable
            Denoiser accepting noise levels and a window.
        solver : callable
            Single diffusion solver step.
        average_steps_per_frame : float
            Number of solver steps per unit of global time.
        t_global : Tensor
            Current global diffusion time for each batch member.
        x : Tensor
            Current window in EDM coordinates.
        generators : sequence of torch.Generator or None, optional
            Per-member random generators; None uses the default generator.
        conditioning : Conditioning, optional
            Projection and RePaint conditioning.

        Returns
        -------
        t_global : Tensor
            Updated global time after shifting the window.
        x : Tensor
            Shifted window with fresh noise appended.
        generated : Tensor
            Newly clean frames.
        """
        dt = 1 / average_steps_per_frame
        noise_sampler = partial(self._randn, generators=generators)
        generated = None
        while generated is None:
            t_global_next = t_global - dt
            t, t_next = self.batch_t(t_global), self.batch_t(t_global_next)
            noise_level = prob_path.noise_level(t)
            noise_level_next = prob_path.noise_level(t_next)
            x_next = conditioned_step(
                solver, model, conditioning, noise_level, noise_level_next, x, noise_sampler,
            )
            frames_now_clean = (t_next[0] == 0).sum()
            shift = frames_now_clean - self.clean_frame_count
            if shift > 0:
                x_next_clean = finish(conditioning, model(noise_level_next, x_next), noise_sampler)
                generated = x_next_clean[:, self.clean_frame_count:frames_now_clean]
                x_next = self.shift_and_append_noise(
                    prob_path,
                    t_global_next,
                    shift,
                    noise_level_next,
                    x_next,
                    x_clean=x_next_clean,
                    generators=generators,
                )
                t_global = t_global_next + shift
            else:
                t_global = t_global_next
            x = x_next
        return t_global, x, generated


class ERDMDiffusionFrames(RollingDiffusionFrames):
    """Split an elucidated noise schedule into rolling temporal segments.

    Parameters
    ----------
    frame_count : int
        Number of frames in a window.
    clean_frame_count : int
        Number of clean context frames.
    noise_clean_frames : bool, optional
        Whether clean frames follow the first nonclean frame's time.
    p_mean, p_std : float, optional
        Mean and positive standard deviation of the log-normal noise-level
        distribution used for loss weighting.
    noise_alpha : float, optional
        Nonnegative strength of temporal noise correlation.

    Raises
    ------
    ValueError
        If the frame counts or distribution parameters are invalid.
    """

    def __init__(
        self,
        frame_count,
        clean_frame_count,
        noise_clean_frames=False,
        p_mean=2.0,
        p_std=1.2,
        noise_alpha=1.0,
    ):
        super().__init__(frame_count, clean_frame_count, noise_clean_frames=noise_clean_frames, prob_init=0.)
        if not math.isfinite(p_mean):
            raise ValueError('p_mean must be finite')
        if not math.isfinite(p_std) or p_std <= 0:
            raise ValueError('p_std must be finite and positive')
        if not math.isfinite(noise_alpha) or noise_alpha < 0:
            raise ValueError('noise_alpha must be finite and nonnegative')

        self.p_mean = p_mean
        self.p_std = p_std
        self.noise_alpha = noise_alpha

    def t(self, t):
        return self.t_lin(t)

    def batch_t(self, t):
        return torch.vmap(self.t)(t)

    def temporally_correllate_noise(self, noise, previous_noise=None):
        if previous_noise is None:
            frames = [noise[:, 0]]
            start = 1
        else:
            frames = []
            start = 0

        previous_scale = self.noise_alpha / math.sqrt(1 + self.noise_alpha**2)
        independent_scale = 1 / math.sqrt(1 + self.noise_alpha**2)
        for frame_index in range(start, noise.shape[1]):
            prior = frames[-1] if frames else previous_noise
            frames.append(
                previous_scale * prior
                + independent_scale * noise[:, frame_index]
            )

        return torch.stack(frames, dim=1)

    def sample_noise(
        self, noise_level, shape, previous_noise=None, generators=None, **kwargs,
    ):
        noise = self._randn(shape, generators=generators, **kwargs)
        if self.noise_alpha > 0:
            noise = self.temporally_correllate_noise(noise, previous_noise=previous_noise)
        return self.map(torch.mul)(noise_level, noise)

    def loss_weight(self, prob_path, noise_level):
        distribution = torch.distributions.LogNormal(loc=self.p_mean, scale=self.p_std)
        lognormal_pdf = distribution.log_prob(noise_level)
        return (prob_path.loss_weight(noise_level).log() + lognormal_pdf).exp()

    def shift_and_append_noise(
        self, prob_path, t_global, shift, x_noise_level, x, x_clean=None,
        generators=None, **kwargs,
    ):
        if self.noise_alpha == 0:
            return super().shift_and_append_noise(
                prob_path, t_global, shift, x_noise_level, x,
                generators=generators, **kwargs,
            )

        if x_noise_level is None:
            raise ValueError('Must pass x_noise_level')
        if x_clean is None:
            raise ValueError('Must pass x_clean')

        _, clean_frames, noiser_frames = torch.tensor_split(
            x, [shift, shift + self.clean_frame_count], dim=1,
        )

        t_post_shift = self.batch_t(t_global + shift)
        noise_level_post_shift = prob_path.noise_level(t_post_shift)

        if shift + self.clean_frame_count == self.frame_count and self.noise_clean_frames:
            noise = self.temporally_correllate_noise(self._randn(
                (x.shape[0], shift, *x.shape[2:]),
                generators=generators,
                dtype=x.dtype, device=x.device,
            ))
            fresh_noise_level = noise_level_post_shift[:, -shift:]
            target_noise_level = noise_level_post_shift[:, :self.clean_frame_count]
            target_noise = self.sample_noise(
                target_noise_level,
                (x.shape[0], self.clean_frame_count, *x.shape[2:]),
                previous_noise=noise[:, 0],
                generators=generators,
                dtype=x.dtype, device=x.device,
            ).flip([1])
            clean_frames = x_clean[:, shift:shift+self.clean_frame_count] + target_noise
            fresh_noise = self.map(torch.mul)(fresh_noise_level, noise)
        else:
            noise = self.map(torch.div)(x - x_clean, x_noise_level)
            if self.noise_clean_frames:
                target_noise_level = noise_level_post_shift[:, :self.clean_frame_count]
                previous_noise = noise[:, shift + self.clean_frame_count]
                target_noise = self.sample_noise(
                    target_noise_level,
                    clean_frames.shape,
                    previous_noise=previous_noise,
                    generators=generators,
                    dtype=x.dtype, device=x.device,
                ).flip([1])
                clean_frames = x_clean[:, shift:shift+self.clean_frame_count] + target_noise

            fresh_noise = self.sample_noise(
                noise_level_post_shift[:, -shift:],
                (x.shape[0], shift, *x.shape[2:]),
                previous_noise=noise[:, -1],
                generators=generators,
                dtype=x.dtype, device=x.device,
            )
        return torch.cat((
            clean_frames,
            noiser_frames,
            fresh_noise,
        ), dim=1)


class ProbabilityPath(nn.Module):
    def __init__(self, data_std=1.):
        super().__init__()
        self.data_std = data_std

    def scale(self, t: Tensor) -> Tensor:
        raise NotImplementedError()

    def noise_level(self, t: Tensor) -> Tensor:
        raise NotImplementedError()

    def c_in(self, noise_level):
        return 1 / (self.data_std**2 + noise_level.square()).sqrt()

    def c_skip(self, noise_level):
        data_std_2 = self.data_std**2
        return data_std_2 / (data_std_2 + noise_level.square())

    def c_out(self, noise_level):
        return self.data_std * noise_level / (self.data_std**2 + noise_level.square()).sqrt()

    def c_noise(self, noise_level):
        return noise_level.log() / 4

    def mean(self, t: Tensor, x: Tensor) -> Tensor:
        return self.scale(t) * x

    def loss_weight(self, noise_level: Tensor) -> Tensor:
        return 1 / self.c_out(noise_level).square()


class VariancePreserving(ProbabilityPath):
    r"""Variance-preserving probability path.

    .. math::
        \mu(t) & = \alpha(t) \\
        \sigma(t)^2 & = 1 - \alpha(t)^2 + \eta^2

    Parameters
    ----------
    data_std : float, optional
        Standard deviation used for denoiser preconditioning.
    alpha : {'lin', 'cos', 'exp'}, optional
        Form of :math:`\alpha(t)`.
    eta : float, optional
        Numerical stability term and terminal scale parameter.

    Raises
    ------
    ValueError
        If ``alpha`` is not a supported schedule.
    """
    def __init__(
        self,
        data_std=1.,
        alpha: str = 'cos',
        eta: float = 1e-3,
    ):
        super().__init__(data_std=data_std)
        self.eta = eta
        if alpha == 'lin':
            self.alpha = lambda t: 1 - (1 - eta) * t
        elif alpha == 'cos':
            self.alpha = lambda t: torch.cos(math.acos(math.sqrt(eta)) * t) ** 2
        elif alpha == 'exp':
            self.alpha = lambda t: torch.exp(math.log(eta) * t**2)
        else:
            raise ValueError()

    def scale(self, t: Tensor) -> Tensor:
        return self.alpha(t)

    def noise_level(self, t: Tensor) -> Tensor:
        alpha = self.alpha(t)
        return (1 - alpha**2 + self.eta**2).sqrt() / alpha


class RectifiedSchedule(ProbabilityPath):
    r"""Variance-exploding probability path used by rectified diffusion.

    .. math::
        \mu(t) & = 1 \\
        \sigma(t) & = \frac{t + (1 - t) \sigma_\min}
        {t (\sigma_\max^{-1} - 1) + 1}

    Parameters
    ----------
    data_std : float, optional
        Standard deviation used for denoiser preconditioning.
    sigma_min : float, optional
        Initial noise scale.
    sigma_max : float, optional
        Final noise scale.
    """

    def __init__(
        self,
        data_std=1.,
        sigma_min: float = 1e-3,
        sigma_max: float = 1e3,
    ):
        super().__init__(data_std=data_std)
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max

    def scale(self, t):
        return torch.ones_like(t)

    def noise_level(self, t):
        t = t.float()
        return ((1 - t) * self.sigma_min + t) / ((1 - t) + t / self.sigma_max)


class ElucidatedSchedule(ProbabilityPath):
    """Variance-exploding noise schedule used by ERDM.

    Parameters
    ----------
    data_std : float, optional
        Standard deviation used for denoiser preconditioning.
    sigma_min, sigma_max : float, optional
        Initial and final noise scales.
    rho : float, optional
        Exponent controlling the interpolation between noise scales.
    """

    def __init__(
        self,
        data_std=1.,
        sigma_min: float = 0.002,
        sigma_max: float = 500.0,
        rho: float = -10.0,
    ):
        super().__init__(data_std=data_std)
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.rho = rho

    def scale(self, t):
        return torch.ones_like(t)

    def noise_level(self, t):
        t = t.float()
        return (
            self.sigma_min ** (1 / self.rho)
            + t * (self.sigma_max ** (1 / self.rho) - self.sigma_min ** (1 / self.rho))
        ) ** self.rho


def configure_prob_path(parameters):
    prob_path_groups = set(parameters) & {prob_path.value for prob_path in ProbPath}
    if len(prob_path_groups) != 1:
        raise ValueError(
            'Expected exactly one probability path parameter group, found '
            f'{sorted(prob_path_groups)}.'
        )
    prob_path_group = ProbPath(prob_path_groups.pop())
    match prob_path_group:
        case ProbPath.VARIANCE_PRESERVING:
            return VariancePreserving(**parameters[prob_path_group])
        case ProbPath.RECTIFIED:
            return RectifiedSchedule(**parameters[prob_path_group])
        case ProbPath.ELUCIDATED:
            return ElucidatedSchedule(**parameters[prob_path_group])


def configure_diffusion_frames(parameters):
    """Build diffusion frames without mutating the experiment parameters.

    Parameters
    ----------
    parameters : mapping
        Training experiment parameter groups.

    Returns
    -------
    DiffusionFrames
        Configured temporal diffusion schedule.
    """
    frame_count = parameters['dataset_window']['frame_count']
    if (rolling := parameters.get('rolling_diffusion_frames')) is not None:
        rolling = dict(rolling)
        clean_frame_frac = rolling.pop('clean_frame_frac')
        rolling['clean_frame_count'] = int(frame_count * clean_frame_frac)
        if (erdm := parameters.get('diffusion_frames_erdm')) is not None:
            rolling = {**rolling, **erdm}
            return ERDMDiffusionFrames(frame_count, **rolling)
        else:
            return RollingDiffusionFrames(frame_count, **rolling)
    else:
        return UniformDiffusionFrames(frame_count)

"""Conditioning on known information: MMPS guidance or a soft mask.

A sampling step conditions at two points, so :class:`Conditioning` has a hook for
each, and there are two soft masks, one per hook:

- ``wrap_denoiser`` corrects the denoiser's clean estimate. MMPS guides it toward
  the observations; the soft mask on observations (:class:`ObservationSoftMask`)
  decodes the latent estimate, blends it with the known field in physical space,
  and re-encodes it.
- ``project`` blends known values into the noisy latent state after each solver
  step. Only the soft mask on latent values (:class:`LatentSoftMask`) uses it, for
  forecast context frames, whose latents are known exactly.

``resample_count`` repeats each step, re-noising between repeats, as RePaint does.

Both soft masks are adapted from DiffDA's. The observation soft mask departs from
the paper: it corrects the clean estimate rather than blending noised observations
into the noisy state, and works in latent space through the autoencoder.

The sampling loops in :mod:`rolling_da.prob_path` call ``project`` and the repeats
through :func:`conditioned_step`; methods call ``wrap_denoiser`` where they build
each window's denoiser, since that is where a window's observations are known.

References
----------
.. [1] Huang et al., "DiffDA: a Diffusion Model for Weather-scale Data
   Assimilation", 2024, https://arxiv.org/abs/2401.05932.
.. [2] Lugmayr et al., "RePaint: Inpainting using Denoising Diffusion
   Probabilistic Models", 2022.
"""
import math
from dataclasses import dataclass, field
from typing import Callable, Protocol

import torch
import torch.nn as nn
from einops import rearrange, repeat
from torch import Tensor

import rolling_da.appa.diffusion


def _per_frame(noise_level, x):
    """Reshape per-frame noise levels for broadcasting against a state.

    Parameters
    ----------
    noise_level : Tensor
        Per-frame noise levels, shape ``(B, T)``.
    x : Tensor
        State whose trailing dimensions are broadcast over.

    Returns
    -------
    Tensor
        Noise levels with singleton trailing dimensions.
    """
    return noise_level.reshape(*noise_level.shape, *(1,) * (x.ndim - noise_level.ndim))


class Conditioning(Protocol):
    resample_count: int

    def wrap_denoiser(self, denoiser):
        """Wrap a denoiser to condition its clean estimate.

        Parameters
        ----------
        denoiser : callable
            Denoiser accepting ``(x, noise_level, **kwargs)``.

        Returns
        -------
        callable
            Denoiser with the same interface.
        """

    def project(self, x, noise_level, noise_sampler):
        """Project a state after a solver step.

        Parameters
        ----------
        x : Tensor
            State to project.
        noise_level : Tensor
            Current per-frame noise levels.
        noise_sampler : callable
            Noise source accepting a shape, device and dtype.

        Returns
        -------
        Tensor
            Projected state.
        """


class NoConditioning:
    """Condition on nothing: the sampling loops behave exactly as unconditioned."""

    resample_count = 1

    def wrap_denoiser(self, denoiser):
        return denoiser

    def project(self, x, noise_level, noise_sampler):
        return x


NO_CONDITIONING = NoConditioning()


def renoise(x, noise_level, noise_level_previous, noise_sampler):
    """Add noise to raise the state's noise level.

    Parameters
    ----------
    x : Tensor
        Current state.
    noise_level, noise_level_previous : Tensor
        Current and target per-frame noise levels.
    noise_sampler : callable
        Noise source accepting shape, device and dtype.

    Returns
    -------
    Tensor
        Re-noised state.
    """
    increment = (noise_level_previous.square() - noise_level.square()).clamp(min=0).sqrt()
    noise = noise_sampler(x.shape, device=x.device, dtype=x.dtype)
    return x + _per_frame(increment, noise) * noise


def conditioned_step(solver, model, conditioning, noise_level, noise_level_next, x, noise_sampler):
    """Take one solver step, project, and repeat ``resample_count`` times.

    Between repeats the state is re-noised from ``noise_level_next`` back to
    ``noise_level``. With one repeat and an identity projection this is exactly
    one solver step, drawing no extra noise.

    Parameters
    ----------
    solver : callable
        Diffusion solver step.
    model : callable
        Denoiser used by the solver.
    conditioning : Conditioning
        Projection and repeat settings.
    noise_level, noise_level_next : Tensor
        Current and next per-frame noise levels.
    x : Tensor
        Current state.
    noise_sampler : callable
        Noise source accepting shape, device and dtype.

    Returns
    -------
    Tensor
        Conditioned state after the solver step.
    """
    for repeat_index in range(conditioning.resample_count):
        if repeat_index:
            x = renoise(x_next, noise_level_next, noise_level, noise_sampler)
        x_next = solver(model, noise_level, noise_level_next, x, noise_sampler=noise_sampler)
        x_next = conditioning.project(x_next, noise_level_next, noise_sampler)
    return x_next


def finish(conditioning, x_clean, noise_sampler):
    """Project a final clean estimate at noise level zero.

    Parameters
    ----------
    conditioning : Conditioning
        Projection to apply.
    x_clean : Tensor
        Clean estimate.
    noise_sampler : callable
        Noise source supplied to the projection.

    Returns
    -------
    Tensor
        Projected clean estimate.
    """
    zeros = x_clean.new_zeros(x_clean.shape[:2])
    return conditioning.project(x_clean, zeros, noise_sampler)


# MMPS -----------------------------------------------------------------------

@dataclass(frozen=True)
class MMPSSettings:
    coefficient: float
    clip: float
    tweedie_covariance: bool
    iterations: int

    def term(self, operator, observation, variance):
        """Construct an observation term using these settings' strength and clip.

        Parameters
        ----------
        operator : callable
            Observation operator.
        observation : Tensor
            Observed values.
        variance : Tensor
            Observation error variance.

        Returns
        -------
        MMPSTerm
            Observation term for MMPS guidance.
        """
        return rolling_da.appa.diffusion.MMPSTerm(
            operator, observation, variance,
            strength_coefficient=self.coefficient, clip=self.clip,
        )


@dataclass(frozen=True)
class MMPSConditioning:
    """MMPS guidance by ``terms`` (``MMPSTerm``), solved with ``settings``; no projection.

    The settings' covariance and iterations apply to every term; each term carries
    its own strength and clip.

    Parameters
    ----------
    settings : MMPSSettings
        Covariance and solver settings.
    terms : tuple of MMPSTerm
        Observation terms.
    resample_count : int, optional
        Number of solver-step repetitions.
    """

    settings: MMPSSettings
    terms: tuple
    resample_count: int = 1

    def wrap_denoiser(self, denoiser):
        return rolling_da.appa.diffusion.MMPSDenoiser(
            denoiser,
            self.terms,
            tweedie_covariance=self.settings.tweedie_covariance,
            iterations=self.settings.iterations,
        )

    def project(self, x, noise_level, noise_sampler):
        return x


@dataclass(frozen=True)
class SelectFrames:
    """Observe selected latent frames of a window as a flattened vector.

    Parameters
    ----------
    positions : tuple of int
        Frame indices within the window.
    """
    positions: tuple

    def __call__(self, x):
        return x[:, list(self.positions)].flatten(1)


# Soft mask on latent values ---------------------------------------------------

@dataclass(frozen=True)
class LatentSoftMask:
    """Blend known latent values, noised to each step's level, into the state.

    ``known`` and ``mask`` broadcast against the state ``(B, T, ...)``; ``mask`` is in
    [0, 1]. With nothing known (a zero mask) there is nothing to harmonize, so the
    projection and the RePaint repeats are skipped and sampling is unconditioned.

    Parameters
    ----------
    known : Tensor
        Known latent values.
    mask : Tensor
        Blend weights between zero and one.
    repeats : int, optional
        Number of solver-step repetitions when the mask is nonempty.

    Raises
    ------
    ValueError
        If ``repeats`` is not positive or mask values lie outside [0, 1].
    """

    known: Tensor
    mask: Tensor
    repeats: int = 1

    def __post_init__(self):
        if self.repeats < 1:
            raise ValueError('soft_mask_resample_count must be positive')
        if ((self.mask < 0) | (self.mask > 1)).any():
            raise ValueError('A soft mask must lie between 0 and 1')

    @property
    def empty(self):
        return not bool(self.mask.any())

    @property
    def resample_count(self):
        return 1 if self.empty else self.repeats

    def wrap_denoiser(self, denoiser):
        return denoiser

    def project(self, x, noise_level, noise_sampler):
        if self.empty:
            return x
        known = self.known.to(x)
        if noise_level.any():
            noise = noise_sampler(x.shape, device=x.device, dtype=x.dtype)
            known = known + _per_frame(noise_level, noise) * noise
        mask = self.mask.to(x)
        return mask * known + (1 - mask) * x


# Grid geometry -----------------------------------------------------------------

@dataclass(frozen=True)
class Grid:
    """A latitude-longitude grid; positions are flattened latitude-major, ``(H W)``.

    Distances are great-circle distances measured in latitude cells, so a kernel a
    fixed number of cells wide spans more longitude cells toward the poles.

    Parameters
    ----------
    latitudes, longitudes : array-like
        One-dimensional coordinate values in degrees.

    Raises
    ------
    ValueError
        If either coordinate array is empty.
    """

    latitudes: Tensor
    longitudes: Tensor

    def __post_init__(self):
        latitudes = torch.as_tensor(self.latitudes, dtype=torch.float64).flatten()
        longitudes = torch.as_tensor(self.longitudes, dtype=torch.float64).flatten()
        if len(latitudes) < 1 or len(longitudes) < 1:
            raise ValueError('A grid needs at least one latitude and one longitude')
        object.__setattr__(self, 'latitudes', latitudes)
        object.__setattr__(self, 'longitudes', longitudes)

    @property
    def shape(self):
        return len(self.latitudes), len(self.longitudes)

    @property
    def size(self):
        return math.prod(self.shape)

    @property
    def cell(self):
        """Return the smallest coordinate spacing in radians.

        Returns
        -------
        float
            Latitude spacing, or longitude spacing for a single latitude.

        Raises
        ------
        ValueError
            If the selected coordinates do not have distinct consecutive values.
        """
        spacing = self.latitudes.diff().abs() if len(self.latitudes) > 1 else self.longitudes.diff().abs()
        if len(spacing) == 0 or not (spacing > 0).all():
            raise ValueError('Grid coordinates must be distinct')
        return math.radians(spacing.min().item())

    def coordinates(self, positions):
        """Look up coordinates of flattened positions.

        Parameters
        ----------
        positions : array-like
            Latitude-major flattened grid indices.

        Returns
        -------
        latitude, longitude : Tensor
            Coordinates in radians, each with the shape of ``positions``.
        """
        positions = torch.as_tensor(positions, dtype=torch.int64).cpu()
        width = len(self.longitudes)
        return (
            torch.deg2rad(self.latitudes[positions // width]),
            torch.deg2rad(self.longitudes[positions % width]),
        )

    def distances(self, sources, targets):
        """Calculate great-circle distances between grid positions.

        Parameters
        ----------
        sources, targets : array-like
            One-dimensional flattened grid indices.

        Returns
        -------
        Tensor
            Distances in latitude cells, with shape ``(sources, targets)``.
        """
        lat_s, lon_s = self.coordinates(sources)
        lat_t, lon_t = self.coordinates(targets)
        return self._haversine(lat_s[:, None], lon_s[:, None], lat_t[None], lon_t[None])

    def _haversine(self, lat_a, lon_a, lat_b, lon_b):
        half = (
            torch.sin((lat_b - lat_a) / 2).square()
            + torch.cos(lat_a) * torch.cos(lat_b) * torch.sin((lon_b - lon_a) / 2).square()
        )
        return 2 * torch.asin(half.clamp(0, 1).sqrt()) / self.cell

    def offsets(self, origins, positions):
        """Local north and east offsets, in latitude cells, of ``positions`` from ``origins``.

        ``origins`` has shape ``(P,)`` and ``positions`` ``(P, K)``; longitude
        differences wrap and are scaled by the cosine of the origin's latitude.

        Parameters
        ----------
        origins : Tensor
            Flattened origin indices, shape ``(P,)``.
        positions : Tensor
            Flattened target indices, shape ``(P, K)``.

        Returns
        -------
        north, east : Tensor
            Local offsets in latitude-cell units, each of shape ``(P, K)``.
        """
        lat_o, lon_o = self.coordinates(origins)
        lat_p, lon_p = self.coordinates(positions.flatten())
        lat_p, lon_p = lat_p.reshape(positions.shape), lon_p.reshape(positions.shape)
        north = (lat_p - lat_o[:, None]) / self.cell
        east = torch.remainder(lon_p - lon_o[:, None] + math.pi, 2 * math.pi) - math.pi
        east = east * torch.cos(lat_o[:, None]) / self.cell
        return north, east


def kernel_radius(kernel_size):
    return (kernel_size - 1) / 2


def observation_distance(observed, grid, *, chunk=4096):
    """Great-circle distance, in latitude cells, from every position to the nearest observed one.

    ``observed`` holds flattened grid positions. Observed positions are at distance
    0; with nothing observed every distance is infinite. Returns ``(grid.size,)``.

    Parameters
    ----------
    observed : array-like
        Flattened observed grid indices.
    grid : Grid
        Physical grid.
    chunk : int, optional
        Number of target positions evaluated at once.

    Returns
    -------
    Tensor
        Nearest-observation distances, shape ``(grid.size,)``.
    """
    observed = torch.as_tensor(observed, dtype=torch.int64).unique()
    distance = torch.full((grid.size,), math.inf, dtype=torch.float64)
    if len(observed) == 0:
        return distance
    targets = torch.arange(grid.size)
    for start in range(0, grid.size, chunk):
        part = targets[start:start + chunk]
        distance[part] = grid.distances(observed, part).min(dim=0).values
    distance[observed] = 0
    return distance


def mask_from_distance(distance, sigma, kernel_size):
    """The softbleed weight at each ``distance`` from the nearest observation.

    1 at distance 0, ``exp(-d^2 / 2 sigma^2)`` within the kernel radius
    ``(kernel_size - 1) / 2`` cells, and 0 beyond it. With ``sigma`` 0 it is the hard
    mask. Works elementwise, so ``distance`` may have any shape.

    Parameters
    ----------
    distance : Tensor
        Distance to the nearest observation in latitude-cell units.
    sigma : float
        Gaussian width in latitude cells; zero gives a hard mask.
    kernel_size : int
        Kernel diameter in latitude cells.

    Returns
    -------
    Tensor
        Weights with the same shape as ``distance``.
    """
    distance = torch.as_tensor(distance, dtype=torch.float64)
    observed = distance == 0
    if sigma == 0:
        return observed.to(torch.float64)
    weight = torch.exp(-(distance / sigma).square() / 2)
    weight = torch.where(distance <= kernel_radius(kernel_size), weight, 0)
    return torch.where(observed, 1.0, weight)


def softbleed(observed, grid, sigma, kernel_size, *, chunk=4096):
    """Spread a hard mask with a Gaussian kernel by max-product convolution.

    ``observed`` holds flattened grid positions. The result, one value per position,
    is the largest kernel weight over observed positions within the kernel radius,
    ``(kernel_size - 1) / 2`` cells: 1 at observed positions, falling with
    great-circle distance, and 0 beyond the radius. The weight falls with distance,
    so the largest is the nearest observation's. With ``sigma`` 0 it is the hard mask.

    Parameters
    ----------
    observed : array-like
        Flattened observed grid indices.
    grid : Grid
        Physical grid.
    sigma : float
        Gaussian width in latitude cells.
    kernel_size : int
        Kernel diameter in latitude cells.
    chunk : int, optional
        Number of target positions evaluated at once.

    Returns
    -------
    Tensor
        Soft-mask weights, one per grid position.
    """
    return mask_from_distance(observation_distance(observed, grid, chunk=chunk), sigma, kernel_size)


def channel_distances(operator, grid, frame_index, channel_count):
    """Distance from every position to the nearest cell observing each channel.

    The smallest over the sources that observe the channel; infinite for a channel
    no source observes. Returns ``(positions, channels)``.

    Parameters
    ----------
    operator : ObservationOperator
        Observation sources and selections.
    grid : Grid
        Physical grid.
    frame_index : int
        Observation frame index.
    channel_count : int
        Number of physical channels.

    Returns
    -------
    Tensor
        Distances in latitude cells, shape ``(positions, channels)``.
    """
    distances = torch.full((grid.size, channel_count), math.inf, dtype=torch.float64)
    for source in operator.sources:
        spatial, channels = source.selection(frame_index)
        distance = observation_distance(spatial.cpu(), grid)
        channels = channels.cpu()
        distances[:, channels] = torch.minimum(distances[:, channels], distance[:, None])
    return distances


# Local universal kriging --------------------------------------------------------

KRIGING_NEIGHBORS = 32
KRIGING_DRIFTS = ('constant', 'linear')


def krige(grid, positions, anomalies, nugget, targets, *, radius, kriging_range,
          drift='linear', neighbors=KRIGING_NEIGHBORS, chunk=2048):
    """Kriging of ``anomalies`` at ``targets`` from nearby observations.

    ``positions`` ``(K,)`` are observed grid positions with ``anomalies`` ``(K, C)``
    and per-observation ``nugget`` variances ``(K,)``. Each target uses its nearest
    ``neighbors`` observations within ``radius`` cells, an exponential covariance with
    range ``kriging_range`` cells and a sill fit per channel. With ``drift``
    ``'linear'`` (universal kriging) the drift is linear in local north and east
    offsets; where the neighbors are too few or collinear to fit a plane, it is the
    constant alone. With ``'constant'`` it is always the constant (ordinary kriging).
    Either way the weights sum to one. Returns ``(len(targets), C)``; a target with
    no observation in reach gets 0.

    Parameters
    ----------
    grid : Grid
        Physical grid.
    positions : Tensor
        Observed flattened grid positions, shape ``(K,)``.
    anomalies : Tensor
        Observed anomalies, shape ``(K, C)``.
    nugget : Tensor
        Observation error variances, shape ``(K,)``.
    targets : Tensor
        Flattened target positions.
    radius : float
        Maximum neighbor distance in latitude cells.
    kriging_range : float
        Exponential covariance range in latitude cells.
    drift : {'linear', 'constant'}, optional
        Drift model.
    neighbors : int, optional
        Maximum neighbors per target.
    chunk : int, optional
        Number of targets processed at once.

    Returns
    -------
    Tensor
        Kriged anomalies, shape ``(len(targets), C)``.

    Raises
    ------
    ValueError
        If ``drift`` is not one of ``KRIGING_DRIFTS``.
    """
    if drift not in KRIGING_DRIFTS:
        raise ValueError(f'Kriging drift must be one of {KRIGING_DRIFTS}, got {drift!r}')
    positions = torch.as_tensor(positions, dtype=torch.int64).cpu()
    anomalies = torch.as_tensor(anomalies, dtype=torch.float64).cpu()
    nugget = torch.as_tensor(nugget, dtype=torch.float64).cpu()
    targets = torch.as_tensor(targets, dtype=torch.int64).cpu()
    channel_count = anomalies.shape[1]
    estimate = torch.zeros(len(targets), channel_count, dtype=torch.float64)
    if len(positions) == 0 or len(targets) == 0:
        return estimate
    linear = drift == 'linear'
    mean_nugget = nugget.mean()
    spread = anomalies.var(dim=0, unbiased=False) if len(positions) > 1 else anomalies.new_zeros(channel_count)
    # Sill of the signal: the anomalies' variance beyond the observation noise.
    sill = torch.maximum(spread - mean_nugget, 0.1 * mean_nugget).clamp(min=1e-12)
    k = min(neighbors, len(positions))
    for start in range(0, len(targets), chunk):
        part = targets[start:start + chunk]
        distance = grid.distances(positions, part).T  # (P, K_all)
        nearest = distance.topk(k, dim=1, largest=False)
        valid = nearest.values <= radius  # (P, k)
        index = nearest.indices
        neighbor_positions = positions[index]
        covariance = torch.exp(-_pairwise(grid, neighbor_positions) / kriging_range)  # (P, k, k), unit sill
        target_covariance = torch.exp(-nearest.values / kriging_range)  # (P, k)
        north, east = grid.offsets(part, neighbor_positions)
        basis = torch.stack((torch.ones_like(north), north, east), dim=-1)  # (P, k, 3)
        both = valid[:, :, None] & valid[:, None, :]
        covariance = torch.where(both, covariance, 0)
        target_covariance = torch.where(valid, target_covariance, 0)
        basis = torch.where(valid[..., None], basis, 0)
        reached = valid.any(dim=1)
        # A linear drift needs neighbors spanning a plane; otherwise keep the constant.
        if linear:
            plane = torch.linalg.matrix_rank(basis, rtol=1e-6) == 3
        else:
            plane = torch.zeros(len(part), dtype=torch.bool)
        basis[..., 1:] = torch.where(plane[:, None, None], basis[..., 1:], 0)
        # Per channel: covariance / sill + nugget / sill on the diagonal.
        ratio = nugget[index][:, None, :] / sill[None, :, None]  # (P, C, k)
        system_size = k + 3
        system = covariance.new_zeros(len(part), channel_count, system_size, system_size)
        system[..., :k, :k] = covariance[:, None]
        diagonal = torch.where(valid[:, None, :], ratio, 1.0)  # padding rows: identity
        system[..., range(k), range(k)] += diagonal
        system[..., :k, k:] = basis[:, None]
        system[..., k:, :k] = basis.transpose(1, 2)[:, None]
        # Unused drift terms (and the constant, for a target out of reach) decouple.
        unused = torch.stack((~reached, ~plane, ~plane), dim=1).to(system.dtype)  # (P, 3)
        system[..., range(k, system_size), range(k, system_size)] = unused[:, None]
        rhs = covariance.new_zeros(len(part), channel_count, system_size)
        rhs[..., :k] = target_covariance[:, None]
        rhs[..., k] = reached[:, None].to(rhs.dtype)
        weights = torch.linalg.solve(system, rhs)[..., :k]  # (P, C, k)
        weights = torch.where(valid[:, None, :], weights, 0)
        values = anomalies[index].transpose(1, 2)  # (P, C, k)
        estimate[start:start + len(part)] = torch.where(
            reached[:, None], (weights * values).sum(dim=-1), 0,
        )
    return estimate


def _pairwise(grid, positions):
    """Compute pairwise great-circle distances within each row of positions.

    Parameters
    ----------
    grid : Grid
        Physical grid.
    positions : Tensor
        Flattened grid indices, shape ``(P, k)``.

    Returns
    -------
    Tensor
        Distances in latitude cells, shape ``(P, k, k)``.
    """
    lat, lon = grid.coordinates(positions.flatten())
    lat, lon = lat.reshape(positions.shape), lon.reshape(positions.shape)
    return grid._haversine(lat[:, :, None], lon[:, :, None], lat[:, None, :], lon[:, None, :])


# Soft mask on observations -------------------------------------------------------

@dataclass(frozen=True)
class SoftMaskSettings:
    sigma: float
    kernel_size: int
    resample_count: int
    kriging_range: float
    kriging_drift: str = 'linear'


@dataclass(frozen=True)
class FrameField:
    """One frame's soft mask and known physical field.

    Parameters
    ----------
    mask, known : Tensor
        Blend weights and known values, both shaped ``(positions, channels)``.
    """

    mask: Tensor
    known: Tensor

    @property
    def empty(self):
        return not bool(self.mask.any())


def frame_field(settings, operator, grid, frame_index, observation, climatology):
    """Build a frame's softbleed mask and kriged known field in physical space.

    ``observation`` is the frame's observation vector in the operator's order and
    ``climatology`` the frame's standardized climatology ``(positions, channels)``.
    Observed values are kept exactly; elsewhere within the kernel radius of a
    channel's observations the known field is the climatology plus the kriged
    anomaly; beyond it, the climatology. The known field depends only on the kriging
    settings (kernel size, range and drift), not on ``sigma``, which shapes only the
    mask.

    Parameters
    ----------
    settings : SoftMaskSettings
        Mask and kriging settings.
    operator : ObservationOperator
        Observation selections.
    grid : Grid
        Physical grid.
    frame_index : int
        Frame whose selections are used.
    observation : Tensor
        Observation vector in operator order.
    climatology : Tensor
        Standardized physical climatology, shape ``(positions, channels)``.

    Returns
    -------
    FrameField
        Soft mask and kriged known field.

    Raises
    ------
    ValueError
        If the climatology does not match the grid.
    """
    climatology = torch.as_tensor(climatology, dtype=torch.float64).cpu()
    observation = torch.as_tensor(observation, dtype=torch.float64).cpu()
    position_count, channel_count = climatology.shape
    if position_count != grid.size:
        raise ValueError('The climatology does not match the observation grid')
    slices = operator.source_slices(frame_index)
    sources = []
    for source in operator.sources:
        spatial, channels = source.selection(frame_index)
        spatial, channels = spatial.cpu(), channels.cpu()
        values = observation[slices[source.name]].reshape(len(spatial), len(channels))
        sources.append((source, spatial, channels, values))
    distances = channel_distances(operator, grid, frame_index, channel_count)
    mask = mask_from_distance(distances, settings.sigma, settings.kernel_size).float()
    radius = kernel_radius(settings.kernel_size)

    observers = [[] for _ in range(channel_count)]
    for number, (_, _, channels, _) in enumerate(sources):
        for channel in channels.tolist():
            observers[channel].append(number)
    known = climatology.clone()
    groups = {}
    for channel, numbers in enumerate(observers):
        if numbers:
            groups.setdefault(tuple(numbers), []).append(channel)
    for numbers, channels in groups.items():
        channels = torch.tensor(channels)
        positions, anomalies, nugget = [], [], []
        for number in numbers:
            source, spatial, source_channels, values = sources[number]
            column = {value: index for index, value in enumerate(source_channels.tolist())}
            selected = values[:, [column[channel] for channel in channels.tolist()]]
            positions.append(spatial)
            anomalies.append(selected - climatology[spatial][:, channels])
            nugget.append(torch.full((len(spatial),), float(source.variance), dtype=torch.float64))
        positions, anomalies, nugget = torch.cat(positions), torch.cat(anomalies), torch.cat(nugget)
        # Channels of a group share their observers, so they share distances and reach.
        reach = distances[:, channels[0]] <= radius
        observed = torch.zeros(position_count, dtype=torch.bool)
        observed[positions] = True
        targets = (reach & ~observed).nonzero().flatten()
        if len(targets):
            known[targets[:, None], channels[None]] += krige(
                grid, positions, anomalies, nugget, targets,
                radius=radius, kriging_range=settings.kriging_range, drift=settings.kriging_drift,
            )
        # Observed cells keep their observed values, averaged where sources overlap.
        total = torch.zeros(position_count, len(channels), dtype=torch.float64)
        count = torch.zeros(position_count, 1, dtype=torch.float64)
        total.index_add_(0, positions, anomalies)
        count.index_add_(0, positions, torch.ones(len(positions), 1, dtype=torch.float64))
        cells = observed.nonzero().flatten()
        known[cells[:, None], channels[None]] = (
            climatology[cells][:, channels] + total[cells] / count[cells]
        )
    return FrameField(mask, known.float())


class SoftMaskDenoiser(nn.Module):
    """Correct the clean estimate of a window's first frames toward their known fields.

    The estimate is decoded to physical space, blended with each frame's known field
    through its soft mask, and re-encoded. Frames with an empty mask are unchanged.

    Parameters
    ----------
    denoiser : callable
        Base denoiser.
    fields : sequence of FrameField
        Physical-space masks and known fields for the leading frames.
    autoencoder : torch.nn.Module
        Deterministic autoencoder used to decode and re-encode estimates.
    latent_mean, latent_effective_std : Tensor
        Latent normalization statistics.
    timestamps : Tensor
        Date features for the conditioned frames.
    context : Tensor or None
        Physical context for the conditioned frames.
    state : StateView or None, optional
        Mapping from the sampled window to the observed state.

    Raises
    ------
    ValueError
        If the number of timestamps differs from the number of fields.
    """

    def __init__(self, denoiser, fields, autoencoder, latent_mean, latent_effective_std,
                 timestamps, context, state=None):
        super().__init__()
        self.state = state
        self.denoiser = denoiser
        self.fields = list(fields)
        self.autoencoder = autoencoder
        self.latent_mean = latent_mean
        self.latent_effective_std = latent_effective_std
        self.timestamps = timestamps
        self.context = context
        if len(self.timestamps) != len(self.fields):
            raise ValueError('Each conditioned frame needs a timestamp')

    @property
    def prob_path(self):
        return self.denoiser.prob_path

    def forward(self, x, noise_level, **kwargs):
        estimate = self.denoiser(x, noise_level, **kwargs)
        state = self.state if self.state is not None else StateView()
        return state.window(correct_estimate(
            state.state(estimate), self.fields, self.autoencoder, self.latent_mean,
            self.latent_effective_std, self.timestamps, self.context,
        ))


def correct_estimate(estimate, fields, autoencoder, latent_mean, latent_effective_std, timestamps, context):
    """Apply observation soft masks to the leading frames of a clean estimate.

    Parameters
    ----------
    estimate : Tensor
        Normalized latent estimate, shape ``(B, T, H, W, C)``.
    fields : sequence of FrameField
        Physical-space masks and known fields for the leading frames.
    autoencoder : torch.nn.Module
        Deterministic autoencoder for decoding and re-encoding.
    latent_mean, latent_effective_std : Tensor
        Latent normalization statistics.
    timestamps : Tensor
        Date features for the conditioned frames.
    context : Tensor or None
        Physical context for the conditioned frames.

    Returns
    -------
    Tensor
        Corrected latent estimate with the same shape as ``estimate``.

    Raises
    ------
    ValueError
        If the autoencoder is not in deterministic evaluation mode.
    """
    if autoencoder.training or getattr(autoencoder, 'noise', 0) != 0:
        raise ValueError('autoencoder must be in deterministic evaluation mode')
    frames = [index for index, entry in enumerate(fields) if not entry.empty]
    if not frames:
        return estimate
    batch, _, height, width, _ = estimate.shape
    std = latent_effective_std.to(estimate)
    mean = latent_mean.to(estimate)
    head = estimate[:, frames]
    latent = rearrange(head * std + mean, 'B F H W C -> (B F) (H W) C')
    decode_time = repeat(timestamps[frames], 'F ... -> (B F) ...', B=batch).to(estimate.device)
    decode_context = None if context is None else repeat(
        context[frames], 'F ... -> (B F) ...', B=batch,
    ).to(estimate)
    physical = autoencoder.decode(latent, decode_time, decode_context)
    mask = torch.stack([fields[index].mask for index in frames]).to(physical)
    known = torch.stack([fields[index].known for index in frames]).to(physical)
    mask = repeat(mask, 'F N C -> (B F) N C', B=batch)
    known = repeat(known, 'F N C -> (B F) N C', B=batch)
    blended = mask * known + (1 - mask) * physical
    encoded = autoencoder.encode(blended, decode_time, decode_context)
    corrected = rearrange(
        (encoded - mean) / std, '(B F) (H W) C -> B F H W C', B=batch, H=height, W=width,
    )
    result = estimate.clone()
    result[:, frames] = corrected
    return result


@dataclass(frozen=True)
class ObservationSoftMask:
    """Observation soft mask for one window, with a no-op projection.

    Parameters
    ----------
    fields : tuple of FrameField
        Masks and known fields for the leading frames.
    autoencoder : torch.nn.Module
        Autoencoder used for the physical-space correction.
    latent_mean, latent_effective_std : Tensor
        Latent normalization statistics.
    timestamps : Tensor
        Date features for the conditioned frames.
    context : Tensor or None
        Physical context for the conditioned frames.
    resample_count : int, optional
        Number of solver-step repetitions.
    state : StateView or None, optional
        Mapping from the sampled window to the observed state.
    """

    fields: tuple
    autoencoder: nn.Module
    latent_mean: Tensor
    latent_effective_std: Tensor
    timestamps: Tensor
    context: Tensor
    resample_count: int = 1
    state: 'StateView | None' = None

    def wrap_denoiser(self, denoiser):
        return SoftMaskDenoiser(
            denoiser, self.fields, self.autoencoder, self.latent_mean,
            self.latent_effective_std, self.timestamps, self.context, self.state,
        )

    def project(self, x, noise_level, noise_sampler):
        return x


@dataclass
class ObservationConditioner:
    """Build each window's conditioning on its frames' observations.

    It is itself the conditioning the sampling loops see (projection and repeats);
    :meth:`observing` gives the per-window conditioning whose ``wrap_denoiser`` a
    method applies. For the soft mask, each frame's mask and known field are built
    once and cached by frame index.

    Parameters
    ----------
    kind : str
        Conditioning kind.
    resample_count : int
        Number of solver-step repetitions.
    build : callable
        Factory accepting this conditioner and the observed frames.
    fields : dict, optional
        Cached soft-mask fields keyed by frame index.
    """

    kind: str
    resample_count: int
    build: Callable
    fields: dict = field(default_factory=dict)

    def wrap_denoiser(self, denoiser):
        return denoiser

    def project(self, x, noise_level, noise_sampler):
        return x

    def observing(self, frames):
        return self.build(self, frames)


@dataclass(frozen=True)
class ObservedFrames:
    """The observed frames at the head of a window, in window order.

    ``operator`` maps the window to the concatenated observation vector (MMPS);
    ``observations`` holds each frame's own observation vector (soft mask).

    Parameters
    ----------
    frame_indices : tuple of int
        Global frame indices in window order.
    timestamps : Tensor
        Date features for the observed frames.
    context : Tensor or None
        Physical context for the observed frames.
    observation, variance : Tensor
        Concatenated observation values and error variances.
    operator : callable
        Operator mapping a window to its concatenated observations.
    observations : tuple, optional
        Individual frame observation vectors.
    state : StateView or None, optional
        Mapping from the sampled window to the observed state.
    """

    frame_indices: tuple
    timestamps: Tensor
    context: Tensor
    observation: Tensor
    variance: Tensor
    operator: Callable
    observations: tuple = ()
    state: 'StateView | None' = None


@dataclass(frozen=True)
class StateView:
    """How a sampled window maps to the state that is observed: ``offset + scale * window``.

    DiffDA samples a scaled residual ``r`` and observes ``f + s * r``. Without an
    offset and scale the window is the state itself.

    Parameters
    ----------
    offset, scale : Tensor or None, optional
        Affine offset and scale. When ``offset`` is None, both transformations
        are identities; otherwise both values are needed.
    """

    offset: Tensor | None = None
    scale: Tensor | None = None

    def state(self, window):
        if self.offset is None:
            return window
        return self.offset.to(window) + self.scale.to(window) * window

    def window(self, state):
        if self.offset is None:
            return state
        return (state - self.offset.to(state)) / self.scale.to(state)


@dataclass(frozen=True)
class ObservedState:
    """Apply an observation operator to the state a window stands for.

    Parameters
    ----------
    operator : callable
        Observation operator on the state.
    view : StateView
        Mapping from the window to the state.
    """

    operator: Callable
    view: StateView

    def __call__(self, window):
        return self.operator(self.view.state(window))

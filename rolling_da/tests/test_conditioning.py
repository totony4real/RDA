"""Properties of step 9: the Conditioning interface, MMPS through it, and the soft mask."""
import dataclasses
import math
import datetime

import numpy as np
import pytest
import torch
import torch.nn as nn
from hypothesis import assume, example, given, settings, strategies as st

import rolling_da.appa.diffusion
from rolling_da import assimilation, conditioning
from rolling_da.appa.observations import ObservationOperator, ObservationSource
from rolling_da.climatology import Climatology, climatology_key, compute_climatology
from rolling_da.conditioning import (
    FrameField,
    Grid,
    LatentSoftMask,
    MMPSConditioning,
    MMPSSettings,
    NO_CONDITIONING,
    correct_estimate,
    frame_field,
    softbleed,
)
from rolling_da.prob_path import (
    ElucidatedSchedule,
    RollingDiffusionFrames,
    UniformDiffusionFrames,
    euler_step,
    heun_step,
)
from rolling_da.tests.strategies import (
    DATE_COUNT,
    TRAINER,
    mmps_groups,
    seeds,
    soft_mask_groups,
    synthetic_date,
    write_synthetic_sources,
)
from rolling_da.tests.test_filtering import make_filter, make_trainer
from rolling_da.tests.test_reanalysis import make_reanalysis


@pytest.fixture(scope='module')
def sources(tmp_path_factory):
    return write_synthetic_sources(tmp_path_factory.mktemp('sources'))


# Grids and softbleed -----------------------------------------------------------


@st.composite
def grids(draw):
    height = draw(st.integers(2, 8))
    width = draw(st.integers(2, 16))
    if draw(st.booleans()):
        latitudes = np.linspace(-90, 90, height)
    else:
        edge = draw(st.floats(10.0, 85.0))
        latitudes = np.linspace(-edge, edge, height)
    longitudes = np.arange(width) * 360.0 / width
    return Grid(torch.tensor(latitudes), torch.tensor(longitudes))


kernel_sizes = st.integers(0, 6).map(lambda half: 2 * half + 1)
sigmas = st.floats(0.0, 4.0)


@given(grids(), sigmas, kernel_sizes, st.data())
@example(Grid(torch.tensor([-45.0, 0.0, 45.0]), torch.tensor([0.0, 90.0, 180.0, 270.0])), 0.0, 3, None)
def test_softbleed_keeps_observed_points_and_falls_with_distance(grid, sigma, kernel_size, data):
    if data is None:
        observed = [4]
    else:
        observed = data.draw(st.lists(st.integers(0, grid.size - 1), max_size=grid.size, unique=True))
    mask = softbleed(observed, grid, sigma, kernel_size)
    hard = torch.zeros(grid.size, dtype=torch.float64)
    hard[observed] = 1
    assert mask.shape == (grid.size,)
    assert ((mask >= 0) & (mask <= 1)).all()
    assert (mask[observed] == 1).all()
    if sigma == 0 or not observed:
        assert torch.equal(mask, hard)
        return
    nearest = grid.distances(torch.tensor(observed), torch.arange(grid.size)).min(dim=0).values
    assert (mask[nearest > conditioning.kernel_radius(kernel_size) + 1e-9] == 0).all()
    # Never rises with distance from the nearest observation.
    order = torch.argsort(nearest)
    ordered = mask[order]
    nearer_or_tied = nearest[order]
    for left in range(len(order) - 1):
        if nearer_or_tied[left] < nearer_or_tied[left + 1] - 1e-9:
            assert ordered[left] >= ordered[left + 1:].max() - 1e-12


# Latent soft mask --------------------------------------------------------------


class Shrink(nn.Module):
    def __init__(self, prob_path):
        super().__init__()
        self.prob_path = prob_path

    def forward(self, x, noise_level, **kwargs):
        scale = noise_level.reshape(*noise_level.shape, *(1,) * (x.ndim - noise_level.ndim))
        return x / (1 + scale) + 0.1


PROB_PATH = ElucidatedSchedule(sigma_min=0.1, sigma_max=1.0, rho=1.0)
solvers = st.sampled_from([euler_step, heun_step])
resample_counts = st.integers(1, 3)


def uniform_sample(frame_count, steps, seed, solver, conditioning_):
    denoiser = Shrink(PROB_PATH)
    shape = (1, frame_count, 2, 2, 3)
    generator = torch.Generator().manual_seed(seed)
    return UniformDiffusionFrames(frame_count).sample_trajectory(
        PROB_PATH,
        lambda noise_level, x: denoiser(x, noise_level),
        solver,
        steps,
        shape,
        generator=generator,
        device='cpu',
        dtype=torch.float32,
        conditioning=conditioning_,
    )


def rolling_sample(frame_count, clean_count, seed, solver, conditioning_):
    frames = RollingDiffusionFrames(frame_count, clean_count)
    denoiser = Shrink(PROB_PATH)
    generators = [torch.Generator().manual_seed(seed)]
    window = frames._randn((1, frame_count, 2, 2, 3), generators=generators)
    t_global = torch.ones(1)
    return frames.sample(
        PROB_PATH,
        lambda noise_level, x: denoiser(x, noise_level),
        solver,
        2.0,
        t_global,
        window,
        generators=generators,
        conditioning=conditioning_,
    )


@given(st.integers(1, 4), st.integers(1, 6), st.integers(0, 2**32), solvers, resample_counts)
def test_a_full_latent_mask_ends_at_the_known_values(frame_count, steps, seed, solver, resample_count):
    known = torch.randn(1, frame_count, 2, 2, 3, generator=torch.Generator().manual_seed(seed))
    soft = LatentSoftMask(known, torch.ones_like(known), resample_count)
    assert torch.equal(uniform_sample(frame_count, steps, seed, solver, soft), known)

    _, _, generated = rolling_sample(max(frame_count, 2), 1, seed, solver, LatentSoftMask(
        known[:, :1].expand(1, max(frame_count, 2), 2, 2, 3),
        torch.ones(1, max(frame_count, 2), 2, 2, 3),
        resample_count,
    ))
    assert torch.equal(generated, known[:, :1].expand_as(generated))


@given(st.integers(1, 4), st.integers(1, 6), st.integers(0, 2**32), solvers, resample_counts)
def test_an_empty_latent_mask_equals_unconditioned_sampling(frame_count, steps, seed, solver, resample_count):
    known = torch.randn(1, frame_count, 2, 2, 3)
    soft = LatentSoftMask(known, torch.zeros_like(known), resample_count)
    assert torch.equal(
        uniform_sample(frame_count, steps, seed, solver, soft),
        uniform_sample(frame_count, steps, seed, solver, NO_CONDITIONING),
    )
    window_frames = max(frame_count, 2)
    empty = LatentSoftMask(torch.zeros(1, window_frames, 2, 2, 3), torch.zeros(1, window_frames, 2, 2, 3), resample_count)
    for left, right in zip(
        rolling_sample(window_frames, 1, seed, solver, empty),
        rolling_sample(window_frames, 1, seed, solver, NO_CONDITIONING),
    ):
        assert torch.equal(left, right)


@given(st.integers(2, 4), st.integers(2, 6), st.integers(0, 2**32))
def test_resampling_repeats_are_used(frame_count, steps, seed):
    known = torch.randn(1, frame_count, 2, 2, 3)
    mask = torch.zeros_like(known)
    mask[:, 0] = 0.5
    once = uniform_sample(frame_count, steps, seed, euler_step, LatentSoftMask(known, mask, 1))
    twice = uniform_sample(frame_count, steps, seed, euler_step, LatentSoftMask(known, mask, 2))
    assert not torch.equal(once, twice)


# MMPS through the interface ----------------------------------------------------


@given(mmps_groups, st.integers(1, 3), st.integers(1, 4), st.integers(0, 2**32))
def test_mmps_through_the_interface_gives_exactly_todays_samples(group, frame_count, steps, seed):
    settings = assimilation.mmps_config({'mmps': group})
    denoiser = Shrink(PROB_PATH)
    observation = torch.randn(1, 4, generator=torch.Generator().manual_seed(seed))
    variance = torch.full((1, 4), 0.5)

    def operator(x):
        return x[:, 0, 0].reshape(len(x), -1)[:, :4]

    # Before step 9: the loop received the MMPS denoiser and no conditioning.
    term = rolling_da.appa.diffusion.MMPSTerm(
        operator, observation, variance, strength_coefficient=settings.coefficient, clip=settings.clip,
    )
    before = rolling_da.appa.diffusion.MMPSDenoiser(
        denoiser, (term,), tweedie_covariance=settings.tweedie_covariance, iterations=settings.iterations,
    )
    expected = uniform_sample_with(before, frame_count, steps, seed, NO_CONDITIONING)
    mmps = MMPSConditioning(settings, (settings.term(operator, observation, variance),))
    actual = uniform_sample_with(mmps.wrap_denoiser(denoiser), frame_count, steps, seed, mmps)
    assert torch.equal(actual, expected)


def uniform_sample_with(denoiser, frame_count, steps, seed, conditioning_):
    generator = torch.Generator().manual_seed(seed)
    return UniformDiffusionFrames(frame_count).sample_trajectory(
        PROB_PATH,
        lambda noise_level, x: denoiser(x, noise_level),
        euler_step,
        steps,
        (1, frame_count, 2, 2, 3),
        generator=generator,
        device='cpu',
        dtype=torch.float32,
        conditioning=conditioning_,
    )


# Observation soft mask ---------------------------------------------------------


class LinearAutoencoder(nn.Module):
    """Exactly invertible autoencoder using fixed channel mixing.

    Parameters
    ----------
    channels : int
        Number of channels.
    seed : int
        Seed used to construct the mixing matrix.
    """

    def __init__(self, channels, seed):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        matrix = torch.randn(channels, channels, generator=generator, dtype=torch.float64)
        self.register_buffer('matrix', matrix + channels * torch.eye(channels, dtype=torch.float64))
        self.noise = 0
        self.eval()

    def decode(self, z, t, c=None):
        return z @ self.matrix

    def encode(self, x, t, c=None):
        return torch.linalg.solve(self.matrix.T, x.transpose(-1, -2)).transpose(-1, -2)


@given(
    st.integers(1, 3), st.integers(1, 3), st.integers(0, 2**32),
    st.sampled_from(['full', 'empty', 'partial']),
)
def test_the_observation_soft_mask_decodes_to_the_known_field(batch, frame_count, seed, kind):
    height, width, channels = 2, 3, 4
    generator = torch.Generator().manual_seed(seed)
    autoencoder = LinearAutoencoder(channels, seed)
    estimate = torch.randn(batch, frame_count + 1, height, width, channels, generator=generator, dtype=torch.float64)
    mean = torch.randn(channels, generator=generator, dtype=torch.float64)
    std = torch.rand(channels, generator=generator, dtype=torch.float64) + 0.5
    fields = []
    for _ in range(frame_count):
        if kind == 'full':
            mask = torch.ones(height * width, channels, dtype=torch.float64)
        elif kind == 'empty':
            mask = torch.zeros(height * width, channels, dtype=torch.float64)
        else:
            mask = (torch.rand(height * width, channels, generator=generator) < 0.5).double()
        fields.append(FrameField(mask, torch.randn(height * width, channels, generator=generator, dtype=torch.float64)))
    timestamps = torch.zeros(frame_count, 4)
    corrected = correct_estimate(estimate, fields, autoencoder, mean, std, timestamps, None)
    if kind == 'empty':
        assert corrected is estimate
        return
    assert torch.equal(corrected[:, frame_count:], estimate[:, frame_count:])

    def decoded(window):
        latent = (window[:, :frame_count] * std + mean).reshape(batch, frame_count, height * width, channels)
        return autoencoder.decode(latent, None)

    after, before = decoded(corrected), decoded(estimate)
    for index, entry in enumerate(fields):
        if entry.empty:
            # Frames with nothing known keep their estimate exactly.
            assert torch.equal(corrected[:, index], estimate[:, index])
            continue
        known = entry.mask.bool()
        assert torch.allclose(after[:, index][:, known], entry.known.expand(batch, -1, -1)[:, known], atol=1e-8)
        assert torch.allclose(after[:, index][:, ~known], before[:, index][:, ~known], atol=1e-8)


# Known field: kriging on the climatology anomaly --------------------------------


@st.composite
def observed_frames(draw):
    grid = draw(grids())
    channels = draw(st.integers(1, 4))
    sources = []
    for name in draw(st.sampled_from([('station',), ('satellite',), ('station', 'satellite')])):
        positions = draw(st.lists(st.integers(0, grid.size - 1), min_size=1, max_size=grid.size, unique=True))
        chosen = draw(st.lists(st.integers(0, channels - 1), min_size=1, max_size=channels, unique=True))
        sources.append(ObservationSource(
            name=name,
            spatial_indices=(torch.tensor(positions),),
            channel_indices=torch.tensor(chosen),
            variance=draw(st.floats(1e-4, 1.0)),
        ))
    return grid, channels, ObservationOperator(tuple(sources))


@given(observed_frames(), soft_mask_groups, st.floats(-3, 3), st.integers(0, 2**32))
@settings(deadline=None)  # Kriging time varies with machine load.
def test_the_known_field_keeps_observations_and_kriges_a_constant_anomaly(frame, group, offset, seed):
    grid, channels, operator = frame
    settings = assimilation.soft_mask_config({'soft_mask': group})
    generator = torch.Generator().manual_seed(seed)
    climatology = torch.randn(grid.size, channels, generator=generator, dtype=torch.float64)
    state = climatology + offset
    observation = operator(state[None], 0)[0]
    field = frame_field(settings, operator, grid, 0, observation, climatology)

    expected_mask = torch.zeros(grid.size, channels)
    for source in operator.sources:
        spread = softbleed(source.spatial_indices[0], grid, settings.sigma, settings.kernel_size).float()
        expected_mask[:, source.channel_indices] = torch.maximum(
            expected_mask[:, source.channel_indices], spread[:, None],
        )
    assert torch.equal(field.mask, expected_mask)
    nearest = torch.full((grid.size, channels), math.inf, dtype=torch.float64)
    for source in operator.sources:
        distance = grid.distances(source.spatial_indices[0], torch.arange(grid.size)).min(dim=0).values
        nearest[:, source.channel_indices] = torch.minimum(nearest[:, source.channel_indices], distance[:, None])
    # Reach is decided by distance alone, whatever sigma is.
    reach = nearest <= conditioning.kernel_radius(settings.kernel_size)
    # Outside the reach the known field is the climatology.
    assert torch.equal(field.known[~reach], climatology.float()[~reach])
    # A constant anomaly is reproduced: observed cells exactly, kriged cells closely.
    assert torch.allclose(field.known[reach], state.float()[reach], atol=1e-4)
    for source in operator.sources:
        cells = source.spatial_indices[0]
        assert torch.allclose(
            field.known[cells][:, source.channel_indices],
            state.float()[cells][:, source.channel_indices],
            atol=1e-6,
        )


@given(observed_frames(), soft_mask_groups, st.floats(0.0, 4.0), st.integers(0, 2**32))
@settings(deadline=None)  # Kriging time varies with machine load.
def test_the_known_field_does_not_depend_on_sigma(frame, group, other_sigma, seed):
    grid, channels, operator = frame
    settings_ = assimilation.soft_mask_config({'soft_mask': group})
    generator = torch.Generator().manual_seed(seed)
    climatology = torch.randn(grid.size, channels, generator=generator, dtype=torch.float64)
    observation = operator((climatology + torch.randn(grid.size, channels, generator=generator, dtype=torch.float64))[None], 0)[0]
    first = frame_field(settings_, operator, grid, 0, observation, climatology)
    second = frame_field(dataclasses.replace(settings_, sigma=other_sigma), operator, grid, 0, observation, climatology)
    assert torch.equal(first.known, second.known)


@given(grids(), sigmas, kernel_sizes, st.data())
def test_softbleed_is_the_largest_kernel_weight_over_observations(grid, sigma, kernel_size, data):
    observed = data.draw(st.lists(st.integers(0, grid.size - 1), max_size=grid.size, unique=True))
    mask = softbleed(observed, grid, sigma, kernel_size)
    # Brute force: the max-product convolution of the hard mask with the kernel.
    expected = torch.zeros(grid.size, dtype=torch.float64)
    if observed:
        expected[observed] = 1
        if sigma > 0:
            distance = grid.distances(torch.tensor(observed), torch.arange(grid.size))
            weight = torch.exp(-(distance / sigma).square() / 2)
            weight = torch.where(distance <= conditioning.kernel_radius(kernel_size), weight, 0)
            expected = torch.maximum(expected, weight.max(dim=0).values)
    assert torch.equal(mask, expected)
    distance = conditioning.observation_distance(observed, grid)
    assert torch.equal(conditioning.mask_from_distance(distance, sigma, kernel_size), mask)


@given(soft_mask_groups, st.data())
def test_every_soft_mask_parameter_reaches_its_settings(group, data):
    name = data.draw(st.sampled_from(sorted(group)))
    changed = {**group, name: data.draw(soft_mask_groups)[name]}
    assume(changed[name] != group[name])
    assert (
        assimilation.soft_mask_config({'soft_mask': group})
        != assimilation.soft_mask_config({'soft_mask': changed})
    )


@given(st.sets(st.sampled_from(['mmps', 'soft_mask', 'other'])))
def test_an_experiment_carries_exactly_one_conditioning_group(groups):
    parameters = {group: {} for group in groups}
    chosen = groups & {'mmps', 'soft_mask'}
    if len(chosen) == 1:
        assert assimilation.conditioning_kind(parameters) == chosen.pop()
    else:
        with pytest.raises(ValueError, match='conditioning group'):
            assimilation.conditioning_kind(parameters)


# Climatology --------------------------------------------------------------------


@TRAINER
@given(st.integers(0, DATE_COUNT - 1), st.integers(0, DATE_COUNT - 1), st.integers(0, DATE_COUNT - 1))
@example(first=10, last=20, probe=15).via('a probe inside the period')
@example(first=10, last=20, probe=8).via('the same hour on a day outside the period')
def test_the_climatology_is_the_seasonal_mean_of_the_training_period(sources, tmp_path_factory, first, last, probe):
    assume(first <= last)
    output = compute_climatology(
        sources.paths['physical_era5'], synthetic_date(first), synthetic_date(last),
        tmp_path_factory.mktemp('climatology')/'climatology.zarr',
    )
    climatology = Climatology(output, sources.paths['physical_statistics'])
    date = synthetic_date(probe)
    key = (date.year, date.month, date.day, date.hour)
    if not first <= probe <= last:
        # Twelve days of data: each day and hour has exactly one sample, or none.
        with pytest.raises(ValueError, match='no samples'):
            climatology.frame(key)
        return
    module = assimilation.configure_physical_data_module(
        sources.paths['physical_era5'], sources.paths['physical_statistics'],
        torch.tensor([key, key]),
    )
    module.setup('validate')
    sample = module.val_dataset[0]
    module.teardown('validate')
    expected = sample['state'][0].flatten(1).T
    assert torch.equal(climatology.frame(key), expected.float())
    assert climatology_key(key) == (date.timetuple().tm_yday, date.hour)


# Both methods with the soft mask -------------------------------------------------


@TRAINER
@given(
    st.sampled_from(['filter', 'reanalysis']), st.sampled_from(['stations', 'satellite', 'both']),
    soft_mask_groups,
)
def test_both_methods_assimilate_with_the_soft_mask(tmp_path_factory, method, observation_mode, group):
    output_dir = tmp_path_factory.mktemp('soft_mask')
    if method == 'filter':
        module, _, dates, *_ = make_filter(output_dir, observation_mode=observation_mode, soft_mask=group)
        member_count = 2
    else:
        module, dates, *_ = make_reanalysis(output_dir, observation_mode, 2, 0.5, soft_mask=group)
        member_count = 1
    assert module.conditioning.kind == 'soft_mask'
    make_trainer(output_dir).validate(module)
    trajectories = torch.load(output_dir/'trajectories.pt', weights_only=True)
    assert trajectories['analyses'].shape == (member_count, len(dates), 2, 2, 3)
    assert torch.isfinite(trajectories['analyses']).all()
    # Each assimilated frame's mask and known field were built once.
    assert set(module.conditioning.fields) == set(range(len(dates)))

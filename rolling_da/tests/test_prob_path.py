import math

import pytest
import torch

from rolling_da.prob_path import (
    ElucidatedSchedule,
    ERDMDiffusionFrames,
    ProbPath,
    RectifiedSchedule,
    RollingDiffusionFrames,
    UniformDiffusionFrames,
    VariancePreserving,
    configure_diffusion_frames,
    configure_prob_path,
)


def test_uniform_diffusion_frames_expands_t_across_frames():
    diffusion_frames = UniformDiffusionFrames(frame_count=3)
    t = torch.tensor([0.25, 0.75])

    result = diffusion_frames.batch_t(t)

    assert torch.equal(
        result,
        torch.tensor([
            [0.25, 0.25, 0.25],
            [0.75, 0.75, 0.75],
        ]),
    )


def test_rolling_diffusion_frames_batches_schedule_t():
    diffusion_frames = RollingDiffusionFrames(
        frame_count=4,
        clean_frame_count=2,
        prob_init=1,
    )
    t = torch.tensor([0.25, 0.75])

    result = diffusion_frames.batch_t(t)

    assert torch.equal(result, torch.vmap(diffusion_frames.t_init)(t))


def test_variance_preserving_noise_level_is_the_scaled_standard_deviation():
    # The path is used as x_t / alpha(t), whose noise level is sigma(t) / alpha(t).
    path = VariancePreserving(alpha='lin', eta=0.1)
    t = torch.tensor([[0.0, 0.5], [0.75, 1.0]])
    alpha = 1 - 0.9 * t

    assert torch.allclose(path.scale(t), alpha)
    assert torch.allclose(path.noise_level(t), (1 - alpha.square() + 0.01).sqrt() / alpha)


@pytest.mark.parametrize('data_std', [1.0, 2.0])
@pytest.mark.parametrize('path_class', [VariancePreserving, RectifiedSchedule, ElucidatedSchedule])
def test_loss_weight_is_the_edm_weight(path_class, data_std):
    # Karras et al. (2022): lambda(sigma) = (sigma^2 + sigma_data^2) / (sigma sigma_data)^2.
    path = path_class(data_std=data_std)
    sigma = torch.tensor([0.1, 1.0, 10.0])

    assert torch.allclose(path.loss_weight(sigma), 1 / sigma.square() + 1 / data_std**2)


def test_rectified_loss_weight_matches_da_appa_denoiser_loss():
    path = RectifiedSchedule(sigma_min=0.1, sigma_max=10.0)
    t = torch.tensor([0.0, 0.5, 1.0])
    sigma = torch.tensor([0.1, 1.0, 10.0])

    assert torch.allclose(path.loss_weight(path.noise_level(t)), 1 / sigma.square() + 1)


@pytest.mark.parametrize(
    ('diffusion_frames', 't'),
    [
        (
            UniformDiffusionFrames(frame_count=2),
            torch.tensor([[0.25, 0.25], [0.75, 0.75]]),
        ),
        (
            RollingDiffusionFrames(frame_count=2, clean_frame_count=0),
            torch.tensor([[0.25, 0.50], [0.75, 1.00]]),
        ),
    ],
)
def test_diffusion_frames_apply_probability_path_loss_weight(diffusion_frames, t):
    path = RectifiedSchedule(sigma_min=0.1, sigma_max=10.0)
    error = torch.arange(2 * 2 * 2 * 3 * 4, dtype=torch.float32).reshape(
        2, 2, 2, 3, 4,
    ) + 1

    result, mse = diffusion_frames.loss(
        path,
        t,
        torch.zeros_like(error),
        error,
    )

    squared_error = error.square().flatten(start_dim=2).mean(dim=2)
    expected = (path.loss_weight(t) * squared_error).mean(dim=0)
    assert torch.allclose(result, expected)
    assert torch.allclose(mse, squared_error.mean(dim=0))

    if isinstance(diffusion_frames, UniformDiffusionFrames):
        da_appa_loss = (
            path.loss_weight(t[:, 0])
            * error.square().flatten(start_dim=1).mean(dim=1)
        ).mean()
        assert torch.allclose(result.mean(), da_appa_loss)


def test_erdm_diffusion_frames_split_elucidated_schedule_into_segments():
    frames = ERDMDiffusionFrames(frame_count=4, clean_frame_count=0)

    start = frames.t(torch.tensor(0.0))
    end = frames.t(torch.tensor(1.0))

    assert torch.equal(start, torch.tensor([0.0, 0.25, 0.5, 0.75]))
    assert torch.equal(end, torch.tensor([0.25, 0.5, 0.75, 1.0]))
    assert torch.equal(end[:-1], start[1:])
    assert isinstance(frames, RollingDiffusionFrames)


@pytest.mark.parametrize(
    ('noise_clean_frames', 'expected_end'),
    [
        (False, torch.tensor([0.0, 0.0, 0.5, 1.0])),
        (True, torch.tensor([0.5, 0.5, 0.5, 1.0])),
    ],
)
def test_erdm_diffusion_frames_support_clean_prefix(
    noise_clean_frames,
    expected_end,
):
    frames = ERDMDiffusionFrames(
        frame_count=4,
        clean_frame_count=2,
        noise_clean_frames=noise_clean_frames,
    )

    assert torch.equal(frames.t(torch.tensor(0.0)), torch.tensor([0.0, 0.0, 0.0, 0.5]))
    assert torch.equal(frames.t(torch.tensor(1.0)), expected_end)


@pytest.mark.parametrize('clean_frame_count', [-1, 4])
def test_erdm_diffusion_frames_validate_clean_frame_count(clean_frame_count):
    with pytest.raises(ValueError, match='clean_frame_count'):
        ERDMDiffusionFrames(4, clean_frame_count=clean_frame_count)


def test_erdm_diffusion_frames_compose_path_and_lognormal_weights():
    frames = ERDMDiffusionFrames(
        frame_count=2,
        clean_frame_count=0,
        p_mean=0.0,
        p_std=1.0,
    )
    path = ElucidatedSchedule(
        sigma_min=0.1,
        sigma_max=10.0,
        rho=1.0,
        data_std=2.0,
    )
    t = torch.tensor([[0.0, 0.5]])
    sigma = path.noise_level(t)

    result = frames.loss_weight(path, sigma)

    expected_pdf = torch.exp(-torch.log(sigma).square() / 2) / (
        sigma * math.sqrt(2 * math.pi)
    )
    assert torch.allclose(result, path.loss_weight(sigma) * expected_pdf)


def test_erdm_progressive_noise_preserves_path_scale_and_temporal_correlation():
    frames = ERDMDiffusionFrames(
        frame_count=3,
        clean_frame_count=0,
        noise_alpha=1.0,
    )
    path = ElucidatedSchedule(sigma_min=0.1, sigma_max=1.0, rho=1.0)
    shape = (100_000, 3, 1, 1, 1)
    t = torch.tensor([0.0, 0.5, 1.0]).expand(shape[0], -1)

    noise = frames.sample_noise(
        path.noise_level(t),
        shape,
        generator=torch.Generator().manual_seed(5),
    )

    values = noise[:, :, 0, 0, 0]
    std = path.noise_level(t[0])
    assert torch.allclose(values.std(dim=0), std, atol=0.02, rtol=0)
    standardized = values / std
    correlation = torch.corrcoef(standardized[:, :2].T)[0, 1]
    assert correlation == pytest.approx(1 / math.sqrt(2), abs=0.02)


def test_diffusion_frames_sample_noise_applies_the_noise_level():
    frames = UniformDiffusionFrames(2)
    path = RectifiedSchedule(sigma_min=0.1, sigma_max=1.0)
    t = torch.tensor([[0.0, 1.0]])
    shape = (1, 2, 1, 1, 1)
    seed = 7

    result = frames.sample_noise(
        path.noise_level(t),
        shape,
        generator=torch.Generator().manual_seed(seed),
    )

    noise = torch.randn(shape, generator=torch.Generator().manual_seed(seed))
    expected = path.noise_level(t)[..., None, None, None] * noise
    assert torch.equal(result, expected)


def test_elucidated_schedule_endpoints_and_loss_weight():
    path = ElucidatedSchedule(
        sigma_min=0.002,
        sigma_max=500.0,
        rho=-10.0,
    )
    t = torch.tensor([0.0, 0.5, 1.0])
    sigma = path.noise_level(t)

    assert sigma[0] == pytest.approx(0.002)
    assert sigma[-1] == pytest.approx(500.0, rel=1e-5)
    assert torch.all(sigma[1:] > sigma[:-1])
    assert torch.allclose(path.loss_weight(sigma), 1 / sigma.square() + 1)


def test_rectified_schedule_matches_da_appa_probability_path():
    schedule = RectifiedSchedule(sigma_min=0.1, sigma_max=10.0)
    t = torch.tensor([0.0, 0.5, 1.0])
    x = torch.tensor([1.0, 2.0, 3.0])
    expected_std = (t + (1 - t) * 0.1) / (t * (1 / 10.0 - 1) + 1)

    assert torch.equal(schedule.mean(t, x), x)
    assert torch.allclose(schedule.noise_level(t), expected_std)
    assert torch.allclose(schedule.noise_level(t)[[0, -1]], torch.tensor([0.1, 10.0]))


@pytest.mark.parametrize(
    ('name', 'parameters', 'expected_type'),
    [
        (
            ProbPath.VARIANCE_PRESERVING,
            {'alpha': 'lin', 'eta': 0.1},
            VariancePreserving,
        ),
        (
            ProbPath.RECTIFIED,
            {'sigma_min': 0.1, 'sigma_max': 10.0},
            RectifiedSchedule,
        ),
        (
            ProbPath.ELUCIDATED,
            {
                'sigma_min': 0.002,
                'sigma_max': 500.0,
                'rho': -10.0,
            },
            ElucidatedSchedule,
        ),
    ],
)
def test_configure_prob_path_builds_the_group_path(name, parameters, expected_type):
    assert isinstance(configure_prob_path({name.value: parameters}), expected_type)


def test_configured_prob_path_uses_parameter_group():
    path = configure_prob_path({
        ProbPath.RECTIFIED.value: {'sigma_min': 0.1, 'sigma_max': 10.0},
        'trainer': {'precision': '16-mixed'},
    })

    assert isinstance(path, RectifiedSchedule)
    assert path.sigma_min == 0.1
    assert path.sigma_max == 10.0


@pytest.mark.parametrize(
    'parameters',
    [
        {},
        {
            ProbPath.VARIANCE_PRESERVING.value: {'alpha': 'cos', 'eta': 1e-3},
            ProbPath.RECTIFIED.value: {'sigma_min': 1e-3, 'sigma_max': 1e3},
        },
    ],
)
def test_configured_prob_path_requires_exactly_one_group(parameters):
    with pytest.raises(ValueError, match='exactly one probability path'):
        configure_prob_path(parameters)


def test_configured_diffusion_frames_preserves_uniform_configuration():
    frames = configure_diffusion_frames({
        'dataset_window': {'frame_count': 3},
        'rolling_diffusion': {'use_rolling_diffusion': False},
    })

    assert isinstance(frames, UniformDiffusionFrames)
    assert frames.frame_count == 3


def test_configured_diffusion_frames_selects_erdm_group():
    frames = configure_diffusion_frames({
        'dataset_window': {'frame_count': 6},
        'rolling_diffusion_frames': {
            'clean_frame_frac': 2 / 6,
            'noise_clean_frames': True,
        },
        'diffusion_frames_erdm': {
            'p_mean': 2.0,
            'p_std': 1.2,
            'noise_alpha': 1.0,
        },
    })

    assert isinstance(frames, ERDMDiffusionFrames)
    assert frames.frame_count == 6
    assert frames.clean_frame_count == 2
    assert frames.noise_clean_frames

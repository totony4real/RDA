import pytest
import torch

from rolling_da.prob_path import (
    ElucidatedSchedule,
    ERDMDiffusionFrames,
    RollingDiffusionFrames,
    UniformDiffusionFrames,
    euler_step,
    heun_step,
)


def _generators(member_ids):
    return [torch.Generator().manual_seed(100 + member_id) for member_id in member_ids]


def test_sample_noise_uses_one_generator_per_batch_member():
    frames = UniformDiffusionFrames(frame_count=2)
    noise_level = torch.ones(2, 2)
    shape = (2, 2, 1, 1, 1)

    grouped = frames.sample_noise(
        noise_level, shape, generators=_generators([3, 7]),
    )
    alone = frames.sample_noise(
        noise_level[:1], (1, *shape[1:]), generators=_generators([7]),
    )

    assert torch.equal(grouped[1], alone[0])


def test_sample_noise_validates_generator_count():
    frames = UniformDiffusionFrames(frame_count=2)

    with pytest.raises(ValueError, match='one generator per batch member'):
        frames.sample_noise(
            torch.ones(2, 2),
            (2, 2, 1, 1, 1),
            generators=_generators([1]),
        )


def test_sample_noise_preserves_singular_generator_api():
    frames = UniformDiffusionFrames(frame_count=2)
    shape = (2, 2, 1, 1, 1)
    seed = 11

    actual = frames.sample_noise(
        torch.ones(2, 2),
        shape,
        generator=torch.Generator().manual_seed(seed),
    )
    expected = torch.randn(shape, generator=torch.Generator().manual_seed(seed))

    assert torch.equal(actual, expected)


@pytest.mark.parametrize(
    'frames',
    [
        RollingDiffusionFrames(frame_count=3, clean_frame_count=1),
        ERDMDiffusionFrames(
            frame_count=2,
            clean_frame_count=1,
            noise_clean_frames=True,
            noise_alpha=1.0,
        ),
    ],
)
def test_rolling_sample_is_invariant_to_batch_grouping(frames):
    path = ElucidatedSchedule(sigma_min=0.1, sigma_max=1.0, rho=1.0)
    member_ids = [3, 7]
    grouped_x = torch.tensor(member_ids, dtype=torch.float32).reshape(2, 1, 1, 1, 1)
    grouped_x = grouped_x.expand(2, frames.frame_count, 1, 1, 1).clone()

    def model(_noise_level, x):
        return torch.zeros_like(x)

    grouped = frames.sample(
        path,
        model,
        euler_step,
        average_steps_per_frame=1,
        t_global=torch.ones(2),
        x=grouped_x,
        generators=_generators(member_ids),
    )
    alone = frames.sample(
        path,
        model,
        euler_step,
        average_steps_per_frame=1,
        t_global=torch.ones(1),
        x=grouped_x[1:2],
        generators=_generators([member_ids[1]]),
    )

    assert torch.equal(grouped[0][1], alone[0][0])
    assert torch.equal(grouped[1][1], alone[1][0])
    assert torch.equal(grouped[2][1], alone[2][0])


def test_euler_step_matches_explicit_update():
    noise_level = torch.tensor([[2.0, 4.0]])
    noise_level_next = torch.tensor([[1.0, 2.0]])
    x = torch.tensor([2.0, 8.0]).reshape(1, 2, 1, 1, 1)

    def model(level, value):
        return value / (1 + level[..., None, None, None])

    denoised = model(noise_level, x)
    derivative = (x - denoised) / noise_level[..., None, None, None]
    expected = x + (
        noise_level_next - noise_level
    )[..., None, None, None] * derivative

    assert torch.equal(euler_step(model, noise_level, noise_level_next, x), expected)


def test_heun_step_averages_endpoint_derivatives():
    noise_level = torch.tensor([[2.0]])
    noise_level_next = torch.tensor([[1.0]])
    x = torch.tensor([[[[[3.0]]]]])

    def model(level, value):
        return value / (1 + level[..., None, None, None])

    delta = (noise_level_next - noise_level)[..., None, None, None]
    derivative = (
        x - model(noise_level, x)
    ) / noise_level[..., None, None, None]
    predicted = x + delta * derivative
    derivative_next = (
        predicted - model(noise_level_next, predicted)
    ) / noise_level_next[..., None, None, None]
    expected = x + delta * (derivative + derivative_next) / 2

    assert torch.equal(heun_step(model, noise_level, noise_level_next, x), expected)

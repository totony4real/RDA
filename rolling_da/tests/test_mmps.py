from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from hypothesis import given, strategies as st

from rolling_da.appa.diffusion import MMPSDenoiser, MMPSTerm


class LinearDenoiser(nn.Module):
    def __init__(self, gain, sigma_data):
        super().__init__()
        self.gain = gain
        self.prob_path = SimpleNamespace(data_std=sigma_data)

    def forward(self, x, noise_level, **kwargs):
        return self.gain * x


def expected_mmps_mean(x, y, noise_level, gain, observation_variance, latent_variance):
    x_hat = gain * x
    residual_weight = (y - x_hat) / (observation_variance + latent_variance)
    likelihood_score = gain * residual_weight
    return x_hat + noise_level.square()[:, None] * likelihood_score


def test_mmps_tweedie_covariance_uses_edm_noise_variance():
    gain = 0.25
    sigma_data = 3.0
    observation_variance = 0.5
    x = torch.tensor([[0.5, -1.0]])
    y = torch.tensor([[1.5, 0.25]])
    noise_level = torch.tensor([2.0])
    denoiser = LinearDenoiser(gain, sigma_data)
    mmps = MMPSDenoiser(
        denoiser,
        (MMPSTerm(lambda value: value, y, observation_variance),),
        tweedie_covariance=True,
    )

    result = mmps(x, noise_level)

    latent_variance = noise_level.square()[:, None] * gain
    expected = expected_mmps_mean(
        x,
        y,
        noise_level,
        gain,
        observation_variance,
        latent_variance,
    )
    assert torch.allclose(result, expected)


@pytest.mark.parametrize(
    ("sigma_data", "expected_latent_variance"),
    [(1.0, 4 / 5), (2.0, 2.0)],
)
def test_mmps_gaussian_covariance_uses_sigma_data(
    sigma_data,
    expected_latent_variance,
):
    gain = 0.25
    observation_variance = 0.5
    x = torch.tensor([[0.5, -1.0]])
    y = torch.tensor([[1.5, 0.25]])
    noise_level = torch.tensor([2.0])
    denoiser = LinearDenoiser(gain, sigma_data)
    mmps = MMPSDenoiser(
        denoiser,
        (MMPSTerm(lambda value: value, y, observation_variance),),
        tweedie_covariance=False,
    )

    result = mmps(x, noise_level)

    expected = expected_mmps_mean(
        x,
        y,
        noise_level,
        gain,
        observation_variance,
        expected_latent_variance,
    )
    assert torch.allclose(result, expected)



floats = st.floats(-2.0, 2.0, allow_nan=False, width=32)


@given(
    st.lists(floats, min_size=4, max_size=4), st.lists(floats, min_size=4, max_size=4),
    st.lists(floats, min_size=2, max_size=2), st.floats(0.1, 2.0), st.floats(0.0, 3.0),
    st.floats(0.0, 1.0), st.booleans(),
)
def test_terms_add_their_own_guidance(x, y, z, noise, strength, clip, tweedie):
    """Check that independent MMPS term corrections add.

    Parameters
    ----------
    x, y, z : list of float
        Generated state and observation values.
    noise : float
        Noise level.
    strength : float
        Guidance strength.
    clip : float
        Guidance clip.
    tweedie : bool
        Whether to use Tweedie covariance.
    """
    denoiser = LinearDenoiser(0.5, 1.5)
    x = torch.tensor([x])
    noise_level = torch.tensor([noise])
    first = MMPSTerm(lambda v: v, torch.tensor([y]), torch.tensor(0.5), strength, clip)
    second = MMPSTerm(lambda v: v[:, :2], torch.tensor([z]), torch.tensor(0.01), 1.0, 0.0)

    def guide(*terms):
        return MMPSDenoiser(denoiser, terms, tweedie_covariance=tweedie)(x, noise_level)

    x_hat = denoiser(x, noise_level)
    assert torch.allclose(guide(first, second), guide(first) + guide(second) - x_hat, atol=1e-5)


def test_terms_without_observations_or_strength_are_skipped():
    denoiser = LinearDenoiser(0.5, 1.5)
    x, noise_level = torch.tensor([[0.5, -1.0]]), torch.tensor([1.0])
    term = MMPSTerm(lambda v: v, torch.tensor([[1.0, 2.0]]), torch.tensor(0.1))
    empty = MMPSTerm(lambda v: v[:, :0], torch.zeros(1, 0), torch.tensor(1.0))
    weightless = MMPSTerm(lambda v: v, torch.tensor([[5.0, 5.0]]), torch.tensor(0.1), 0.0)
    alone = MMPSDenoiser(denoiser, (term,))(x, noise_level)
    assert torch.equal(MMPSDenoiser(denoiser, (empty, term, weightless))(x, noise_level), alone)
    assert torch.equal(MMPSDenoiser(denoiser, (empty, weightless))(x, noise_level), denoiser(x, noise_level))

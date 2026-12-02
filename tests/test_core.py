import math
import pytest
import torch
from rda import RollingVP, RollingFilter, mmps, clip_rms, spatial_lowpass
from rda.metrics import rmse, fair_crps, energy_score, sliced_energy_distance


class Denoiser(torch.nn.Module):
    def forward(self, x, t):
        return 0.2 * x


def model():
    return RollingVP(Denoiser(), window=5, history=2)


def test_times():
    sde = model()
    zero, one = torch.zeros(1), torch.ones(1)
    expected = torch.tensor([[0.0, 0.0, 0.0, 1 / 3, 2 / 3]])
    torch.testing.assert_close(sde.rolling_times(zero), expected)
    torch.testing.assert_close(sde.rolling_times(one), torch.ones(1, 5))
    torch.testing.assert_close(sde.init_times(zero), torch.arange(5)[None] / 5)
    assert sde.sigma(zero).item() == pytest.approx(1e-3)


def test_renoise_matches_direct_noising():
    sde = model()
    clean = torch.ones(20000, 5, 1)
    a, b = torch.full((20000, 5), 0.1), torch.full((20000, 5), 0.4)
    twice = sde.renoise(sde.noise(clean, a), a, b)
    once = sde.noise(clean, b)
    assert twice.mean().item() == pytest.approx(once.mean().item(), abs=0.02)
    assert twice.std().item() == pytest.approx(once.std().item(), abs=0.02)


@pytest.mark.parametrize("solver", ["dense", "gmres"])
def test_mmps_linear_observation(solver):
    sde = model().double()
    x = torch.randn(2, 5, 3, dtype=torch.float64)
    t = sde.rolling_times(torch.full((2,), 0.1, dtype=torch.float64))
    y = torch.ones(2, 1, dtype=torch.float64)
    observe = lambda clean: clean[:, 2, :1]
    jvp = lambda clean, v: v[:, 2, :1]
    correction = mmps(sde, x, t, observe, y, 0.4, jvp, solver=solver, iterations=2)
    mu, sigma = sde.mu(t)[:, 2], sde.sigma(t)[:, 2]
    slope = (1 - 0.2 * sigma) / mu  # d clean / d x for this denoiser
    u = (y[:, 0] - sde.predict_clean(x, t)[:, 2, 0]) / (0.4 + sigma**2 / mu * slope)
    expected = torch.zeros_like(x)
    expected[:, 2, 0] = -sigma * slope * u
    torch.testing.assert_close(correction, expected)


def test_clip_and_lowpass():
    x = torch.ones(2, 3, 2 * 8 * 8)
    torch.testing.assert_close(clip_rms(x, 0.3), torch.full_like(x, 0.3))
    assert clip_rms(x, 0) is x
    torch.testing.assert_close(spatial_lowpass(x, 0.2, (2, 8, 8)), x)
    wave = torch.cos(math.pi * torch.arange(8.0)).repeat(2, 3, 2, 8, 1).flatten(-3)
    assert spatial_lowpass(wave, 0.2, (2, 8, 8)).abs().max() < 1e-5


def test_filter_only_uses_past_observations():
    sde = model()
    seen = []

    def guidance(sde, x, t, observations):
        seen.append(max(float(v) for v in observations.values()))
        return torch.zeros_like(x)

    filt = RollingFilter(sde, steps=2, guidance=guidance)
    observations = {n: torch.tensor(float(n)) for n in range(9)}
    frames = list(filt.run(torch.ones(4, 5, 3), observations, start=2, length=6))
    assert [n for n, _ in frames] == [2, 3, 4, 5]
    assert seen == [2, 2, 3, 3, 4, 4, 5, 5]
    assert frames[0][1].shape == (4, 3)


def test_metrics():
    ensemble = torch.tensor([[[0.0], [2.0]]])  # one time, two members
    truth = torch.ones(1, 1)
    assert rmse(ensemble, truth).item() == 0
    assert fair_crps(ensemble, truth).item() == 0
    assert energy_score(ensemble, truth).item() == 0.5
    levels = torch.linspace(0.005, 0.995, 199)
    samples = torch.randn(1, 4000, 1)
    quantiles = torch.quantile(torch.randn(100000), levels)[None, None]
    assert sliced_energy_distance(samples, quantiles, levels).item() < 0.01
    assert sliced_energy_distance(samples + 1, quantiles, levels).item() > 0.1

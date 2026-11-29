import math
import pytest
import torch
from rda import RollingVP, PhysicalVP, RollingFilter, forward_noise, renoise, mmps
from rda.stabilization import LowpassSchedule, spatial_lowpass, clip_rms
from rda.metrics import fair_crps, rmse, compute_energy_score, spread_skill_ratio


class Denoiser(torch.nn.Module):
    def forward(self, x, t):
        return x * 0.2


def model():
    return RollingVP(Denoiser(), (5, 3), commit_index=2)


def test_schedule():
    s = model()
    torch.testing.assert_close(
        s.local_times(0.0, batch=1), torch.tensor([[0.0, 0.0, 0.0, 1 / 3, 2 / 3]])
    )
    torch.testing.assert_close(s.local_times(1.0, batch=1), torch.ones(1, 5))
    torch.testing.assert_close(
        s.local_times(0.0, mode="init", batch=1), torch.arange(5)[None] / 5
    )
    assert s.sigma(torch.tensor(0.0)).item() == pytest.approx(0.001)


def test_incremental_variance_and_rng():
    s = model()
    x = torch.randn(3, 5, 3)
    a, b = torch.full((3, 5), 0.1), torch.full((3, 5), 0.4)
    torch.manual_seed(12)
    r = s.mu(b).unsqueeze(-1) / s.mu(a).unsqueeze(-1)
    expected = r * x + (
        s.sigma(b).unsqueeze(-1) ** 2 - r**2 * s.sigma(a).unsqueeze(-1) ** 2
    ).sqrt() * torch.randn_like(x)
    torch.manual_seed(12)
    torch.testing.assert_close(renoise(s, x, a, b), expected, rtol=0, atol=0)
    state = torch.get_rng_state()
    assert renoise(s, x, a, a) is x
    assert torch.equal(state, torch.get_rng_state())
    with pytest.raises(ValueError):
        renoise(s, x, b, a)


def test_loss_draw_order():
    s = model()
    x = torch.randn(4, 5, 3)
    torch.manual_seed(1)
    t = torch.rand(4)
    choose = torch.rand(4) < 0.5
    times = torch.where(choose[:, None], s._t_init(t, 5), s._t_roll(t, 5))
    noise = torch.randn_like(x)
    expected = (
        (
            s.eps(s.mu(times)[..., None] * x + s.sigma(times)[..., None] * noise, times)
            - noise
        )
        .square()
        .mean()
    )
    torch.manual_seed(1)
    torch.testing.assert_close(s.loss(x), expected, rtol=0, atol=0)


@pytest.mark.parametrize("solver", ["dense", "gmres"])
def test_mmps_linear(solver):
    s = model().double()
    x = torch.randn(2, 5, 3, dtype=torch.float64)
    t = s.local_times(0.1, batch=2)
    pred = lambda z: z[:, 2, :1]
    jvp = lambda z, v: v[:, 2, :1]
    y = torch.ones(2, 1, dtype=torch.float64)
    c = mmps(s, x, t, pred, y, jvp, 0.4, solver=solver, iterations=2)
    a = (1 - 0.2 * s.sigma(t)[:, 2]) / s.mu(t)[:, 2]
    u = (y[:, 0] - s._predict_x0(x, t)[:, 2, 0]) / (
        0.4 + s.sigma(t)[:, 2] ** 2 / s.mu(t)[:, 2] * a
    )
    expected = torch.zeros_like(x)
    expected[:, 2, 0] = -s.sigma(t)[:, 2] * a * u
    torch.testing.assert_close(c, expected)


def test_spatial_clip_schedule():
    x = torch.ones(2, 3, 2 * 8 * 8)
    assert spatial_lowpass(x, 0, (2, 8, 8)) is x
    torch.testing.assert_close(spatial_lowpass(x, 0.2, (2, 8, 8)), x)
    torch.testing.assert_close(clip_rms(x, 0.3), torch.full_like(x, 0.3))
    schedule = LowpassSchedule("linear", start=0.25, end=1, warmup_frac=0.25, alpha=0.5)
    assert schedule(0, 20) == 0.25
    assert schedule(19, 20) == 1.0
    assert schedule(9, 20) == pytest.approx(0.25 + 0.75 * math.sqrt(1 / 3))


def test_causality_carryover_and_immutability():
    s = model()
    seen = []

    def guidance(s, x, t, obs):
        seen.append(tuple(float(v) for v in obs.values()))
        return torch.ones_like(x) * 0.01

    filt = RollingFilter(s, steps=2, guidance=guidance, passes=2)
    initial = torch.ones(2, 5, 3)
    observations = {n: torch.tensor(n) for n in range(9)}
    snapshots = []
    torch.manual_seed(4)
    out = list(
        filt.run(initial, observations, 2, 6, callback=lambda n, x: snapshots.append(x))
    )
    assert all(max(v) <= 2 + i // 4 for i, v in enumerate(seen))
    expected = out[0][1].clone()
    snapshots[-1].zero_()
    torch.testing.assert_close(out[0][1], expected)
    torch.manual_seed(4)
    observations.update({6: torch.tensor(999), 7: torch.tensor(999)})
    again = list(filt.run(initial, observations, 2, 6))
    for (_, a), (_, b) in zip(out, again):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_physical_wrapper():
    base = model()
    s = PhysicalVP(base, 8.0)
    x = torch.randn(2, 5, 3)
    t = base.local_times(0.1, batch=2)
    torch.testing.assert_close(s._predict_x0(x * 8, t), base._predict_x0(x, t) * 8)


def test_latest_history_is_carried_and_outputs_cannot_modify_it():
    s = model()
    inputs = []

    class RecordingFilter(RollingFilter):
        def cycle(self, x, observations):
            inputs.append(x.clone())
            return x + 10

    initial = torch.arange(30.0).reshape(2, 5, 3)
    filt = RecordingFilter(s, steps=1)
    torch.manual_seed(19)
    iterator = filt.run(initial, {}, 2, 4)
    _, committed = next(iterator)
    committed.zero_()
    next(iterator)

    torch.manual_seed(19)
    revised = initial + 10
    expected = torch.cat(
        (revised[:, 1:], s.randn(2, 1, 3, device=initial.device, dtype=initial.dtype)),
        dim=1,
    )
    times = s.local_times(1 / 3, batch=2)
    expected[:, :2] = forward_noise(s, expected[:, :2], times[:, :2])
    torch.testing.assert_close(inputs[1], expected, rtol=0, atol=0)


def test_multiple_refinement_passes_use_incremental_renoising():
    s = model()
    initial = torch.randn(2, 5, 3)
    start = s.local_times(1 / 3, batch=2)
    end = s.local_times(0.0, batch=2)
    torch.manual_seed(23)
    first = s.predictor_step(initial, start, end)
    restart = renoise(s, first, end, start)
    expected = s.predictor_step(restart, start, end)
    rng = torch.get_rng_state()
    torch.manual_seed(23)
    actual = RollingFilter(s, steps=1, passes=2).cycle(initial, {})
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.equal(rng, torch.get_rng_state())


def test_metrics():
    x = torch.tensor([[[0.0], [2.0]]])
    truth = torch.ones(1, 1)
    assert fair_crps(x, truth).item() == 0
    assert fair_crps(x[:, :1], truth).item() == 1
    assert rmse(x, truth).item() == 0
    assert compute_energy_score(x.permute(1, 0, 2), truth)["es_mean"] == 0.5
    assert spread_skill_ratio(x, torch.zeros_like(truth)).item() == pytest.approx(
        math.sqrt(3)
    )

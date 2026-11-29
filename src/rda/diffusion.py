"""VP coefficients and editable-prefix schedules, with no model architecture."""

import math
import torch
from torch import nn


def forward_noise(sde, clean, times):
    return sde.mu(times).unsqueeze(-1) * clean + sde.sigma(times).unsqueeze(
        -1
    ) * torch.randn_like(clean)


def renoise(sde, x, times_from, times_to):
    """Forward VP transition: add only the incremental variance."""
    if torch.any(times_to < times_from - 1e-7):
        raise ValueError("Re-noising cannot decrease local diffusion times")
    if torch.equal(times_from, times_to):
        return x
    r = sde.mu(times_to).unsqueeze(-1) / sde.mu(times_from).unsqueeze(-1).clamp_min(
        1e-6
    )
    variance = (
        sde.sigma(times_to).unsqueeze(-1).square()
        - r.square() * sde.sigma(times_from).unsqueeze(-1).square()
    )
    return r * x + variance.clamp_min(0).sqrt() * torch.randn_like(x)


class _Prediction:
    def predictor_step(self, x, t_w, t_w_next, eps_delta=None):
        mu_t = self.mu(t_w).unsqueeze(-1)
        mu_next = self.mu(t_w_next).unsqueeze(-1)
        sigma_t = self.sigma(t_w).unsqueeze(-1)
        sigma_next = self.sigma(t_w_next).unsqueeze(-1)
        r = mu_next / mu_t.clamp_min(1e-6)
        coeff = sigma_next - r * sigma_t
        if self.objective == "x0":
            x0 = self._predict_x0(x, t_w)
            ratio = sigma_next / sigma_t.clamp_min(1e-6)
            out = ratio * x + (mu_next - ratio * mu_t) * x0
        else:
            out = r * x + coeff * self._predict_eps(x, t_w)
        if eps_delta is not None:
            out = out + coeff * eps_delta
        return out


class RollingVP(_Prediction, nn.Module):
    """Model interface: model(x[B,L,D], local_times[B,L]) -> [B,L,D].

    beta is the initialization-profile probability during training, not an
    inference-time switching probability. All history slots remain editable.
    sigma(0)=eta (not zero), preserving the trained VP parameterization.
    """

    def __init__(
        self, eps, shape, commit_index, beta=0.5, objective="eps", alpha="cos", eta=1e-3
    ):
        super().__init__()
        self.eps, self.shape = eps, torch.Size(shape)
        self.commit_index, self.beta = int(commit_index), float(beta)
        self.objective, self.alpha_kind, self.eta = objective, alpha, float(eta)
        if len(self.shape) != 2 or not 0 <= self.commit_index < self.shape[0]:
            raise ValueError(
                "Expected shape (window, features) and a valid commit index"
            )
        if (
            not 0 <= beta <= 1
            or objective not in ("eps", "x0")
            or alpha not in ("cos", "lin", "exp")
        ):
            raise ValueError("Invalid training mixture, objective, or VP coefficients")
        if not 0 < eta < 1:
            raise ValueError("eta must lie in (0,1)")
        self.register_buffer("device", torch.empty(()))

    def mu(self, t):
        if self.alpha_kind == "cos":
            return torch.cos(math.acos(math.sqrt(self.eta)) * t) ** 2
        if self.alpha_kind == "lin":
            return 1 - (1 - self.eta) * t
        return torch.exp(math.log(self.eta) * t**2)

    def sigma(self, t):
        return (1 - self.mu(t) ** 2 + self.eta**2).sqrt()

    def _t_init(self, t, window):
        w = torch.arange(window, device=t.device, dtype=t.dtype)
        return (w[None, :] / window + t[:, None]).clamp(0, 1)

    def _t_roll(self, t, window):
        w = torch.arange(window, device=t.device, dtype=t.dtype)
        c = self.commit_index
        out = t[:, None].expand(-1, window).clone()
        out[:, c + 1 :] = t[:, None] + (w[None, c + 1 :] - c) / float(window - c)
        return out.clamp(0, 1)

    def local_times(self, t, mode="roll", batch=None, dtype=None, device=None):
        dtype = dtype or self.device.dtype
        device = device or self.device.device
        t = torch.as_tensor(t, dtype=dtype, device=device)
        if t.ndim == 0:
            if batch is None:
                raise ValueError("Scalar time requires batch")
            t = t.expand(batch)
        if t.ndim != 1:
            raise ValueError("Time must be scalar or a batch vector")
        if mode not in ("roll", "init"):
            raise ValueError(mode)
        return (self._t_roll if mode == "roll" else self._t_init)(t, self.shape[0])

    def training_times(self, x):
        b, w, _ = x.shape
        t = torch.rand(b, device=x.device, dtype=x.dtype)
        # Keep this draw even for beta=0/1: it is part of checkpoint RNG parity.
        use_init = torch.rand(b, device=x.device) < self.beta
        return torch.where(use_init[:, None], self._t_init(t, w), self._t_roll(t, w))

    def loss(self, x):
        t = self.training_times(x)
        eps = torch.randn_like(x)
        noisy = self.mu(t).unsqueeze(-1) * x + self.sigma(t).unsqueeze(-1) * eps
        pred = self.eps(noisy, t)
        return (pred - (eps if self.objective == "eps" else x)).square().mean()

    def _predict_eps(self, x, t_w):
        pred = self.eps(x, t_w)
        if self.objective == "eps":
            return pred
        return (x - self.mu(t_w).unsqueeze(-1) * pred) / self.sigma(t_w).unsqueeze(
            -1
        ).clamp_min(1e-6)

    def _predict_x0(self, x, t_w):
        pred = self.eps(x, t_w)
        if self.objective == "x0":
            return pred
        return (x - self.sigma(t_w).unsqueeze(-1) * pred) / self.mu(t_w).unsqueeze(
            -1
        ).clamp_min(1e-6)

    def randn(self, *shape, device, dtype):
        return torch.randn(*shape, device=device, dtype=dtype)


class PhysicalVP(_Prediction, nn.Module):
    """Scalar change of units; the denoiser still consumes normalized states."""

    def __init__(self, base, scale):
        super().__init__()
        self.base = base
        self.shape, self.commit_index = base.shape, base.commit_index
        self.objective = base.objective
        self.register_buffer(
            "_physical_scale", torch.tensor(float(scale), dtype=torch.float32)
        )
        self.register_buffer("device", torch.empty(()))

    def _scale_like(self, x):
        return self._physical_scale.to(x)

    def mu(self, t):
        return self.base.mu(t)

    def sigma(self, t):
        return self._scale_like(t) * self.base.sigma(t)

    def local_times(self, *args, **kwargs):
        return self.base.local_times(*args, **kwargs)

    def randn(self, *shape, device, dtype):
        scale = self._scale_like(torch.empty((), device=device, dtype=dtype))
        return scale * torch.randn(*shape, device=device, dtype=dtype)

    def _predict_eps(self, x, t_w):
        return self.base._predict_eps(x / self._scale_like(x), t_w)

    def _predict_x0(self, x, t_w):
        if self.objective == "x0":
            return self._scale_like(x) * self.base._predict_x0(
                x / self._scale_like(x), t_w
            )
        return (
            x - self.sigma(t_w).unsqueeze(-1) * self._predict_eps(x, t_w)
        ) / self.mu(t_w).unsqueeze(-1).clamp_min(1e-6)

"""Variance-preserving rolling diffusion with editable history frames."""

import math
import torch
from torch import nn


class RollingVP(nn.Module):
    """Rolling diffusion over windows of L frames, x: [batch, L, D].

    Frames 0..H-1 are history, frame H is the current frame and the remaining
    W = L - H - 1 frames are the future. Each frame has its own diffusion time.

    denoiser(x, t) predicts the noise in x: [batch, L, D] at times t: [batch, L],
    in normalized units. `scale` is the size of one normalized unit in the units
    the filter runs in; keep it at 1 for training.
    """

    def __init__(self, denoiser, window, history, beta=0.0, eta=1e-3, scale=1.0):
        super().__init__()
        self.denoiser = denoiser
        self.window, self.history = window, history
        self.beta, self.eta, self.scale = beta, eta, scale

    def mu(self, t):
        return torch.cos(math.acos(math.sqrt(self.eta)) * t) ** 2

    def sigma(self, t):
        return self.scale * (1 - self.mu(t) ** 2 + self.eta**2).sqrt()

    def rolling_times(self, t):
        """History and current frames are at time t; the k-th future frame is at
        t + k/(W+1). Input [batch], output [batch, L]."""
        frame = torch.arange(self.window, device=t.device, dtype=t.dtype)
        ahead = (frame - self.history).clamp(min=0) / (self.window - self.history)
        return (t[:, None] + ahead).clamp(0, 1)

    def init_times(self, t):
        """Staircase over the whole window, frame j at t + j/L."""
        frame = torch.arange(self.window, device=t.device, dtype=t.dtype)
        return (frame / self.window + t[:, None]).clamp(0, 1)

    def loss(self, x):
        """Denoising loss on clean windows. Each window uses the staircase
        profile with probability beta and the rolling profile otherwise."""
        t = torch.rand(len(x), device=x.device, dtype=x.dtype)
        staircase = torch.rand(len(x), device=x.device) < self.beta
        t = torch.where(staircase[:, None], self.init_times(t), self.rolling_times(t))
        noise = torch.randn_like(x)
        noisy = self.mu(t)[..., None] * x + self.sigma(t)[..., None] * noise
        return (self.denoiser(noisy, t) - noise).square().mean()

    def predict_noise(self, x, t):
        return self.denoiser(x / self.scale, t)

    def predict_clean(self, x, t):
        noise = self.predict_noise(x, t)
        return (x - self.sigma(t)[..., None] * noise) / self.mu(t)[..., None]

    def noise(self, x, t):
        """Noise clean frames x to times t."""
        return self.mu(t)[..., None] * x + self.sigma(t)[..., None] * torch.randn_like(x)

    def renoise(self, x, t, t_next):
        """Noise frames already at times t further, to times t_next >= t."""
        ratio = self.mu(t_next)[..., None] / self.mu(t)[..., None]
        variance = (
            self.sigma(t_next)[..., None].square()
            - ratio.square() * self.sigma(t)[..., None].square()
        )
        return ratio * x + variance.clamp_min(0).sqrt() * torch.randn_like(x)

    def step(self, x, t, t_next, correction=None):
        """Deterministic denoising step from times t to t_next. `correction` is
        added to the predicted noise (guidance)."""
        ratio = self.mu(t_next)[..., None] / self.mu(t)[..., None]
        coeff = self.sigma(t_next)[..., None] - ratio * self.sigma(t)[..., None]
        x_next = ratio * x + coeff * self.predict_noise(x, t)
        if correction is not None:
            x_next = x_next + coeff * correction
        return x_next

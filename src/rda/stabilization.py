"""Stabilize epsilon corrections before guidance-strength multiplication."""

from dataclasses import dataclass
import torch


def clip_rms(correction, threshold):
    if threshold <= 0:
        return correction
    rms = correction.square().mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-12)
    return correction * (float(threshold) / rms).clamp(max=1.0)


def spatial_lowpass(correction, fraction, spatial_shape):
    """Hard radial cutoff, fraction of maximum rfft2 radial frequency.

    Applied independently to each particle, frame, and channel. A fraction
    <=0 disables filtering; fraction=1 retains all modes through an FFT roundtrip.
    """
    if fraction <= 0:
        return correction
    b, l, _ = correction.shape
    channels, height, width = spatial_shape
    z = correction.reshape(b, l, channels, height, width)
    fy = torch.fft.fftfreq(height, device=z.device, dtype=z.dtype)
    fx = torch.fft.rfftfreq(width, device=z.device, dtype=z.dtype)
    radius = torch.sqrt(fy[:, None].square() + fx[None, :].square())
    mask = radius <= float(fraction) * radius.max()
    return torch.fft.irfft2(
        torch.fft.rfft2(z, dim=(-2, -1)) * mask, s=(height, width), dim=(-2, -1)
    ).reshape_as(correction)


@dataclass(frozen=True)
class LowpassSchedule:
    mode: str = "constant"
    fraction: float = 0.0
    start: float = 0.35
    end: float = 0.35
    warmup_frac: float = 0.0
    alpha: float = 1.0

    def __call__(self, step, steps):
        if self.mode == "constant":
            return self.fraction
        if self.mode != "linear":
            raise ValueError(self.mode)
        progress = float(step + 1) / float(steps)
        warmup = min(max(float(self.warmup_frac), 0.0), 0.999)
        ramp = min(max((progress - warmup) / max(1.0 - warmup, 1e-6), 0.0), 1.0)
        ramp = ramp ** max(float(self.alpha), 1e-6)
        return float(self.start) + (float(self.end) - float(self.start)) * ramp

"""Sequential filtering with a rolling diffusion prior."""

import torch
from .guidance import clip_rms


class RollingFilter:
    """At every time step: shift the window by one frame, re-noise the history,
    then denoise the window under observation guidance and output the current frame.

    guidance(sde, x, t, observations) returns a correction to the predicted
    noise, where observations maps window slots to observed values.
    lowpass(correction, progress), if given, filters the correction; progress
    goes from 1/steps to 1 over the denoising steps.
    """

    def __init__(
        self,
        sde,
        steps,
        guidance,
        guidance_scale=1.0,
        guidance_clip=0.0,
        passes=1,
        lowpass=None,
    ):
        self.sde, self.steps, self.passes = sde, steps, passes
        self.guidance, self.lowpass = guidance, lowpass
        self.guidance_scale, self.guidance_clip = guidance_scale, guidance_clip
        # Noise level at which the current frame enters the window.
        self.t_start = 1.0 / (sde.window - sde.history)

    def times(self, x, t):
        """Per-frame times [batch, L] of the rolling profile at time t."""
        t = torch.full((len(x),), t, device=x.device, dtype=x.dtype)
        return self.sde.rolling_times(t)

    def advance(self, x):
        """Drop the oldest frame, append a pure-noise frame and noise the
        (clean) history back to t_start."""
        fresh = self.sde.scale * torch.randn(
            len(x), 1, x.shape[2], device=x.device, dtype=x.dtype
        )
        x = torch.cat((x[:, 1:], fresh), dim=1)
        h = self.sde.history
        x[:, :h] = self.sde.noise(x[:, :h], self.times(x, self.t_start)[:, :h])
        return x

    def denoise(self, x, observations):
        """Denoise a window from t_start to 0, `passes` times."""
        sde, dt = self.sde, self.t_start / self.steps
        for k in range(self.passes):
            if k > 0:
                x = sde.renoise(x, t_next, self.times(x, self.t_start))
            for step in range(self.steps):
                now = self.t_start - step * dt
                t, t_next = self.times(x, now), self.times(x, max(0.0, now - dt))
                correction = None
                if observations:
                    correction = self.guidance(sde, x, t, observations)
                    if self.lowpass is not None:
                        correction = self.lowpass(correction, (step + 1) / self.steps)
                    correction = self.guidance_scale * clip_rms(
                        correction, self.guidance_clip
                    )
                with torch.no_grad():
                    x = sde.step(x, t, t_next, correction)
        return x

    def run(self, x, observations, start, length):
        """Yield (n, ensemble of frame n) for n = start, ..., length - 1.

        x is a window at t_start whose current frame is time `start`.
        observations maps times to observed values; the analysis at time n uses
        only y_{n-H}, ..., y_n.
        """
        h = self.sde.history
        for n in range(start, length):
            if n > start:
                x = self.advance(x)
            x = self.denoise(
                x,
                {
                    slot: observations[n - h + slot]
                    for slot in range(h + 1)
                    if n - h + slot in observations
                },
            )
            yield n, x[:, h].clone()

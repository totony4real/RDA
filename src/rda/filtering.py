"""One rolling engine; startup distributions belong to experiment adapters."""

import torch
from .diffusion import forward_noise, renoise
from .stabilization import clip_rms, spatial_lowpass, LowpassSchedule


def causal_observations(observations, current_time, history):
    """Map absolute observation times to local slots; never access future y."""
    start = current_time - history
    return {
        n - start: observations[n]
        for n in range(max(0, start), current_time + 1)
        if n in observations
    }


class RollingFilter:
    def __init__(
        self,
        sde,
        steps,
        guidance=None,
        guidance_scale=1.0,
        guidance_clip=0.0,
        lowpass=None,
        spatial_shape=None,
        passes=1,
    ):
        if steps < 1 or passes < 1:
            raise ValueError("steps and passes must be positive")
        self.sde, self.steps, self.passes = sde, int(steps), int(passes)
        self.guidance, self.guidance_scale, self.guidance_clip = (
            guidance,
            guidance_scale,
            guidance_clip,
        )
        self.lowpass, self.spatial_shape = lowpass or LowpassSchedule(), spatial_shape

    def _times(self, x, t):
        return self.sde.local_times(t, batch=x.shape[0], dtype=x.dtype, device=x.device)

    def cycle(self, x, observations):
        sde = self.sde
        t_start = 1.0 / float(sde.shape[0] - sde.commit_index)
        dt = t_start / self.steps
        for repeat in range(self.passes):
            if repeat:
                x = renoise(sde, x, t_next, self._times(x, t_start))
            for step in range(self.steps):
                now = t_start - step * dt
                t = self._times(x, now)
                t_next = self._times(x, max(0.0, now - dt))
                delta = None
                if (
                    observations
                    and self.guidance is not None
                    and self.guidance_scale != 0
                ):
                    with torch.enable_grad():
                        corr = self.guidance(sde, x, t, observations)
                    if corr is not None:
                        fraction = self.lowpass(step, self.steps)
                        if fraction > 0:
                            if self.spatial_shape is None:
                                raise ValueError(
                                    "Spatial low-pass requires (channels,height,width)"
                                )
                            corr = spatial_lowpass(corr, fraction, self.spatial_shape)
                        delta = float(self.guidance_scale) * clip_rms(
                            corr, self.guidance_clip
                        )
                with torch.no_grad():
                    x = sde.predictor_step(x, t, t_next, eps_delta=delta).detach()
                if not torch.isfinite(x).all():
                    raise FloatingPointError(
                        f"Non-finite rolling state at pass {repeat}, step {step}"
                    )
        return x

    def run(
        self,
        initial_window,
        observations,
        first_time,
        length,
        shift_first=False,
        callback=None,
    ):
        """Yield (physical_time, committed[B,D]) after each causal analysis.

        initial_window is already noised by the adapter. shift_first preserves
        endpoint-initialized L63 startup; SQG starts directly at restart noise.
        callback receives clones, so it cannot alter history or committed output.
        """
        x = initial_window.clone()
        c = self.sde.commit_index
        if first_time < c or length <= first_time:
            raise ValueError("Invalid analysis interval")
        t_start = 1.0 / float(self.sde.shape[0] - c)
        for n in range(first_time, length):
            if n != first_time or shift_first:
                x = torch.cat(
                    (
                        x[:, 1:],
                        self.sde.randn(
                            x.shape[0], 1, x.shape[2], device=x.device, dtype=x.dtype
                        ),
                    ),
                    dim=1,
                )
                if c:
                    x[:, :c] = forward_noise(
                        self.sde, x[:, :c], self._times(x, t_start)[:, :c]
                    )
            local = causal_observations(observations, n, c)
            x = self.cycle(x, local)
            committed = x[:, c].detach().clone()
            if callback is not None:
                callback(n, x.detach().clone())
            yield n, committed

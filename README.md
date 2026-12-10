# RDA: Rolling Diffusion Data Assimilation

Code for *Sequential Data Assimilation using Rolling Diffusion Models with
Editable History*.

RDA is a sequential filter built on a rolling diffusion prior. The prior
denoises a window of consecutive states: a few history frames, the current
frame, and a few progressively noisier future frames. Each time an observation
arrives, the window is shifted by one frame, the history is re-noised, and the
whole window is denoised again under guidance from the recent observations.
The current frame is output as the filtering ensemble, and the history stays
editable so that later observations can still correct it.

## Experiments

This branch holds the `rda` package. The code for each experiment in the paper
is on its own branch:

| Experiment | Branch |
| --- | --- |
| Lorenz-63 with squared observations | [`lorenz63`](https://github.com/totony4real/RDA/tree/lorenz63) |
| Surface quasi-geostrophic turbulence | [`sqg`](https://github.com/totony4real/RDA/tree/sqg) |
| ERA5 global reanalysis | [`era5`](https://github.com/totony4real/RDA/tree/era5) |

## Installation

```bash
uv add git+https://github.com/totony4real/RDA
```

or `pip install git+https://github.com/totony4real/RDA.git`.

## Package

| File | Contents |
| --- | --- |
| `diffusion.py` | `RollingVP`: noise schedule, per-frame times, training loss and denoising step |
| `filtering.py` | `RollingFilter`: the shift, re-noise and denoise loop |
| `guidance.py` | `mmps` guidance, with clipping and spatial low-pass of the correction |
| `metrics.py` | RMSE, CRPS, energy score and sliced energy distance |

## Example

A window of five frames (two history, one current, two future) of a scalar
state with a standard-normal prior, observed directly at every step:

```python
import math
import torch
from rda import RollingVP, RollingFilter, mmps


class Denoiser(torch.nn.Module):
    """Exact noise prediction when every frame is standard normal."""

    def forward(self, x, t):
        mu = torch.cos(math.acos(math.sqrt(1e-3)) * t)[..., None] ** 2
        var = 1 - mu**2 + 1e-6
        return var.sqrt() * x / (mu**2 + var)


def guidance(sde, x, t, observations):
    slots = sorted(observations)
    y = torch.stack([observations[s] for s in slots]).expand(len(x), -1)
    observe = lambda clean: clean[:, slots, 0]
    jvp = lambda clean, v: v[:, slots, 0]
    return mmps(sde, x, t, observe, y, 0.1, jvp, solver="dense")


sde = RollingVP(Denoiser(), window=5, history=2)
filt = RollingFilter(sde, steps=5, guidance=guidance)

clean = torch.zeros(8, 5, 1)  # 8 members
x = sde.noise(clean, filt.times(clean, filt.t_start))
observations = {n: torch.tensor(0.1 * n) for n in range(10)}
for n, ensemble in filt.run(x, observations, start=2, length=10):
    print(n, ensemble.mean().item(), ensemble.std().item())
```

## Acknowledgements

The diffusion schedule and denoising step follow
[SDA](https://github.com/francois-rozet/sda), and the GMRES solver is adapted
from [FlowDAS](https://github.com/umjiayx/FlowDAS).

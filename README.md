# Rolling Diffusion Data Assimilation (RDA)

**Sequential Data Assimilation using Rolling Diffusion Models with Editable History** · ICLR 2027

Weibin Chen\*, Taos Transue\*, Bohan Chen, Hong Zhang, Bao Wang, So Takao<br>
\* Equal contribution

[🤗 Hugging Face checkpoints](https://huggingface.co/Rolling-DA/RDA/tree/main)

RDA uses a rolling diffusion model to estimate the state of a dynamical
system from partial, noisy observations. The model forecasts several steps
ahead by denoising a window of consecutive states in parallel. Each new
frame enters the window as noise and is progressively refined as it moves
towards the present.

RDA keeps the recent history editable by re-noising past frames at each
assimilation step. Past and current observations then guide the denoising
of the entire window, so the model can revise the recent trajectory as it
estimates the current state.

![RDA reconstructs a turbulent flow under three observation operators. The close-up pairs each observation with its frame as the window advances.](assets/rolling-sqg.gif)

*Surface quasi-geostrophic (SQG) turbulence. The Sparse, Multimodal and
Saturating columns each show observations (top) and one RDA ensemble
member (bottom).*

## Experiments

Each experiment has its own branch with model definitions, training and
evaluation scripts, and configuration files. For a compact example of RDA
in practice, see the [Lorenz-63 evaluation script](https://github.com/totony4real/RDA/blob/lorenz63/evaluate.py).

| Experiment | Observations | Model |
| --- | --- | --- |
| [Lorenz-63](https://github.com/totony4real/RDA/tree/lorenz63) | Squared first coordinate observed every step or every sixth step | Residual MLP |
| [Surface quasi-geostrophic turbulence (SQG)](https://github.com/totony4real/RDA/tree/sqg) | Sparse, Multimodal and Saturating | U-Net |
| [ERA5 global reanalysis](https://github.com/totony4real/RDA/tree/era5) | Simulated station and satellite observations | Latent diffusion transformer |

## Installation

Lorenz-63 and SQG use the `rda` package on this branch (Python ≥ 3.10,
PyTorch ≥ 2.5). ERA5 has its own [setup instructions](https://github.com/totony4real/RDA/tree/era5#setup).

With `uv`

```bash
uv add git+https://github.com/totony4real/RDA
```

With `pip`

```bash
pip install git+https://github.com/totony4real/RDA.git
```

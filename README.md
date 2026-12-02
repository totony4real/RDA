# RDA: surface quasi-geostrophic turbulence

RDA on a two-layer SQG system (two channels on a 64 x 64 grid, 3-hourly
states) under three observation settings:

| Setting | Operator | Observed grid points | Noise std |
| --- | --- | --- | --- |
| `sparse` | `x` | 5% | 1 |
| `multimodal` | `(x/7)^2` | 25% | 1 |
| `saturating` | `arctan(x)` | 25% | 0.01 |

The prior is a U-Net over windows of 9 states: 4 history, 1 current and 4
future. The `rda` package itself is on the
[`main`](https://github.com/totony4real/RDA) branch.

## Setup

```bash
git clone -b sqg https://github.com/totony4real/RDA.git
cd RDA
uv sync
```

Download the data and trained prior from Hugging Face (**link to be added**) so
that you have:

| Path | Contents |
| --- | --- |
| `data/train.h5`, `data/valid.h5` | normalized trajectories |
| `data/{sparse,multimodal,saturating}.npz` | observations of validation trajectories 3 to 12 |
| `checkpoint/config.json`, `checkpoint/state.pth` | trained prior |

## Evaluate

```bash
uv run evaluate.py --config configs/multimodal.json --checkpoint checkpoint \
  --data data/valid.h5 --observations data/multimodal.npz --output outputs/multimodal
```

and likewise for `sparse` and `saturating`. Each run filters validation
trajectories 3 to 12, which are held out from training and checkpoint
selection, with 20 members over 100 steps. It reports RMSE and CRPS in
physical units over the last 20 steps. A single trajectory takes about five
minutes on one GPU; add `--trajectories 6` to run only one.

## Train

```bash
uv run train.py --train-h5 data/train.h5 --valid-h5 data/valid.h5 --output checkpoint
```

## Data

`prepare_data.py normalize` divides raw SQG fields by the training standard
deviation, and

```bash
uv run prepare_data.py observations --data data/valid.h5 \
  --config configs/multimodal.json --output data/multimodal.npz
```

regenerates the released observations.

## Plot

```bash
uv run plot.py outputs/multimodal/traj_6.pt --output outputs/multimodal/figures
```

## Acknowledgements

The U-Net is adapted from
[denoising-diffusion-pytorch](https://github.com/lucidrains/denoising-diffusion-pytorch)
via [FlowDAS](https://github.com/umjiayx/FlowDAS), and the training loop follows
[SDA](https://github.com/francois-rozet/sda).

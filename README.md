# RDA: Lorenz-63

RDA on the stochastic Lorenz-63 system observed through `y = x_1^2 + noise`,
either at every step (`high`) or at every sixth step (`low`). The prior is a
residual MLP over windows of 22 states: 14 history, 1 current and 7 future.

The `rda` package itself is on the
[`main`](https://github.com/totony4real/RDA) branch.

## Setup

```bash
git clone -b lorenz63 https://github.com/totony4real/RDA.git
cd RDA
uv sync
```

Download the data and trained prior from Hugging Face (**link to be added**) so
that you have:

| Path | Contents |
| --- | --- |
| `data/{train,valid,test}.h5` | normalized trajectories |
| `data/observations.h5` | observations of the test trajectories |
| `data/pf_high.h5`, `data/pf_low.h5` | quantiles of a bootstrap particle filter with 10^5 particles, the reference for SED |
| `checkpoint/config.json`, `checkpoint/state_best.pth` | trained prior |

## Evaluate

```bash
uv run evaluate.py --config configs/low.json --checkpoint checkpoint \
  --test-h5 data/test.h5 --observations data/observations.h5 \
  --pf-reference data/pf_low.h5 --output outputs/low
```

Use `configs/high.json` and `data/pf_high.h5` for the high-frequency setting.
Each run filters test trajectories 1 to 9 with 512 members over 1000 steps and
reports the sliced energy distance (SED) to the particle filter and the energy
score (ES), both after discarding the first 100 steps. Add `--samples 1` to run
a single trajectory.

In the configs, `steps` is the number of denoising steps per assimilation
step and `passes` the number of renoise/denoise cycles.

## Train

```bash
uv run train.py --train-h5 data/train.h5 --valid-h5 data/valid.h5 --output checkpoint
```

For a different history length, change `window` and `commit_index` (the number
of history frames) in `configs/train.json`.

## Data

To generate new trajectories and observations:

```bash
uv run prepare_data.py trajectories --output data
uv run prepare_data.py observations --data data/test.h5 --output data/observations.h5
```

## Plot

```bash
uv run plot.py outputs/low/sample_1.pt --output outputs/low/posterior.pdf
```

## Acknowledgements

The denoiser architecture, the Lorenz-63 setup and the training loop follow
[SDA](https://github.com/francois-rozet/sda).

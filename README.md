# RDA: Lorenz-63

Train and evaluate RDA on Lorenz-63 with squared observations, using an MLP
prior and a 22-frame rolling window. Configurations are provided for observations
at every step (`high`) and every six steps (`low`).

## Install

Use Python 3.11 and PyTorch 2.5.1. After installing PyTorch:

```bash
git clone https://github.com/totony4real/RDA.git
cd RDA
git switch lorenz63
python scripts/install_core.py --no-deps
python -m pip install -e '.[plot]'
```

## Data and checkpoint

The commands below use these paths:

- `checkpoint/config.json` and `checkpoint/state_best.pth`: trained prior.
- `data/{train,valid,test}.h5`: normalized trajectories.
- `observations/obs_sqobs_phys17_seed0_L1000.h5`: saved observations.
- `references-data/{pf_high,pf_low}.h5`: BPF reference quantiles for SED.

File details are listed in [references/artifacts.json](references/artifacts.json).

## Evaluate

```bash
python -m rda_l63.evaluate --config configs/high.json \
  --checkpoint checkpoint --test-h5 data/test.h5 \
  --observations observations/obs_sqobs_phys17_seed0_L1000.h5 \
  --pf-reference references-data/pf_high.h5 --output outputs/high

python -m rda_l63.evaluate --config configs/low.json \
  --checkpoint checkpoint --test-h5 data/test.h5 \
  --observations observations/obs_sqobs_phys17_seed0_L1000.h5 \
  --pf-reference references-data/pf_low.h5 --output outputs/low
```

Both commands evaluate nine trajectories with 512 members and 1000 steps,
reporting SED and ES after discarding the first 100 steps. Predictions and metrics
are saved under `outputs/`. Add `--samples 1` to evaluate just the first trajectory.

## Train

```bash
python -m rda_l63.train --config configs/training.json \
  --train-h5 data/train.h5 --valid-h5 data/valid.h5 --output checkpoints/new
```

## Plot

```bash
python -m rda_l63.plot outputs/high/sample_1.pt --output outputs/high/posterior.pdf
```

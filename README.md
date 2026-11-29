# RDA: Surface Quasigeostrophic System

Train and evaluate RDA on two-channel, 64 x 64 SQG fields, using a U-Net prior
and a nine-frame rolling window. Configurations cover sparse, multimodal and
saturating observations.

## Install

Use Python 3.11 and PyTorch 2.5.1. After installing PyTorch:

```bash
git clone https://github.com/totony4real/RDA.git
cd RDA
git switch sqg
python scripts/install_core.py --no-deps
python -m pip install -e '.[plot]'
```

## Data and checkpoint

The commands below use these paths:

- `checkpoint/config.json` and `checkpoint/state.pth`: trained prior.
- `data/train.h5` and `data/valid.h5`: normalized SQG trajectories.
- `observations/{sparse,multimodal,saturating}.npz`: saved observations.

File details are listed in [references/artifacts.json](references/artifacts.json).

## Evaluate

```bash
python -m rda_sqg.evaluate --checkpoint checkpoint --data data/valid.h5 \
  --config configs/sparse.json --observations observations/sparse.npz \
  --output outputs/sparse
python -m rda_sqg.evaluate --checkpoint checkpoint --data data/valid.h5 \
  --config configs/multimodal.json --observations observations/multimodal.npz \
  --output outputs/multimodal
python -m rda_sqg.evaluate --checkpoint checkpoint --data data/valid.h5 \
  --config configs/saturating.json --observations observations/saturating.npz \
  --output outputs/saturating
```

Each case evaluates trajectories 3-12 with 20 members over 100 frames, reporting
physical-unit RMSE and CRPS over the final 20 frames. Predictions and metrics are
saved under `outputs/`. Add `--trajectories 6` to evaluate a single trajectory.

## Train

```bash
python -m rda_sqg.train --config configs/training.json \
  --train-h5 data/train.h5 --valid-h5 data/valid.h5 --output checkpoints/new
```

## Plot

```bash
python -m rda_sqg.plot outputs/multimodal/traj_6.pt --output-dir outputs/multimodal/figures
```

Plots include the truth, ensemble mean, individual member, spread, metric traces
and power spectra.

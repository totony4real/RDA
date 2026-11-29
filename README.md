# RDA: Lorenz 63

This branch releases RDA training and evaluation only, not all paper baselines
or ablations. Numerical operations live in the `main` branch's `rda` package;
`core-ref.txt` pins the tested commit. This branch contains no copied RDA core.

## Install

Use a full clone, Python 3.11, and PyTorch 2.5.1 (CUDA 12.4 for the validated
GPU environment). Install PyTorch first, then from this branch:

```bash
python scripts/install_core.py --no-deps
python -m pip install -e '.[plot]'
```

`requirements-tested.txt` records the verification environment. The installer
reads the core from the same Git clone; it works before a public remote exists.

## Required artifacts

Obtain the author-provided L63 artifact bundle and place the following files
where convenient; every path is a command-line argument, not a source edit:

- `checkpoint/config.json` and `checkpoint/state_best.pth` (H=14, L=22).
- `data/train.h5`, `valid.h5`, `test.h5`: normalized `[trajectory,time,3]`.
- `observations/obs_sqobs_phys17_seed0_L1000.h5`: high-frequency `hi` observations.
- BPF marginal-quantile references for high and low frequency.

See `references/checkpoint.json` and `references/artifacts.json` for sizes and
SHA-256 identifiers. Public hosting and redistribution are pending author
approval; this candidate does not claim nonexistent download links.

## Evaluate the paper settings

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

Both evaluate trajectories 1-9, J=512, T=1000, discarding the first 100 frames.
Low frequency subsamples the identical high-frequency cache every six steps.
Outputs include per-trajectory physical ensembles, truth, metrics and runtime.
Existing output directories are refused to prevent accidental overwrites.
Use `--samples 1` for a full single-trajectory check. The original evaluator
seeds once before constructing the model, then advances the RNG across the
requested trajectories. Keep sample order 1-9 to reproduce aggregate results;
running sample 6 alone is not equivalent to selecting sample 6 from that run.

Each member starts from N((0,0,25), [[64,50,0],[50,81,0],[0,0,75]]) in physical
units, with no numerical spinup. Its normalized draw is repeated across the
window, noised at the rolling endpoint, then shifted before the first analysis.
The first H+1 output frames are startup values. Dense MMPS uses the configured
gamma and the original numerical jitter; guidance edits the full window.

Reference scores and per-trajectory results are in `references/high.json` and
`references/low.json`. SED uses the supplied BPF marginal quantiles; ES uses
the Euclidean three-coordinate norm and empirical J^2 pair denominator. The
reported across-trajectory SD is the sample SD (ddof=1).
Release verification against the original implementation and archived ensembles
is recorded in [release-validation.json](references/release-validation.json).

## Training and data

```bash
python -m rda_l63.train --config configs/training.json \
  --train-h5 data/train.h5 --valid-h5 data/valid.h5 --output checkpoints/new
python -m rda_l63.prepare_data observations --data data/test.h5 \
  --output observations/new-cache.h5 --seed 0
```

The supplied dataset has 819 training, 102 validation and 103 test trajectories
of 1024 frames. Dynamics use RK4 with dt=0.025, followed by independent Gaussian
process noise with standard deviation sqrt(dt) per coordinate. Dataset
generation uses 1024 numerical spinup transitions; this is distinct from RDA
initialization, which uses none. Normalization mean is (0,0,25), scale (8,9,8.6).

`python -m rda_l63.prepare_data generate --output data/new --seed 0` regenerates
the distribution and split sizes. The original dataset generator did not record
its seed, so use the supplied dataset for paper reproduction. The BPF is a
reference artifact, not a baseline implementation included in this release.

Training uses random windows, the original MLP and AdamW/linear schedule.
Initialization-profile mixture probability beta=0.5 applies only in training.
`--epochs 1 --device cpu --workers 0` supports a training smoke test; it is not
the selected paper checkpoint. No full retraining is necessary for evaluation.

## Plot

```bash
python -m rda_l63.plot outputs/high/sample_1.pt --output outputs/high/posterior.pdf
```

Original-contribution licensing and final citation metadata await author approval.

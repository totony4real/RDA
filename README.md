# RDA: Surface Quasigeostrophic System

RDA-only release: no baseline wrappers, Optuna studies, or ablation runners.
The backbone is local to this branch; `rda` numerical operations are installed
from the identical tested core commit pinned by `core-ref.txt`.

## Install

Use a full Git clone, Python 3.11 and PyTorch 2.5.1. Install the suitable PyTorch
build first (validation used CUDA 12.4), then:

```bash
python scripts/install_core.py --no-deps
python -m pip install -e '.[plot]'
```

The exact tested versions are recorded in `requirements-tested.txt`. Neither
the core nor this branch imports the research checkout or a baseline package.
The U-Net architecture is retained locally with its upstream notices, because
its exact parameter names are needed to load the trained RDA checkpoint.

## Artifacts

Use the author-provided SQG bundle:

- `checkpoint/config.json` and `checkpoint/state.pth`: the strict-validation
  nine-frame RDA prior, not a baseline checkpoint or an older RDA prior.
- `data/train.h5` and `data/valid.h5`: normalized `[N,T,2,64,64]` fields.
- Saved observation `.npz` files for sparse, multimodal and saturating cases.

`references/artifacts.json` and `references/checkpoint.json` give SHA-256 hashes
and file sizes. Public artifact hosting and licensing remain author-approval
gates; no public download URL is currently asserted by this release candidate.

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

Default test trajectories are 3-12, J=20, T=100; report final-20-frame scores.
Add `--trajectories 6` for a full single-trajectory check. Each trajectory is
seeded independently with `42*10000+index`, before model construction.
Outputs save every committed ensemble, observations, truth, metric traces,
selected configuration and runtime. Existing output folders are refused.

Startup independently perturbs the first truth frame by Gaussian noise of
standard deviation 3 in physical units, using the original NumPy/raw-unit
arithmetic. Each guess is repeated across the window and independently noised
at each slot's rolling restart level. First committed physical frame: 4.
This does not use an external numerical forecaster or a baseline checkpoint.

The numerical state is in physical units. Conversion from normalized state is
`2660 * 0.003061224412462883`, stored in a float32 tensor by the SDE wrapper.
Observation operators are x, (x/7)^2 and arctan(x), with noise standard deviations
1, 1 and 0.01, respectively. All cases use causal past/current observations.
GMRES iterations are 5, 5, 8; sparse low-pass uses its original warmup and
exponent, multimodal uses cutoff 0.4, saturating disables low-pass.

RMSE and fair pointwise CRPS are calculated in normalized units and converted
back to physical units, preserving the original reduction order. CRPS uses
2J(J-1), not 2J^2. Across-trajectory SD uses ddof=0. Reference values are in
`references/{sparse,multimodal,saturating}.json`.

Sparse reference predictions were produced on an NVIDIA L4. On the local RTX
5000 Ada verification run, trajectory 6 gives RMSE 2.88843 and CRPS 1.50915,
versus archived 2.91026 and 1.51844 (0.75% and 0.61% differences). The original
reference values are retained, not replaced with the new run. Identical seeds
do not guarantee identical CUDA particles across different GPUs; validation
compares physical metrics as well as numerical traces. No parameters were
changed to compensate for this difference.
The full-trajectory checks are recorded in
[release-validation.json](references/release-validation.json).

## Data preparation and training

The existing three-hourly normalized dataset contains 1598 training and 400
validation trajectories, each with 101 frames. Checkpoint validation excludes
indices 0-12: indices 0-2 are DA validation and 3-12 are held-out DA evaluation.
Raw fields are divided by 2660. Do not normalize the supplied normalized files
again. `prepare_data normalize` accepts already generated raw `[N,T,2,64,64]`
HDF5 data; it does not claim to regenerate the numerical SQG simulation.

```bash
python -m rda_sqg.prepare_data observations --data data/valid.h5 \
  --config configs/sparse.json --output observations/regenerated-sparse.npz
python -m rda_sqg.train --config configs/training.json \
  --train-h5 data/train.h5 --valid-h5 data/valid.h5 --output checkpoints/new
```

Training retains random trajectory-window sampling, batch size 16, 2000 epochs,
AdamW, cosine decay and gradient norm clipping at 1. It uses beta=0 (rolling
profile only) and a normalized VP epsilon objective. The U-Net receives the
mean of the per-frame times. No observation guidance is used during training.
Selection uses validation loss; evaluation requires no retuning or retraining.

## Plot

```bash
python -m rda_sqg.plot outputs/multimodal/traj_6.pt --output-dir outputs/multimodal/figures
```

This produces RDA-only truth/mean/member/spread, RMSE/CRPS traces and spectra.
Final publication requires approval of the repository identity, citation,
original-contribution license, upstream notices and artifact redistribution.

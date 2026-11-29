# Maintaining one numerical implementation

Only `main/src/rda` owns schedules, noising, filtering, guidance, stabilization
and metrics. Experiment branches contain the model, observations and workflow
adapters. Do not merge `main` into an experiment branch: that would put a second
core checkout alongside the pinned installation.

For a numerical change:

1. Change and test the core on `main`.
2. Run the relevant experiment regression checks against the proposed commit.
3. Update both experiment branches' `core-ref.txt` to the same 40-character SHA.
4. Install with `scripts/install_core.py` and test from a fresh clone.

The installer uses `git archive` of that exact commit. It needs a full clone
containing the main branch's objects, not a downloaded branch ZIP or shallow
single-branch clone. PyTorch is installed separately so its CUDA build is not
silently replaced. No editable core installation is required.

Documentation-only commits on `main` do not require a new numerical-core pin.
Both experiment branches continue to use the same validated core snapshot.

The current work uses existing checkpoint weights. Training smoke tests use
small synthetic datasets and are not replacement models for reported results.
Artifact manifests identify data and weights without embedding machine paths.
Keep large artifacts outside Git; update their published locations only after
redistribution and licensing approval.

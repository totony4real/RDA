# Rolling Diffusion Data Assimilation

Private release candidate for `totony4real/RDA`. Public release and the license
for original contributions await author approval. Checkpoint and dataset
download locations will be added after hosting and redistribution approval.

This repository releases RDA, not every baseline or ablation in the paper.
`main` contains the installable, dataset-independent `rda` core. The `lorenz63`
and `sqg` branches contain experiment adapters and depend on a pinned core commit.
There is no ERA5 branch in this release.

## Installation

Use Python 3.11 and PyTorch 2.5.1 for the validated numerical environment.
Install the appropriate PyTorch build first, then:

```bash
python -m pip install -e '.[test]'
python -m pytest
python examples/cpu_filter.py
```

The core depends only on PyTorch. Models, data, plotting and training workflows
live on the experiment branches. See [Numerics](docs/numerics.md),
[Verification](docs/verification.md), and [Release Checklist](docs/release.md).
The branch ownership and core-update process are described in
[Maintenance](docs/maintenance.md).

## Experiments

- [Lorenz-63: training, evaluation and plotting](https://github.com/totony4real/RDA/tree/lorenz63)
- [SQG: training, evaluation and plotting](https://github.com/totony4real/RDA/tree/sqg)

Check out `lorenz63` or `sqg` and follow that branch's README. Its installer
extracts the exact core commit recorded in `core-ref.txt` from this Git repository;
it does not copy or modify core sources. A full clone is required.

Selected paper settings are provided; evaluation does not require tuning.
Large data, checkpoints, predictions, private paths and research Git history are
not included. Artifact manifests identify required files by SHA-256.

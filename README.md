# RDA: Rolling Diffusion Data Assimilation

RDA performs sequential data assimilation with rolling diffusion models.
As observations arrive, it jointly refines the current state and a short window
of recent history to produce a filtering ensemble.

## Experiments

The shared `rda` package lives on `main`. Each experiment branch provides its
model, data preparation, training, evaluation and plotting commands.

| Experiment | Branch |
| --- | --- |
| Lorenz-63 | [lorenz63](https://github.com/totony4real/RDA/tree/lorenz63) |
| Surface quasigeostrophic system | [sqg](https://github.com/totony4real/RDA/tree/sqg) |

Follow the README on the corresponding branch to run an experiment.

## Installation

Use Python 3.11 and PyTorch 2.5.1. After installing PyTorch for your CPU or GPU:

```bash
git clone https://github.com/totony4real/RDA.git
cd RDA
python -m pip install -e '.[test]'
```

Run a small CPU example and the core tests:

```bash
python examples/cpu_filter.py
python -m pytest
```

See the [API guide](docs/api.md) and [numerical conventions](docs/numerics.md)
for details of the shared implementation.

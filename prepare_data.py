"""Generate Lorenz-63 trajectories, or squared observations of existing ones.

    uv run prepare_data.py trajectories --output data
    uv run prepare_data.py observations --data data/test.h5 --output observations.h5
"""

import argparse
from pathlib import Path
import h5py
import numpy as np
import torch
from lorenz import prior, transition, preprocess


def trajectories(output, seed):
    """1024 normalized trajectories of 1024 steps, split into train/valid/test."""
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    x = prior(1024)
    for _ in range(1024):  # spin up onto the attractor
        x = transition(x)
    frames = []
    for _ in range(1024):
        x = transition(x)
        frames.append(x)
    x = preprocess(torch.stack(frames, dim=1)).numpy()
    for name, data in (("train", x[:819]), ("valid", x[819:921]), ("test", x[921:])):
        with h5py.File(output / f"{name}.h5", "x") as f:
            f.create_dataset("x", data=data, dtype=np.float32)


def observations(data, output, seed):
    """y = x_1^2 + noise in normalized units, at every one of the first 1000 steps.
    The low-frequency setting uses every sixth of these."""
    with h5py.File(data) as f:
        x = f["x"][:, :1000]
    y = np.random.RandomState(seed).normal(np.square(x[:, :, :1]), 17 / 64)
    with h5py.File(output, "x") as f:
        f.create_dataset("hi", data=y)


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("mode", choices=("trajectories", "observations"))
    p.add_argument("--data", type=Path, help="trajectories to observe")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if a.mode == "trajectories":
        trajectories(a.output, a.seed)
    else:
        observations(a.data, a.output, a.seed)


if __name__ == "__main__":
    main()

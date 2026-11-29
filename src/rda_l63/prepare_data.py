"""Generate stochastic L63 data, or observations for existing normalized data.

The original dataset generator did not record its seed. Generating new data
reproduces its distribution, not its exact stored trajectories; use the released
data and reference BPF quantiles for paper-metric reproduction.
"""

import argparse
from pathlib import Path
import h5py
import numpy as np
import torch
from .dynamics import prior, transition, preprocess


def generate(output, seed):
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    x = prior(1024)
    for _ in range(1024):
        x = transition(x)
    frames = []
    for _ in range(1024):
        x = transition(x)
        frames.append(x)
    x = preprocess(torch.stack(frames)).transpose(0, 1).numpy()
    for name, data in (("train", x[:819]), ("valid", x[819:921]), ("test", x[921:])):
        with h5py.File(output / f"{name}.h5", "x") as f:
            f.create_dataset("x", data=data, dtype=np.float32)
            f.attrs["generation_seed"] = seed


def observations(data, output, seed):
    with h5py.File(data) as f:
        x = f["x"][:, :1000]
    rng = np.random.RandomState(seed)
    y = rng.normal(np.square(x[:, :, :1]), 17 / 64)
    output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(output, "x") as f:
        f.create_dataset("hi", data=y)
        f.attrs["operator"] = "square_normalized_x0"
        f.attrs["seed"] = seed
        f.attrs["sigma_obs_normalized"] = 17 / 64


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("generate", "observations"))
    p.add_argument("--data", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if a.mode == "generate":
        generate(a.output, a.seed)
    else:
        if a.data is None:
            p.error("observations requires --data")
        observations(a.data, a.output, a.seed)


if __name__ == "__main__":
    main()

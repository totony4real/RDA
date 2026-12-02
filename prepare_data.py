"""Normalize raw SQG trajectories, or generate observations of normalized ones.

    uv run prepare_data.py normalize --data raw.h5 --output data/valid.h5
    uv run prepare_data.py observations --data data/valid.h5 \
        --config configs/sparse.json --output data/sparse.npz
"""

import argparse
import json
from pathlib import Path
import h5py
import numpy as np
import torch
from model import SCALE, SIGMA_TRAIN
from observations import operator


def normalize(source, target):
    with h5py.File(source) as src, h5py.File(target, "x") as dst:
        x = src["x"]  # [N, T, 2, 64, 64]
        out = dst.create_dataset(
            "x", shape=x.shape, dtype=np.float32, chunks=(1, 1, 2, 64, 64), compression="gzip"
        )
        for i in range(len(x)):
            out[i] = x[i].astype(np.float32) / SIGMA_TRAIN


def observations(source, target, config, trajectories):
    """Observe a random subset of grid points (the same for every frame and
    trajectory) through the operator and add Gaussian noise."""
    seed = config["obs_seed"]
    count = round(64 * 64 * config["obs_fraction"])
    mask = np.zeros(64 * 64, dtype=bool)
    mask[np.random.RandomState(seed).choice(64 * 64, size=count, replace=False)] = True
    mask = torch.from_numpy(mask.reshape(64, 64))
    y = []
    with h5py.File(source) as f:
        for index in trajectories:
            truth = torch.from_numpy(f["x"][index, : config["length"]]).float() * SCALE
            generator = torch.Generator().manual_seed(seed * 10000 + index)
            frames = []
            for frame in truth:
                clean = operator(frame[:, mask], config["obs_mode"])
                noise = torch.randn(clean.shape, generator=generator)
                frames.append(clean + config["sigma_obs"] * noise)
            y.append(torch.stack(frames).numpy())
    np.savez_compressed(
        target, traj_indices=np.array(trajectories), obs_mask=mask.numpy(), y_obs=np.stack(y)
    )


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("mode", choices=("normalize", "observations"))
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--config", type=Path, help="observation setting")
    p.add_argument("--trajectories", default="3,4,5,6,7,8,9,10,11,12")
    a = p.parse_args()
    if a.mode == "normalize":
        normalize(a.data, a.output)
    else:
        config = json.loads(a.config.read_text())
        observations(a.data, a.output, config, [int(i) for i in a.trajectories.split(",")])


if __name__ == "__main__":
    main()

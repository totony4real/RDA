"""Normalize raw SQG files or reproduce observation arrays from normalized data."""

import argparse
import json
from pathlib import Path
import h5py
import numpy as np
import torch
from .model import PHYSICAL_SCALE
from .observations import operator


def normalize(source, target):
    with h5py.File(source) as src, h5py.File(target, "x") as dst:
        x = src["x"]
        if x.ndim != 5 or x.shape[2:] != (2, 64, 64):
            raise ValueError("Expected raw [N,T,2,64,64]")
        if "sigma_train" in src.attrs:
            raise ValueError("Input already carries normalization metadata")
        out = dst.create_dataset(
            "x",
            shape=x.shape,
            dtype=np.float32,
            chunks=(1, 1, 2, 64, 64),
            compression="gzip",
        )
        for index in range(len(x)):
            out[index] = x[index].astype(np.float32) / 2660.0
        dst.attrs["sigma_train"] = 2660.0


def make_observations(source, target, cfg, indices):
    if target.exists():
        raise FileExistsError(target)
    rng = np.random.RandomState(cfg["obs_mask_seed"])
    mask = np.zeros(64 * 64, dtype=bool)
    mask[
        rng.choice(
            64 * 64, size=max(1, round(64 * 64 * cfg["obs_fraction"])), replace=False
        )
    ] = True
    mask = torch.from_numpy(mask.reshape(64, 64))
    clean = []
    noise = []
    observed = []
    with h5py.File(source) as f:
        for index in indices:
            truth = (
                torch.from_numpy(f["x"][index, : cfg["length"]]).float()
                * PHYSICAL_SCALE
            )
            generator = torch.Generator().manual_seed(42 * 10000 + index)
            c = []
            e = []
            y = []
            for frame in truth:
                value = operator(frame[:, mask], cfg["obs_mode"]).reshape(2, -1)
                eps = torch.randn(value.shape, generator=generator, dtype=value.dtype)
                c.append(value)
                e.append(eps)
                y.append(value + cfg["sigma_obs_physical"] * eps)
            clean.append(torch.stack(c).numpy())
            noise.append(torch.stack(e).numpy())
            observed.append(torch.stack(y).numpy())
    metadata = {
        "version": 1,
        "obs_mode": cfg["obs_mode"],
        "obs_fraction": cfg["obs_fraction"],
        "obs_mask_seed": cfg["obs_mask_seed"],
        "sigma_obs": cfg["sigma_obs_physical"],
        "noise_seed": 42,
        "length": cfg["length"],
        "units": "physical_observation_space",
        "scale_physical_per_normalized": PHYSICAL_SCALE,
        "traj_indices": indices,
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target,
        metadata_json=np.asarray(json.dumps(metadata)),
        traj_indices=np.array(indices, dtype=np.int64),
        obs_mask=mask.numpy(),
        y_clean=np.stack(clean),
        epsilon=np.stack(noise),
        y_obs=np.stack(observed),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("normalize", "observations"))
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--config", type=Path)
    p.add_argument("--trajectories", default="3,4,5,6,7,8,9,10,11,12")
    a = p.parse_args()
    if a.mode == "normalize":
        normalize(a.data, a.output)
    else:
        if a.config is None:
            p.error("observations requires --config")
        make_observations(
            a.data,
            a.output,
            json.loads(a.config.read_text()),
            list(map(int, a.trajectories.split(","))),
        )


if __name__ == "__main__":
    main()

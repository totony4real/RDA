"""Physical-space SQG operators and strict shared-cache loading."""

import json
import numpy as np
import torch


def operator(x, mode):
    if mode == "linear":
        return x
    if mode == "square_scaled":
        return torch.square(x / 7.0)
    if mode == "arctan":
        return torch.arctan(x)
    raise ValueError(mode)


def operator_jvp(x, v, mode):
    if mode == "linear":
        return v
    if mode == "square_scaled":
        return (2.0 / 49.0) * x * v
    if mode == "arctan":
        return v / (1.0 + x.square())
    raise ValueError(mode)


def load_cache(path, index, config, device):
    with np.load(path, allow_pickle=False) as cache:
        metadata = json.loads(str(cache["metadata_json"].item()))
        for key, expected in {
            "obs_mode": config["obs_mode"],
            "obs_fraction": config["obs_fraction"],
            "obs_mask_seed": config["obs_mask_seed"],
            "sigma_obs": config["sigma_obs_physical"],
            "length": config["length"],
        }.items():
            got = metadata[key]
            match = (
                np.isclose(got, expected, atol=1e-8, rtol=0)
                if isinstance(expected, float)
                else got == expected
            )
            if not match:
                raise ValueError(f"Observation cache {key}: {got} != {expected}")
        rows = np.flatnonzero(cache["traj_indices"] == index)
        if len(rows) != 1:
            raise ValueError(f"Expected exactly one trajectory {index} in cache")
        mask = torch.from_numpy(cache["obs_mask"].astype(bool)).to(device)
        y = (
            torch.from_numpy(cache["y_obs"][rows[0]].astype(np.float32))
            .reshape(config["length"], -1)
            .to(device)
        )
    return mask, y

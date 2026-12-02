"""SQG observation operators, applied pointwise to fields in physical units."""

import numpy as np
import torch


def operator(x, mode):
    if mode == "linear":
        return x
    if mode == "square_scaled":
        return torch.square(x / 7.0)
    if mode == "arctan":
        return torch.arctan(x)


def operator_jvp(x, v, mode):
    """Derivative of the operator at x, applied to v."""
    if mode == "linear":
        return v
    if mode == "square_scaled":
        return (2.0 / 49.0) * x * v
    if mode == "arctan":
        return v / (1.0 + x.square())


def load(path, trajectory, device):
    """Observed grid points mask: [64, 64] and observations y: [length, M] of one
    trajectory, where M counts the observed points of both channels."""
    with np.load(path) as saved:
        row = np.flatnonzero(saved["traj_indices"] == trajectory)[0]
        mask = torch.from_numpy(saved["obs_mask"].astype(bool))
        y = torch.from_numpy(saved["y_obs"][row].astype(np.float32)).flatten(1)
    return mask.to(device), y.to(device)

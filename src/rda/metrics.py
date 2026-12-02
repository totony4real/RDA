"""Ensemble metrics. Ensembles are [T, J, ...]: time, member, state."""

import torch


def rmse(ensemble, truth):
    """RMSE of the ensemble mean. [T, J, ...], [T, ...] -> [T]."""
    error = ensemble.mean(dim=1) - truth
    return error.square().flatten(1).mean(dim=1).sqrt()


def fair_crps(ensemble, truth):
    """Pointwise fair CRPS, averaged over the state. [T, J, ...], [T, ...] -> [T]."""
    members = ensemble.shape[1]
    values = []
    for ens, obs in zip(ensemble, truth):  # one time step at a time to bound memory
        skill = (ens - obs).abs().mean(dim=0)
        spread = (ens[:, None] - ens[None, :]).abs().sum(dim=(0, 1))
        values.append((skill - spread / (2 * members * (members - 1))).mean())
    return torch.stack(values)


def energy_score(ensemble, truth):
    """Energy score with the Euclidean norm. [T, J, D], [T, D] -> [T]."""
    skill = torch.linalg.vector_norm(ensemble - truth[:, None], dim=-1).mean(dim=1)
    spread = torch.cdist(ensemble, ensemble).mean(dim=(-2, -1))
    return skill - 0.5 * spread


def sliced_energy_distance(ensemble, quantiles, levels):
    """Energy distance between the ensemble and a reference distribution, taken
    over each state coordinate separately and averaged. The reference is given
    by its marginal quantiles [T, D, K] at probability levels [K].
    [T, J, D] -> [T]."""
    weights = torch.zeros_like(levels)  # trapezoidal weights of the quantile levels
    weights[0] = 0.5 * (levels[1] - levels[0])
    weights[-1] = 0.5 * (levels[-1] - levels[-2])
    weights[1:-1] = 0.5 * (levels[2:] - levels[:-2])
    weights = weights / weights.sum()
    per_dim = []
    for d in range(ensemble.shape[-1]):
        x, q = ensemble[..., d], quantiles[:, d]
        xy = ((x[:, :, None] - q[:, None, :]).abs().mean(dim=1) * weights).sum(dim=-1)
        xx = (x[:, :, None] - x[:, None, :]).abs().mean(dim=(1, 2))
        yy = (q[:, :, None] - q[:, None, :]).abs() * (weights[:, None] * weights)
        per_dim.append((xy - 0.5 * xx - 0.5 * yy.sum(dim=(1, 2))).clamp(min=0))
    return torch.stack(per_dim, dim=1).mean(dim=1)

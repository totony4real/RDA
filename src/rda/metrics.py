"""Physical-space metrics. SED/ES retain the reference implementation."""

from __future__ import annotations
import torch
from torch import Tensor


def rmse(ensemble, truth):
    """[T,J,...], [T,...] -> [T]; RMSE of ensemble mean over all state entries."""
    error = ensemble.mean(dim=1) - truth
    return error.square().flatten(1).mean(dim=1).sqrt()


def fair_crps(ensemble, truth):
    """Pointwise CRPS, then spatial/channel mean. Pair denominator 2J(J-1).

    Inputs [T,J,...], [T,...]; output [T]. For J=1 return mean absolute error.
    Loop over time limits peak memory and preserves the reference summation order.
    """
    j = ensemble.shape[1]
    values = []
    for ens, obs in zip(ensemble, truth):
        term1 = (ens - obs.unsqueeze(0)).abs().mean(dim=0)
        pair = (
            (ens[:, None] - ens[None, :]).abs().sum(dim=(0, 1)) / float(2 * j * (j - 1))
            if j > 1
            else torch.zeros_like(term1)
        )
        values.append((term1 - pair).mean())
    return torch.stack(values)


def spread_skill_ratio(ensemble, truth, finite_ensemble_correction=True):
    """Pooled SSR: unbiased member variance and pooled mean squared error.

    Optional correction sqrt((J+1)/J), enabled by default. Inputs [T,J,...].
    Does not average ratios or per-frame square roots.
    """
    j = ensemble.shape[1]
    if j < 2:
        raise ValueError("SSR requires at least two ensemble members")
    variance = ensemble.var(dim=1, unbiased=True).mean()
    mse = (ensemble.mean(dim=1) - truth).square().mean()
    factor = (j + 1) / j if finite_ensemble_correction else 1.0
    return (factor * variance / mse).sqrt()


def compute_quantile_crps_1d(
    ens_samples: Tensor,
    truth_quantiles: Tensor,
    quantile_probs: Tensor,
) -> Tensor:
    """Distribution-vs-distribution 1D CRPS divergence.

    This mirrors the collaborator metric used by the old paper-eval pipeline:
    E|X-Y| - 0.5 E|X-X'| - 0.5 E|Y-Y'|, where Y is represented by quantiles.
    """
    if ens_samples.shape[:-1] != truth_quantiles.shape[:-1]:
        raise ValueError(
            f"Leading shape mismatch: {tuple(ens_samples.shape)} vs "
            f"{tuple(truth_quantiles.shape)}"
        )
    if quantile_probs.ndim != 1:
        raise ValueError(
            f"quantile_probs must be 1D, got {tuple(quantile_probs.shape)}"
        )
    if truth_quantiles.shape[-1] != quantile_probs.numel():
        raise ValueError("truth_quantiles and quantile_probs disagree on K")

    ens = ens_samples.to(torch.float32)
    q_true = truth_quantiles.to(torch.float32)
    probs = quantile_probs.to(device=ens.device, dtype=torch.float32)

    valid = torch.isfinite(ens).all(dim=-1) & torch.isfinite(q_true).all(dim=-1)
    if not valid.any():
        return torch.full(ens.shape[:-1], float("nan"), device=ens.device)

    order = torch.argsort(probs)
    probs = probs.index_select(0, order)
    q_true = q_true.index_select(-1, order)

    ens = torch.where(torch.isfinite(ens), ens, torch.zeros_like(ens))
    q_true = torch.where(torch.isfinite(q_true), q_true, torch.zeros_like(q_true))

    k = int(probs.numel())
    if k <= 1:
        weights = torch.ones_like(probs)
    else:
        weights = torch.zeros_like(probs)
        weights[0] = 0.5 * (probs[1] - probs[0])
        weights[-1] = 0.5 * (probs[-1] - probs[-2])
        if k > 2:
            weights[1:-1] = 0.5 * (probs[2:] - probs[:-2])
        weights_sum = weights.sum()
        if torch.isfinite(weights_sum) and weights_sum > 1e-12:
            weights = weights / weights_sum
        else:
            weights = torch.full_like(probs, 1.0 / float(max(k, 1)))

    term_xy_by_q = torch.abs(ens.unsqueeze(-1) - q_true.unsqueeze(-2)).mean(dim=-2)
    weights_b = weights.view(*([1] * (term_xy_by_q.ndim - 1)), k)
    term_xy = torch.sum(term_xy_by_q * weights_b, dim=-1)

    term_xx = 0.5 * torch.abs(ens.unsqueeze(-1) - ens.unsqueeze(-2)).mean(dim=(-2, -1))

    q_pair = torch.abs(q_true.unsqueeze(-1) - q_true.unsqueeze(-2))
    w_i = weights.view(*([1] * (q_pair.ndim - 2)), k, 1)
    w_j = weights.view(*([1] * (q_pair.ndim - 2)), 1, k)
    term_yy = 0.5 * torch.sum(q_pair * (w_i * w_j), dim=(-2, -1))

    out = torch.clamp(term_xy - term_xx - term_yy, min=0.0)
    return out.masked_fill(~valid, float("nan"))


def compute_sed(
    ensemble: Tensor,
    pf_quantiles: Tensor,
    quantile_levels: Tensor,
    burn_in: int = 0,
) -> dict:
    """Compute sliced energy distance against PF reference quantiles.

    Args:
        ensemble: `[N, T, D]` ensemble in physical coordinates.
        pf_quantiles: `[T, D, K]` PF marginal quantiles in physical coordinates.
        quantile_levels: `[K]` quantile levels.
        burn_in: number of initial timesteps to ignore.
    """
    _, _, d_state = ensemble.shape
    ens = ensemble[:, burn_in:, :]
    q = pf_quantiles[burn_in:, :, :]
    sed_per_dim_per_t = torch.empty(ens.shape[1], d_state, device=ensemble.device)

    for d_idx in range(d_state):
        sed_per_dim_per_t[:, d_idx] = compute_quantile_crps_1d(
            ens[:, :, d_idx].T,
            q[:, d_idx, :],
            quantile_levels.to(ensemble.device),
        )

    sed_per_t = sed_per_dim_per_t.nanmean(dim=1)
    sed_per_dim = sed_per_dim_per_t.nanmean(dim=0)
    return {
        "sed_per_dim_per_t": sed_per_dim_per_t,
        "sed_per_t": sed_per_t,
        "sed_per_dim": sed_per_dim,
        "sed_mean": float(sed_per_t.nanmean().item()),
    }


def compute_energy_score(
    ensemble: Tensor,
    truth: Tensor,
    burn_in: int = 0,
    max_particles: int | None = 512,
) -> dict:
    """Compute the standard energy score averaged over time."""
    ens = ensemble[:, burn_in:, :]
    truth = truth[burn_in:, :]
    if max_particles is not None and ens.shape[0] > max_particles:
        ens = ens[:max_particles]

    term_obs = torch.linalg.vector_norm(ens - truth.unsqueeze(0), dim=-1).mean(dim=0)
    ens_t = ens.permute(1, 0, 2)
    pairwise = torch.cdist(ens_t, ens_t, p=2)
    term_pair = pairwise.mean(dim=(-2, -1))
    es_per_t = term_obs - 0.5 * term_pair
    return {
        "es_per_t": es_per_t,
        "es_mean": float(es_per_t.mean().item()),
    }

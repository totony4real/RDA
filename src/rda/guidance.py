"""MMPS epsilon-space correction with explicit dense/GMRES solvers."""

import torch
from .solvers import gmres


def mmps(
    sde,
    x,
    times,
    prediction,
    target,
    jvp,
    noise_variance,
    *,
    solver="gmres",
    iterations=5,
    jitter=0.0,
    skip_nonfinite=False,
):
    """Return -sigma * likelihood score, before clipping and guidance scale.

    prediction(clean_window) and jvp(clean_window, tangent) operate in the
    observation vector space [B,M]. Dense regularization is explicit: the L63
    adapter supplies its gamma and jitter; SQG supplies observation variance only.
    """
    x_var = x.detach().clone().requires_grad_(True)
    mu = sde.mu(times).unsqueeze(-1).clamp_min(1e-6)
    sigma = sde.sigma(times).unsqueeze(-1)
    clean = sde._predict_x0(x_var, times)
    pred = prediction(clean)
    target = target.to(x)
    prefactor = sigma.square() / mu
    innovation = target - pred
    if skip_nonfinite and (
        not torch.isfinite(clean).all() or not torch.isfinite(innovation).all()
    ):
        return None

    def cov_y(v):
        at = torch.autograd.grad(pred, clean, v, retain_graph=True)[0]
        jtv = torch.autograd.grad(clean, x_var, at, retain_graph=True)[0]
        return noise_variance * v + jvp(clean, prefactor * jtv)

    if solver == "dense":
        b, m = pred.shape
        eye = torch.eye(m, device=x.device, dtype=x.dtype)
        columns = [
            cov_y(eye[j].unsqueeze(0).expand(b, -1)).unsqueeze(-1) for j in range(m)
        ]
        covariance = torch.cat(columns, dim=-1) + jitter * eye.unsqueeze(0)
        if skip_nonfinite and not torch.isfinite(covariance).all():
            return None
        try:
            u = torch.linalg.solve(covariance, innovation.unsqueeze(-1)).squeeze(-1)
        except RuntimeError:
            u = (torch.linalg.pinv(covariance) @ innovation.unsqueeze(-1)).squeeze(-1)
    elif solver == "gmres":
        if jitter != 0:
            raise ValueError(
                "GMRES jitter is not implicit; include it in noise_variance"
            )
        u = gmres(cov_y, innovation, iterations=iterations)
    else:
        raise ValueError(f"Unknown MMPS solver: {solver}")
    if skip_nonfinite and not torch.isfinite(u).all():
        return None
    score = torch.autograd.grad(pred, x_var, u, retain_graph=False, create_graph=False)[
        0
    ]
    correction = -sigma * score.detach()
    if skip_nonfinite and not torch.isfinite(correction).all():
        return None
    return correction

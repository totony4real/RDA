"""Batched GMRES, retaining the research implementation arithmetic."""

from typing import Optional
import torch
from torch import Tensor


def gmres(
    A,
    b: Tensor,
    x0: Optional[Tensor] = None,
    iterations: int = 1,
    dtype: torch.dtype = torch.float64,
) -> Tensor:
    """Adapted from FlowDAS-main/experiments/sqg/utils.py.
    Solves Ax = b in the last-dim vector space; batched on leading dims."""
    epsilon = torch.finfo(dtype).smallest_normal
    r = b if x0 is None else b - A(x0)
    r = r.to(dtype)

    def normalize(x):
        norm = torch.linalg.vector_norm(x, dim=-1)
        x = x / torch.clip(norm[..., None], min=epsilon)
        return x, norm

    def rotation(a, b_):
        c = torch.clip(torch.sqrt(a * a + b_ * b_), min=epsilon)
        return a / c, -b_ / c

    V = [None] * (iterations + 1)
    B = [None] * (iterations + 1)
    H = [[None] * iterations for _ in range(iterations + 1)]
    cs = [None] * iterations
    ss = [None] * iterations

    V[0], B[0] = normalize(r)
    residual_tol = 10.0 * torch.finfo(b.dtype).eps * B[0]
    active = B[0] > 0

    for j in range(iterations):
        # Freeze converged batch items: continuing their Krylov expansion can
        # turn roundoff into a singular triangular solve (happy breakdown).
        V[j] = torch.where(active[..., None], V[j], torch.zeros_like(V[j]))
        B[j] = torch.where(active, B[j], torch.zeros_like(B[j]))
        v = V[j].to(b)
        w = A(v).to(dtype)
        for i in range(j + 1):
            H[i][j] = torch.einsum("...i,...i", w, V[i])
            w = w - H[i][j][..., None] * V[i]
        w, w_norm = normalize(w)
        H[j + 1][j] = w_norm
        V[j + 1] = w

        for i in range(j):
            tmp = cs[i] * H[i][j] - ss[i] * H[i + 1][j]
            H[i + 1][j] = cs[i] * H[i + 1][j] + ss[i] * H[i][j]
            H[i][j] = tmp
        H[j][j] = torch.where(active, H[j][j], torch.ones_like(H[j][j]))
        H[j + 1][j] = torch.where(active, H[j + 1][j], torch.zeros_like(H[j + 1][j]))
        cs[j], ss[j] = rotation(H[j][j], H[j + 1][j])
        H[j][j] = cs[j] * H[j][j] - ss[j] * H[j + 1][j]
        B[j + 1] = ss[j] * B[j]
        B[j] = cs[j] * B[j]
        for i in range(j + 1, iterations + 1):
            H[i][j] = torch.zeros_like(H[j][j])
        active = active & (B[j + 1].abs() > residual_tol)

    V, B, H = V[:-1], B[:-1], H[:-1]
    V = torch.stack(V, dim=-2)
    B = torch.stack(B, dim=-1)
    H_stack = torch.stack([torch.stack(Hi, dim=-1) for Hi in H], dim=-2)

    y = torch.linalg.solve_triangular(
        H_stack + epsilon * torch.eye(iterations, dtype=dtype, device=H_stack.device),
        B.unsqueeze(dim=-1),
        upper=True,
    ).squeeze(dim=-1)

    x = (
        torch.einsum("...ij,...i", V, y)
        if x0 is None
        else x0 + torch.einsum("...ij,...i", V, y)
    )
    return x.to(b)

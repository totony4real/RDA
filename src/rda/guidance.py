"""Moment-matching posterior sampling (MMPS) guidance and its stabilization."""

import torch


def mmps(
    sde, x, t, observe, y, variance, jvp, solver="gmres", iterations=5, jitter=0.0
):
    """Correction to the predicted noise that steers x towards observations y.

    observe(clean) maps a clean window to the observed quantities [batch, M] and
    jvp(clean, v) is its Jacobian-vector product. `variance` is the observation
    noise variance. The M x M system is solved with GMRES, or exactly with
    solver="dense" (`jitter` is then added to its diagonal).
    """
    x = x.detach().requires_grad_()
    mu, sigma = sde.mu(t)[..., None], sde.sigma(t)[..., None]
    clean = sde.predict_clean(x, t)
    predicted = observe(clean)
    gain = sigma.square() / mu

    def covariance(v):
        """(R + H V H^T) v, with V = gain * d clean / d x."""
        hv = torch.autograd.grad(predicted, clean, v, retain_graph=True)[0]
        jhv = torch.autograd.grad(clean, x, hv, retain_graph=True)[0]
        return variance * v + jvp(clean, gain * jhv)

    if solver == "dense":
        eye = torch.eye(predicted.shape[1], device=x.device, dtype=x.dtype)
        matrix = torch.stack([covariance(e.expand_as(predicted)) for e in eye], dim=-1)
        u = torch.linalg.solve(matrix + jitter * eye, y - predicted)
    else:
        u = gmres(covariance, y - predicted, iterations)
    score = torch.autograd.grad(predicted, x, u)[0]
    return -sigma * score


def gmres(A, b, iterations, dtype=torch.float64):
    """Batched GMRES for A x = b over the last dimension, starting from x = 0.

    Batch items that have converged are frozen, since expanding their Krylov
    space further only amplifies roundoff.
    """
    epsilon = torch.finfo(dtype).smallest_normal

    def normalize(x):
        norm = torch.linalg.vector_norm(x, dim=-1)
        return x / torch.clip(norm[..., None], min=epsilon), norm

    def rotation(a, b_):
        c = torch.clip(torch.sqrt(a * a + b_ * b_), min=epsilon)
        return a / c, -b_ / c

    V = [None] * (iterations + 1)
    B = [None] * (iterations + 1)
    H = [[None] * iterations for _ in range(iterations + 1)]
    cs = [None] * iterations
    ss = [None] * iterations

    V[0], B[0] = normalize(b.to(dtype))
    residual_tol = 10.0 * torch.finfo(b.dtype).eps * B[0]
    active = B[0] > 0

    for j in range(iterations):
        V[j] = torch.where(active[..., None], V[j], torch.zeros_like(V[j]))
        B[j] = torch.where(active, B[j], torch.zeros_like(B[j]))
        w = A(V[j].to(b)).to(dtype)
        for i in range(j + 1):
            H[i][j] = torch.einsum("...i,...i", w, V[i])
            w = w - H[i][j][..., None] * V[i]
        V[j + 1], H[j + 1][j] = normalize(w)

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

    V = torch.stack(V[:-1], dim=-2)
    B = torch.stack(B[:-1], dim=-1)
    H = torch.stack([torch.stack(row, dim=-1) for row in H[:-1]], dim=-2)
    eye = torch.eye(iterations, dtype=dtype, device=H.device)
    y = torch.linalg.solve_triangular(
        H + epsilon * eye, B.unsqueeze(-1), upper=True
    ).squeeze(-1)
    return torch.einsum("...ij,...i", V, y).to(b)


def clip_rms(correction, threshold):
    """Rescale each member's correction to an RMS of at most `threshold`
    (0 disables clipping)."""
    if threshold <= 0:
        return correction
    rms = correction.square().mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-12)
    return correction * (threshold / rms).clamp(max=1.0)


def spatial_lowpass(correction, cutoff, shape):
    """Remove spatial frequencies above `cutoff` (a fraction of the largest
    radial frequency) from a correction [batch, L, C*H*W], shape = (C, H, W).
    A cutoff of 0 disables filtering."""
    if cutoff <= 0:
        return correction
    channels, height, width = shape
    z = correction.unflatten(-1, shape)
    fy = torch.fft.fftfreq(height, device=z.device, dtype=z.dtype)
    fx = torch.fft.rfftfreq(width, device=z.device, dtype=z.dtype)
    radius = torch.sqrt(fy[:, None].square() + fx[None, :].square())
    mask = radius <= cutoff * radius.max()
    z = torch.fft.irfft2(torch.fft.rfft2(z) * mask, s=(height, width))
    return z.flatten(-3)

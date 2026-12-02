"""Stochastic Lorenz-63 system, in physical units."""

import torch
from torch.distributions import MultivariateNormal, Normal

MEAN = [0.0, 0.0, 25.0]
STD = [8.0, 9.0, 8.6]


def prior(members):
    """Broad Gaussian over the attractor, used to initialize ensembles."""
    cov = torch.tensor([[64.0, 50.0, 0.0], [50.0, 81.0, 0.0], [0.0, 0.0, 75.0]])
    return MultivariateNormal(torch.tensor(MEAN), cov).sample((members,))


def preprocess(x):
    """Physical to normalized units."""
    return (x - x.new_tensor(MEAN)) / x.new_tensor(STD)


def postprocess(x):
    """Normalized to physical units."""
    return x.new_tensor(MEAN) + x.new_tensor(STD) * x


def transition(x, dt=0.025):
    """One RK4 step followed by Gaussian noise of standard deviation sqrt(dt)."""

    def f(z):
        return torch.stack(
            (
                10 * (z[..., 1] - z[..., 0]),
                z[..., 0] * (28 - z[..., 2]) - z[..., 1],
                z[..., 0] * z[..., 1] - (8 / 3) * z[..., 2],
            ),
            dim=-1,
        )

    k1 = f(x)
    k2 = f(x + dt * k1 / 2)
    k3 = f(x + dt * k2 / 2)
    k4 = f(x + dt * k3)
    mean = x + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return Normal(mean, dt**0.5).sample()

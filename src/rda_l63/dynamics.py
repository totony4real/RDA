"""SDA L63 transition and normalization, in physical units before preprocess."""

import torch
from torch.distributions import MultivariateNormal, Normal


def prior(members):
    mu = torch.tensor([0.0, 0.0, 25.0])
    cov = torch.tensor([[64.0, 50.0, 0.0], [50.0, 81.0, 0.0], [0.0, 0.0, 75.0]])
    return MultivariateNormal(mu, cov).sample((members,))


def preprocess(x):
    return (x - x.new_tensor([0.0, 0.0, 25.0])) / x.new_tensor([8.0, 9.0, 8.6])


def postprocess(x):
    return x.new_tensor([0.0, 0.0, 25.0]) + x.new_tensor([8.0, 9.0, 8.6]) * x


def transition(x, dt=0.025):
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

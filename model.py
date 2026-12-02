"""Rolling diffusion prior for Lorenz-63: a residual MLP over the whole window."""

import json
from pathlib import Path
import torch
from torch import nn
from zuko.nn import LayerNorm
from rda import RollingVP


class ResidualBlock(nn.Sequential):
    def forward(self, x):
        return x + super().forward(x)


class ResMLP(nn.Sequential):
    def __init__(self, in_features, out_features, hidden_features):
        blocks = []
        for before, after in zip(
            (in_features, *hidden_features), (*hidden_features, out_features)
        ):
            if after != before:
                blocks.append(nn.Linear(before, after))
            blocks.append(
                ResidualBlock(
                    LayerNorm(),
                    nn.Linear(after, after),
                    nn.SiLU(),
                    nn.Linear(after, after),
                )
            )
        super().__init__(*blocks)


class TimeEmbedding(nn.Sequential):
    def __init__(self, features):
        super().__init__(nn.Linear(32, 256), nn.SiLU(), nn.Linear(256, features))
        self.register_buffer("freqs", torch.pi * torch.arange(1, 16 + 1))

    def forward(self, t):
        t = self.freqs * t.unsqueeze(dim=-1)
        return super().forward(torch.cat((t.cos(), t.sin()), dim=-1))


class Denoiser(nn.Module):
    """Predicts the noise in a window x: [batch, L, 3] at per-frame times t: [batch, L]."""

    def __init__(self, window, embedding, width, depth):
        super().__init__()
        self.time_embed = TimeEmbedding(embedding)
        self.network = ResMLP(window * (3 + embedding), window * 3, [width] * depth)

    def forward(self, x, t):
        b, w, c = x.shape
        t = self.time_embed(t.reshape(b * w)).reshape(b, w, -1)
        x = torch.cat([x, t], dim=-1).flatten(1, 2)
        return self.network(x).unflatten(1, (w, c))


def build(config, device):
    denoiser = Denoiser(
        config["window"], config["embedding"], config["width"], config["depth"]
    )
    return RollingVP(
        denoiser, config["window"], history=config["commit_index"], beta=config["beta"]
    ).to(device)


def load(checkpoint, device):
    """Load a trained prior from a directory with config.json and state_best.pth."""
    checkpoint = Path(checkpoint)
    sde = build(json.loads((checkpoint / "config.json").read_text()), device)
    state = torch.load(
        checkpoint / "state_best.pth", map_location=device, weights_only=True
    )
    sde.denoiser.load_state_dict(state)
    return sde.eval().requires_grad_(False)

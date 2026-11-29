import json
from pathlib import Path
import torch
from torch import nn
from rda import RollingVP
from .backbone_parts import TimeEmbedding, ResMLP


class RollingScoreNet(nn.Module):
    """Same parameter names, layer order and time embedding as the paper MLP."""

    def __init__(self, window, features=3, embedding=32, width=256, depth=5):
        super().__init__()
        self.time_embed = TimeEmbedding(embedding)
        self.network = ResMLP(
            window * (features + embedding),
            window * features,
            hidden_features=[width] * depth,
            activation=nn.SiLU,
        )

    def forward(self, x, t_w):
        b, w, c = x.shape
        t = self.time_embed(t_w.reshape(b * w)).reshape(b, w, -1)
        return self.network(torch.cat([x, t], dim=-1).flatten(1, 2)).unflatten(
            1, (w, c)
        )


def build(config, device="cpu"):
    net = RollingScoreNet(
        int(config["window"]),
        embedding=int(config.get("embedding", 32)),
        width=int(config.get("width", 256)),
        depth=int(config.get("depth", 5)),
    ).to(device)
    return RollingVP(
        net,
        (int(config["window"]), 3),
        commit_index=int(config["commit_index"]),
        beta=float(config.get("beta", 0.5)),
        objective=config.get("objective", "eps"),
    ).to(device)


def load(checkpoint, device="cpu"):
    path = Path(checkpoint)
    config = json.loads((path / "config.json").read_text())
    sde = build(config, device)
    state = path / "state_best.pth"
    if not state.exists():
        state = path / "state.pth"
    sde.eps.load_state_dict(
        torch.load(state, map_location=device, weights_only=True), strict=True
    )
    sde.eval().requires_grad_(False)
    return sde, config

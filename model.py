"""Rolling diffusion prior for SQG: a U-Net over the frames of a window."""

import json
from pathlib import Path
import torch
from torch import nn
from rda import RollingVP
from unet import Unet

SIGMA_TRAIN = 2660.0  # raw fields are divided by this for training
RAW_TO_PHYSICAL = 0.003061224412462883
SCALE = SIGMA_TRAIN * RAW_TO_PHYSICAL  # physical units per normalized unit


class Denoiser(nn.Module):
    """Predicts the noise in a window x: [batch, L, 2*64*64]. The frames are
    stacked as channels and the U-Net is conditioned on the mean frame time."""

    def __init__(self, window, **unet):
        super().__init__()
        self.unet = Unet(2 * window, **unet)

    def forward(self, x, t):
        b, w, _ = x.shape
        return self.unet(x.reshape(b, 2 * w, 64, 64), t.mean(dim=1)).reshape(b, w, -1)


def build(config, device, scale=1.0):
    denoiser = Denoiser(
        config["window"],
        dim=config["dim"],
        dim_mults=config["dim_mults"],
        groups=config["resnet_block_groups"],
        sinusoidal_dim=config["learned_sinusoidal_dim"],
        attn_dim_head=config["attn_dim_head"],
        attn_heads=config["attn_heads"],
    )
    return RollingVP(
        denoiser,
        config["window"],
        history=config["commit_index"],
        beta=config["beta"],
        scale=scale,
    ).to(device)


def load(checkpoint, device):
    """Load a trained prior from a directory with config.json and state.pth.
    The returned model works in physical units."""
    checkpoint = Path(checkpoint)
    config = json.loads((checkpoint / "config.json").read_text())
    # Match the original float32 tensor division on the model device.
    sde = build(config, device, scale=torch.tensor(SCALE, dtype=torch.float32, device=device))
    state = torch.load(checkpoint / "state.pth", map_location=device, weights_only=True)
    sde.denoiser.load_state_dict(state)
    return sde.eval().requires_grad_(False)

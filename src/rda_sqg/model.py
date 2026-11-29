import json
from pathlib import Path
import torch
from rda import RollingVP, PhysicalVP
from .backbone import RollingScoreUNet2D

SCALEFACT = 0.003061224412462883
PHYSICAL_SCALE = 2660.0 * SCALEFACT


def build(config, device="cpu"):
    model = RollingScoreUNet2D(
        window=int(config["window"]),
        dim=int(config.get("dim", 64)),
        dim_mults=config.get("dim_mults", [1, 2, 2]),
        resnet_block_groups=int(config.get("resnet_block_groups", 8)),
        learned_sinusoidal_dim=int(config.get("learned_sinusoidal_dim", 32)),
        attn_dim_head=int(config.get("attn_dim_head", 64)),
        attn_heads=int(config.get("attn_heads", 4)),
    )
    return RollingVP(
        model,
        (int(config["window"]), 2 * 64 * 64),
        commit_index=int(config["commit_index"]),
        beta=float(config.get("beta", 0.0)),
        objective=config.get("objective", "eps"),
        alpha=config.get("alpha", "cos"),
        eta=float(config.get("eta", 0.001)),
    ).to(device)


def load(checkpoint, device="cpu"):
    checkpoint = Path(checkpoint)
    config = json.loads((checkpoint / "config.json").read_text())
    base = build(config, device)
    base.eps.load_state_dict(
        torch.load(checkpoint / "state.pth", map_location=device, weights_only=True),
        strict=True,
    )
    sde = PhysicalVP(base, PHYSICAL_SCALE).to(device).eval().requires_grad_(False)
    return sde, config

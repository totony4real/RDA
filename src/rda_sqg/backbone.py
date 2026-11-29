"""Checkpoint-compatible SQG window U-Net wrapper."""

from typing import Optional, Sequence
import torch
from torch import nn, Tensor
from .unet import Unet


class RollingScoreUNet2D(nn.Module):
    """UNet-based score network for rolling diffusion on 2D spatial data.

    Uses the checkpoint's U-Net architecture
    with LinearAttention at every level and full Attention at the bottleneck.

    Interfaces with RollingVPSDE via the flattened convention:
        x: (B, W, C*H*Ws) — per-frame features flattened
        t_w: (B, W) — per-frame diffusion times

    Internally stacks frames as channels for UNet: (B, W*C, H, Ws).
    Uses mean of per-frame times as global UNet time conditioning.
    """

    def __init__(
        self,
        window: int,
        data_channels: int = 2,
        height: int = 64,
        width: int = 64,
        dim: int = 64,
        dim_mults: Sequence[int] = (1, 2, 2),
        resnet_block_groups: int = 8,
        learned_sinusoidal_dim: int = 32,
        attn_dim_head: int = 64,
        attn_heads: int = 4,
        # Legacy kwargs absorbed for backward compat with old configs
        **absorb,
    ):
        super().__init__()

        self.window = window
        self.data_channels = data_channels
        self.height = height
        self.width = width
        self.flat_features = data_channels * height * width

        in_ch = window * data_channels
        out_ch = window * data_channels

        self.unet = Unet(
            num_classes=0,
            in_channels=in_ch,
            out_channels=out_ch,
            dim=dim,
            dim_mults=tuple(dim_mults),
            resnet_block_groups=resnet_block_groups,
            learned_sinusoidal_cond=True,
            random_fourier_features=False,
            learned_sinusoidal_dim=learned_sinusoidal_dim,
            attn_dim_head=attn_dim_head,
            attn_heads=attn_heads,
            use_classes=False,
        )

    def forward(
        self,
        x: Tensor,
        t_w: Tensor,
        history_features: Optional[Tensor] = None,
        **kwargs,
    ) -> Tensor:
        """
        Args:
            x: (B, W, C*H*Ws) flattened spatial frames.
            t_w: (B, W) per-frame diffusion times.
        Returns:
            (B, W, C*H*Ws) predicted noise / x0.
        """
        B = x.shape[0]

        # Reshape to spatial: (B, W*C, H, Ws)
        x_2d = x.reshape(B, self.window, self.data_channels, self.height, self.width)
        x_2d = x_2d.reshape(
            B, self.window * self.data_channels, self.height, self.width
        )

        # Global time: mean of per-frame times
        t_global = t_w.mean(dim=1)  # (B,)

        # UNet forward (handles its own time embedding internally)
        out = self.unet(x_2d, t_global, None)  # (B, W*C, H, Ws)

        # Reshape back to (B, W, flat)
        out = out.reshape(B, self.window, self.data_channels, self.height, self.width)
        return out.reshape(B, self.window, self.flat_features)

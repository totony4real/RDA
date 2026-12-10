r"""Vision Transformer (ViT) building blocks.

References
----------
.. [1] Dosovitskiy et al., "An Image is Worth 16x16 Words: Transformers for Image
   Recognition at Scale", 2021, https://arxiv.org/abs/2010.11929.
.. [2] Peebles et al., "Scalable Diffusion Models with Transformers", 2022,
   https://arxiv.org/abs/2212.09748.
"""

__all__ = [
    "ViTBlock",
    "ViT",
]

import math
import torch
import torch.nn as nn

from einops import rearrange
from einops.layers.torch import Rearrange
from torch import Tensor
from torch.utils.checkpoint import checkpoint
from typing import Hashable, Optional, Sequence, Tuple, Union

from rolling_da.appa.date import get_local_time_encoding, get_year_progress_encoding

from rolling_da.appa.nn.attention import MultiheadSelfAttention, xfa
from rolling_da.appa.nn.layers import Patchify, SineEncoding, Unpatchify


class ViTBlock(nn.Module):
    r"""Modulated transformer block with self-attention and an FFN.

    Parameters
    ----------
    channels : int
        Number of token channels :math:`C`.
    mod_features : int, optional
        Number of modulation features; zero uses learned constant modulation.
    ffn_factor : int, optional
        Expansion factor for the FFN's hidden channels.
    spatial : int, optional
        Number of spatial dimensions.
    rope : bool, optional
        Whether to use rotary positional embeddings.
    dropout : float or None, optional
        FFN dropout rate, or None to disable dropout.
    checkpointing : bool, optional
        Whether to use gradient checkpointing.
    **kwargs
        Keyword arguments passed to :class:`MultiheadSelfAttention`.
    """

    def __init__(
        self,
        channels: int,
        mod_features: int = 0,
        ffn_factor: int = 4,
        spatial: int = 2,
        rope: bool = True,
        dropout: Optional[float] = None,
        checkpointing: bool = False,
        **kwargs,
    ):
        super().__init__()

        self.checkpointing = checkpointing

        # Ada-LN Zero
        self.norm = nn.LayerNorm(channels, elementwise_affine=False)

        if mod_features > 0:
            self.ada_zero = nn.Sequential(
                nn.Linear(mod_features, mod_features),
                nn.SiLU(),
                nn.Linear(mod_features, 4 * channels),
                # Rearrange("... (n C) -> n ... 1 C", n=4),
            )

            # self.ada_zero[-2].weight.data.mul_(1e-2)
            self.ada_zero[-1].weight.data.mul_(1e-2)
        else:
            self.ada_zero = nn.Parameter(torch.randn(4, channels))
            self.ada_zero.data.mul_(1e-2)

        # MSA
        self.msa = MultiheadSelfAttention(channels, **kwargs)

        ## Rotary PE
        if rope:
            amplitude = 1e2 ** -torch.rand(channels // 2)
            direction = torch.nn.functional.normalize(torch.randn(spatial, channels // 2), dim=0)

            self.theta = nn.Parameter(amplitude * direction)
        else:
            self.theta = None

        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(channels, ffn_factor * channels),
            nn.SiLU(),
            nn.Identity() if dropout is None else nn.Dropout(dropout),
            nn.Linear(ffn_factor * channels, channels),
        )

    def _forward(
        self,
        x: Tensor,
        mod: Optional[Tensor] = None,
        coo: Optional[Tensor] = None,
        mask: Optional[Tensor] = None,
        skip: Optional[Tensor] = None,
    ) -> Tensor:
        r"""Apply the transformer block.

        Parameters
        ----------
        x : Tensor
            Input tokens of shape :math:`(*, L, C)`.
        mod : Tensor or None, optional
            Modulation vectors, either per batch or per token.
        coo : Tensor or None, optional
            Position coordinates of shape :math:`(*, L, N)`; required for RoPE.
        mask : Tensor or None, optional
            Attention mask.
        skip : Tensor or None, optional
            Skip connection of shape :math:`(*, L, C)`.

        Returns
        -------
        Tensor
            Output tokens of shape :math:`(*, L, C)`.

        Raises
        ------
        ValueError
            If the modulation tensor has an unsupported number of dimensions.
        """

        if self.theta is None:
            theta = None
        else:
            theta = torch.einsum("...ij,jk", coo, self.theta)

        if torch.is_tensor(self.ada_zero):
            a, b, c, d = self.ada_zero
        else:
            ada_mod = self.ada_zero(mod)

            if ada_mod.ndim == 2:
                ada_mod = ada_mod[:, None]
            elif ada_mod.ndim != 3:
                raise ValueError(f"Unsupported modulation shape: {mod.shape}")

            a, b, c, d = rearrange(
                ada_mod,
                "... (n C) -> n ... C",
                n=4,
            )

        y = (a + 1) * self.norm(x) + b
        y = y + self.msa(y, theta, mask)
        y = self.ffn(y)
        y = (x + c * y) * torch.rsqrt(1 + c * c)

        if skip is not None:
            y = (y + d * skip) * torch.rsqrt(1 + d * d)

        return y

    def forward(
        self,
        x: Tensor,
        mod: Optional[Tensor] = None,
        coo: Optional[Tensor] = None,
        mask: Optional[Tensor] = None,
        skip: Optional[Tensor] = None,
    ) -> Tensor:
        if self.checkpointing:
            return checkpoint(self._forward, x, mod, coo, mask, skip, use_reentrant=False)
        else:
            return self._forward(x, mod, coo, mask, skip)


class ViT(nn.Module):
    r"""Modulated vision transformer for spatial fields.

    Parameters
    ----------
    in_channels, out_channels : int
        Numbers of input and output channels.
    cond_channels : int, optional
        Number of conditioning channels concatenated to the input.
    mod_features : int, optional
        Number of modulation features.
    hid_channels : int, optional
        Number of hidden token channels.
    hid_blocks : int, optional
        Number of transformer blocks.
    spatial : int, optional
        Number of spatial dimensions.
    patch_size : int or sequence of int, optional
        Spatial patch size.
    unpatch_size : int or sequence of int or None, optional
        Output unpatching size; defaults to ``patch_size``.
    window_size : int or sequence of int or None, optional
        Local attention window size; None enables global attention.
    **kwargs
        Keyword arguments passed to :class:`ViTBlock`.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        cond_channels: int = 0,
        mod_features: int = 0,
        hid_channels: int = 1024,
        hid_blocks: int = 3,
        spatial: int = 2,
        patch_size: Union[int, Sequence[int]] = 1,
        unpatch_size: Union[int, Sequence[int], None] = None,
        window_size: Union[int, Sequence[int], None] = None,
        **kwargs,
    ):
        super().__init__()

        if isinstance(patch_size, int):
            patch_size = [patch_size] * spatial

        if unpatch_size is None:
            unpatch_size = patch_size
        elif isinstance(unpatch_size, int):
            unpatch_size = [unpatch_size] * spatial

        self.patch = Patchify(patch_size, channel_last=True)
        self.unpatch = Unpatchify(unpatch_size, channel_last=True)

        self.in_proj = nn.Linear(
            math.prod(patch_size) * (in_channels + cond_channels), hid_channels
        )
        self.out_proj = nn.Linear(hid_channels, math.prod(patch_size) * out_channels)

        self.positional_embedding = nn.Sequential(
            SineEncoding(hid_channels),
            Rearrange("... N C -> ... (N C)"),
            nn.Linear(spatial * hid_channels, hid_channels),
        )

        self.blocks = nn.ModuleList([
            ViTBlock(
                channels=hid_channels,
                mod_features=mod_features,
                spatial=spatial,
                **kwargs,
            )
            for _ in range(hid_blocks)
        ])

        self.spatial = spatial

        if window_size is None:
            self.window_size = None
        elif isinstance(window_size, int):
            self.window_size = (window_size,) * spatial
        else:
            self.window_size = tuple(window_size)

    @staticmethod
    def coo_and_mask(
        shape: Sequence[int],
        spatial: int,
        window_size: Sequence[int],
        dtype: torch.dtype,
        device: torch.device,
    ) -> Tuple[Tensor, Tensor]:
        r"""Construct token coordinates and an optional local attention mask.

        Parameters
        ----------
        shape : sequence of int
            Hashable spatial token-grid shape.
        spatial : int
            Number of spatial dimensions.
        window_size : sequence of int or None
            Hashable local window size, or None for global attention.
        dtype : torch.dtype
            Coordinate tensor dtype.
        device : torch.device
            Device for coordinates and mask.

        Returns
        -------
        coordinates : Tensor
            Flattened token coordinates, with shape ``(number of tokens, spatial)``.
        mask : Tensor or xformers sparse tensor or None
            Pairwise local-attention mask, or None for global attention.
        """

        assert isinstance(shape, Hashable)
        assert isinstance(window_size, Hashable)

        coo = (torch.arange(size, device=device) for size in shape)
        coo = torch.cartesian_prod(*coo)
        coo = torch.reshape(coo, shape=(-1, spatial))

        if window_size is None:
            mask = None
        else:
            delta = torch.abs(coo[:, None] - coo[None, :])
            delta = torch.minimum(delta, delta.new_tensor(shape) - delta)

            mask = torch.all(delta <= coo.new_tensor(window_size) // 2, dim=-1)

            if xfa is not None and xfa._has_cpp_library:
                mask = xfa.SparseCS(mask, device=mask.device)._mat

        return coo.to(dtype=dtype), mask

    def forward(
        self,
        x: Tensor,
        mod: Optional[Tensor] = None,
        cond: Optional[Tensor] = None,
    ) -> Tensor:
        r"""Apply the transformer to a spatial field.

        Parameters
        ----------
        x : Tensor
            Input of shape :math:`(B, C_i, L_1, ..., L_N)`.
        mod : Tensor or None, optional
            Per-batch or per-frame modulation features.
        cond : Tensor or None, optional
            Conditioning field of shape :math:`(B, C_c, L_1, ..., L_N)`.

        Returns
        -------
        Tensor
            Output field with ``out_channels`` channels.

        Raises
        ------
        ValueError
            If per-frame modulation does not match the patchified temporal dimension.
        """

        if cond is not None:
            x = torch.cat((x, cond), dim=1)

        x = self.patch(x)
        x = self.in_proj(x)

        shape = x.shape[-self.spatial - 1 : -1]
        if mod is not None and mod.ndim == 3:
            batch_size, num_frames, mod_features = mod.shape

            if num_frames != shape[0]:
                raise ValueError(
                    "Per-frame modulation must match the patchified temporal dimension: "
                    f"got {num_frames} modulation frames and {shape[0]} temporal tokens"
                )

            # [B, T, F] -> [B, T, 1, 1, F]
            mod = mod.reshape(
                batch_size,
                num_frames,
                *((1,) * (self.spatial - 1)),
                mod_features,
            )

            # [B, T, 1, 1, F] -> [B, T, H, W, F]
            mod = mod.expand(batch_size, *shape, mod_features)

            # [B, T, H, W, F] -> [B, T*H*W, F]
            mod = mod.flatten(1, self.spatial)
        coo, mask = self.coo_and_mask(
            shape,
            spatial=self.spatial,
            window_size=self.window_size,
            dtype=x.dtype,
            device=x.device,
        )

        x = skip = torch.flatten(x, -self.spatial - 1, -2)
        x = x + self.positional_embedding(coo)

        for block in self.blocks:
            x = block(x, mod, coo=coo, mask=mask, skip=skip)

        x = torch.unflatten(x, sizes=shape, dim=-2)

        x = self.out_proj(x)
        x = self.unpatch(x)

        return x


class ViDiT(ViT):
    def __init__(
        self,
        in_channels: int,
        blanket_size: int,
        shape: Sequence[int],
        cond_channels: int = 0,
        mod_features: int = 0,
        hid_channels: int = 1024,
        hid_blocks: int = 3,
        spatial: int = 3,
        patch_size: Union[int, Sequence[int]] = 1,
        window_size: Union[int, Sequence[int], None] = None,
        name: str = "",
        arch: str = "",
        **kwargs,
    ):
        super().__init__(
            in_channels=in_channels,
            out_channels=in_channels,
            cond_channels=4 * blanket_size + cond_channels,
            mod_features=mod_features,
            hid_channels=hid_channels,
            hid_blocks=hid_blocks,
            spatial=spatial,
            patch_size=patch_size,
            unpatch_size=patch_size,
            window_size=window_size,
            **kwargs,
        )

        self.blanket_size = blanket_size
        self.shape = shape

        self.diffusion_time_encoder = SineEncoding(features=mod_features)

    def description(self):
        # TO IMPROVE
        return "Patched DiT"

    def encode_date(self, date: Tensor):
        year_progress = get_year_progress_encoding(date).flatten(-2)  # B, 2T
        local_hour = (
            get_local_time_encoding(date, torch.zeros(1).to(date)).squeeze(-2).flatten(-2)
        )  # B, 2T
        date = torch.cat([year_progress, local_hour], dim=-1)

        for _ in range(len(self.shape) + 1):
            date = date.unsqueeze(-1)

        date = date.repeat(1, 1, self.blanket_size, *self.shape)

        return date  # B, 4T, T, H, W (spatial shape)

    def forward(self, x: Tensor, t: Tensor, date: Tensor, history_features=None, condition=None):
        r"""Apply the diffusion transformer to a channel-last trajectory.

        Parameters
        ----------
        x : Tensor
            State of shape ``(B, T, H, W, C)``.
        t : Tensor
            Diffusion time of shape ``(B, T)``.
        date : Tensor
            Year, month, day and hour of shape ``(B, T, 4)``.
        history_features : object, optional
            Unused; accepted for compatibility with other denoisers.
        condition : Tensor or None, optional
            Extra condition channels of shape ``(B, T, H, W, C_c)``,
            concatenated after the date encoding. The model needs
            ``cond_channels`` equal to ``C_c``.

        Returns
        -------
        Tensor
            Denoised state of shape ``(B, T, H, W, C)``.
        """
        x = rearrange(x, "B T H W C -> B C T H W")

        cond = self.encode_date(date)
        if condition is not None:
            cond = torch.cat((cond, rearrange(condition, "B T H W C -> B C T H W").to(cond)), dim=1)
        mod = self.diffusion_time_encoder(t)

        x = super().forward(x, mod, cond)

        return rearrange(x, "B C T H W -> B T H W C")

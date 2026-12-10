r"""Conv Auto-Encoder (CAE) building blocks."""

__all__ = [
    "ConvEncoder",
    "ConvDecoder",
    "ConvAE",
    "conv_ae",
]

import math
import torch
import torch.nn as nn

from einops import rearrange
from torch import Tensor
from torch.utils.checkpoint import checkpoint
from typing import Optional, Sequence, Tuple, Union

from rolling_da.appa.nn import triggers

from rolling_da.appa.nn.layers import (
    ConvNd,
    LayerNorm,
    Patchify,
    Unpatchify,
)


class Residual(nn.Sequential):
    def forward(self, x: Tensor) -> Tensor:
        return x + super().forward(x)


class ResBlock(nn.Module):
    r"""Residual block with channel normalization and a convolutional FFN.

    Parameters
    ----------
    channels : int
        Number of channels :math:`C`.
    ffn_factor : int, optional
        Expansion factor for the FFN's hidden channels.
    spatial : int, optional
        Number of spatial dimensions :math:`N`.
    dropout : float or None, optional
        Dropout rate in :math:`[0, 1]`, or None to disable dropout.
    checkpointing : bool, optional
        Whether to use gradient checkpointing.
    **kwargs
        Keyword arguments passed to the convolution layers.
    """

    def __init__(
        self,
        channels: int,
        ffn_factor: int = 1,
        spatial: int = 2,
        dropout: Optional[float] = None,
        checkpointing: bool = False,
        **kwargs,
    ):
        super().__init__()

        self.checkpointing = checkpointing

        # Norm
        self.norm = LayerNorm(dim=-spatial - 1)

        # FFN
        self.ffn = nn.Sequential(
            ConvNd(channels, ffn_factor * channels, spatial=spatial, **kwargs),
            nn.SiLU(),
            nn.Identity() if dropout is None else nn.Dropout(dropout),
            ConvNd(ffn_factor * channels, channels, spatial=spatial, **kwargs),
        )

        self.ffn[-1].weight.data.mul_(1e-2)
        if self.ffn[-1].bias is not None:
            self.ffn[-1].bias.data.zero_()

    def _forward(self, x: Tensor) -> Tensor:
        r"""Apply the residual block.

        Parameters
        ----------
        x : Tensor
            Input of shape :math:`(B, C, L_1, ..., L_N)`.

        Returns
        -------
        Tensor
            Output of the same shape as ``x``.
        """

        y = self.norm(x)
        y = self.ffn(y)

        return x + y

    def forward(self, x: Tensor) -> Tensor:
        if self.checkpointing and triggers.ENABLE_CHECKPOINTING:
            return checkpoint(self._forward, x, use_reentrant=False)
        else:
            return self._forward(x)


class ConvEncoder(nn.Module):
    r"""Convolutional encoder with residual blocks and spatial downsampling.

    Parameters
    ----------
    in_channels, out_channels : int
        Numbers of input and output channels.
    hid_channels : sequence of int, optional
        Number of channels at each depth.
    hid_blocks : sequence of int, optional
        Number of residual blocks at each depth.
    kernel_size : int or sequence of int, optional
        Kernel size of the convolutions.
    stride : int or sequence of int, optional
        Downsampling factor at each transition.
    pixel_shuffle : bool, optional
        Whether to downsample by rearranging spatial dimensions into channels.
    ffn_factor : int, optional
        Expansion factor for residual blocks' hidden channels.
    spatial : int, optional
        Number of spatial dimensions.
    patch_size : int or sequence of int, optional
        Initial patch size.
    periodic : bool, optional
        Whether all spatial dimensions use periodic padding.
    periodic_lon : bool, optional
        Whether only longitude uses periodic padding.
    dropout : float or None, optional
        Dropout rate, or None to disable dropout.
    checkpointing : bool, optional
        Whether to use gradient checkpointing.
    identity_init : bool, optional
        Whether to initialize eligible convolutions as identities.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hid_channels: Sequence[int] = (64, 128, 256),
        hid_blocks: Sequence[int] = (3, 3, 3),
        kernel_size: Union[int, Sequence[int]] = 3,
        stride: Union[int, Sequence[int]] = 2,
        pixel_shuffle: bool = True,
        ffn_factor: int = 1,
        spatial: int = 2,
        patch_size: Union[int, Sequence[int]] = 1,
        periodic: bool = False,
        periodic_lon: bool = False,
        dropout: Optional[float] = None,
        checkpointing: bool = False,
        identity_init: bool = True,
    ):
        super().__init__()

        assert len(hid_blocks) == len(hid_channels)

        if isinstance(kernel_size, int):
            kernel_size = [kernel_size] * spatial

        if isinstance(stride, int):
            stride = [stride] * spatial

        if isinstance(patch_size, int):
            patch_size = [patch_size] * spatial

        if periodic_lon:
            assert spatial == 2, "Longitude-only periodic padding requires 2 spatial dimensions."

        kwargs = dict(
            kernel_size=tuple(kernel_size),
            padding=tuple(k // 2 for k in kernel_size),
            padding_mode=("constant", "circular")
            if periodic_lon and not periodic
            else "circular"
            if periodic
            else "zeros",
        )

        self.patch = Patchify(patch_size=patch_size)
        self.descent = nn.ModuleList()

        for i, num_blocks in enumerate(hid_blocks):
            blocks = nn.ModuleList()

            if i > 0:
                if pixel_shuffle:
                    blocks.append(
                        nn.Sequential(
                            Patchify(patch_size=stride),
                            ConvNd(
                                hid_channels[i - 1] * math.prod(stride),
                                hid_channels[i],
                                spatial=spatial,
                                identity_init=identity_init,
                                **kwargs,
                            ),
                        )
                    )
                else:
                    blocks.append(
                        ConvNd(
                            hid_channels[i - 1],
                            hid_channels[i],
                            spatial=spatial,
                            stride=stride,
                            identity_init=identity_init,
                            **kwargs,
                        )
                    )
            else:
                blocks.append(
                    ConvNd(
                        math.prod(patch_size) * in_channels,
                        hid_channels[i],
                        spatial=spatial,
                        **kwargs,
                    )
                )

            for _ in range(num_blocks):
                blocks.append(
                    ResBlock(
                        hid_channels[i],
                        ffn_factor=ffn_factor,
                        spatial=spatial,
                        dropout=dropout,
                        checkpointing=checkpointing,
                        **kwargs,
                    )
                )

            if i + 1 == len(hid_blocks):
                blocks.append(
                    ConvNd(
                        hid_channels[i],
                        out_channels,
                        spatial=spatial,
                        identity_init=identity_init,
                        **kwargs,
                    )
                )

            self.descent.append(blocks)

    def forward(self, x: Tensor) -> Tensor:
        r"""Encode a batch of spatial fields.

        Parameters
        ----------
        x : Tensor
            Input of shape :math:`(B, C_i, L_1, ..., L_N)`.

        Returns
        -------
        Tensor
            Encoded field with ``out_channels`` channels and reduced spatial dimensions.
        """

        x = self.patch(x)

        for blocks in self.descent:
            for block in blocks:
                x = block(x)

        return x


class ConvDecoder(nn.Module):
    r"""Convolutional decoder with residual blocks and spatial upsampling.

    Parameters
    ----------
    in_channels, out_channels : int
        Numbers of input and output channels.
    hid_channels : sequence of int, optional
        Number of channels at each depth.
    hid_blocks : sequence of int, optional
        Number of residual blocks at each depth.
    kernel_size : int or sequence of int, optional
        Kernel size of the convolutions.
    stride : int or sequence of int, optional
        Upsampling factor at each transition.
    pixel_shuffle : bool, optional
        Whether to upsample by rearranging channels into spatial dimensions.
    ffn_factor : int, optional
        Expansion factor for residual blocks' hidden channels.
    spatial : int, optional
        Number of spatial dimensions.
    patch_size : int or sequence of int, optional
        Final unpatching factor.
    periodic : bool, optional
        Whether all spatial dimensions use periodic padding.
    periodic_lon : bool, optional
        Whether only longitude uses periodic padding.
    dropout : float or None, optional
        Dropout rate, or None to disable dropout.
    checkpointing : bool, optional
        Whether to use gradient checkpointing.
    identity_init : bool, optional
        Whether to initialize eligible convolutions as identities.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hid_channels: Sequence[int] = (64, 128, 256),
        hid_blocks: Sequence[int] = (3, 3, 3),
        kernel_size: Union[int, Sequence[int]] = 3,
        stride: Union[int, Sequence[int]] = 2,
        pixel_shuffle: bool = True,
        ffn_factor: int = 1,
        spatial: int = 2,
        patch_size: Union[int, Sequence[int]] = 1,
        periodic: bool = False,
        periodic_lon: bool = False,
        dropout: Optional[float] = None,
        checkpointing: bool = False,
        identity_init: bool = True,
    ):
        super().__init__()

        assert len(hid_blocks) == len(hid_channels)

        if isinstance(kernel_size, int):
            kernel_size = [kernel_size] * spatial

        if isinstance(stride, int):
            stride = [stride] * spatial

        if isinstance(patch_size, int):
            patch_size = [patch_size] * spatial

        if periodic_lon:
            assert spatial == 2, "Longitude-only periodic padding requires 2 spatial dimensions."

        kwargs = dict(
            kernel_size=tuple(kernel_size),
            padding=tuple(k // 2 for k in kernel_size),
            padding_mode=("constant", "circular")
            if periodic_lon and not periodic
            else "circular"
            if periodic
            else "zeros",
        )

        self.unpatch = Unpatchify(patch_size=patch_size)
        self.ascent = nn.ModuleList()

        for i, num_blocks in reversed(list(enumerate(hid_blocks))):
            blocks = nn.ModuleList()

            if i + 1 == len(hid_blocks):
                blocks.append(
                    ConvNd(
                        in_channels,
                        hid_channels[i],
                        spatial=spatial,
                        identity_init=identity_init,
                        **kwargs,
                    )
                )

            for _ in range(num_blocks):
                blocks.append(
                    ResBlock(
                        hid_channels[i],
                        ffn_factor=ffn_factor,
                        spatial=spatial,
                        dropout=dropout,
                        checkpointing=checkpointing,
                        **kwargs,
                    )
                )

            if i > 0:
                if pixel_shuffle:
                    blocks.append(
                        nn.Sequential(
                            ConvNd(
                                hid_channels[i],
                                hid_channels[i - 1] * math.prod(stride),
                                spatial=spatial,
                                identity_init=identity_init,
                                **kwargs,
                            ),
                            Unpatchify(patch_size=stride),
                        )
                    )
                else:
                    blocks.append(
                        nn.Sequential(
                            nn.Upsample(scale_factor=tuple(stride), mode="nearest"),
                            ConvNd(
                                hid_channels[i],
                                hid_channels[i - 1],
                                spatial=spatial,
                                identity_init=identity_init,
                                **kwargs,
                            ),
                        )
                    )
            else:
                blocks.append(
                    ConvNd(
                        hid_channels[i],
                        math.prod(patch_size) * out_channels,
                        spatial=spatial,
                        **kwargs,
                    )
                )

            self.ascent.append(blocks)

    def forward(self, x: Tensor) -> Tensor:
        r"""Decode a batch of spatial fields.

        Parameters
        ----------
        x : Tensor
            Input of shape :math:`(B, C_i, L_1, ..., L_N)`.

        Returns
        -------
        Tensor
            Decoded field with ``out_channels`` channels and enlarged spatial dimensions.
        """

        for blocks in self.ascent:
            for block in blocks:
                x = block(x)

        x = self.unpatch(x)

        return x


class ConvAE(nn.Module):
    r"""Convolutional autoencoder for flattened spatial fields.

    Parameters
    ----------
    encoder, decoder : torch.nn.Module
        Modules transforming padded fields to and from latent fields.
    shape : sequence of int, optional
        Height and width of the input grid.
    resize : int, optional
        Factor used to determine padding and latent grid size.
    saturation : str or None, optional
        Latent saturation function, or None for no saturation.
    saturation_bound : float, optional
        Scale used by bounded saturation functions.
    noise : float, optional
        Standard deviation of noise added to latents before decoding.
    """

    def __init__(
        self,
        encoder: nn.Module,
        decoder: nn.Module,
        shape: Sequence[int] = (721, 1440),
        resize: int = 32,
        saturation: str = "softclip2",
        saturation_bound: float = 5.0,
        noise: float = 0.0,
    ):
        super().__init__()

        self.encoder = encoder
        self.decoder = decoder

        self.shape = shape
        self.resize = resize

        self.saturation = saturation
        self.saturation_bound = saturation_bound
        self.noise = noise

    def description(self):
        # TO IMPROVE
        return "Conv autoencoder"

    def saturate(self, x: Tensor) -> Tensor:
        if self.saturation is None:
            return x
        elif self.saturation == "softclip":
            return x / (1 + abs(x) / self.saturation_bound)
        elif self.saturation == "softclip2":
            return x * torch.rsqrt(1 + torch.square(x / self.saturation_bound))
        elif self.saturation == "tanh":
            return torch.tanh(x / self.saturation_bound) * self.saturation_bound
        elif self.saturation == "asinh":
            return torch.arcsinh(x)
        elif self.saturation == "rmsnorm":
            return x * torch.rsqrt(torch.mean(torch.square(x), dim=1, keepdim=True) + 1e-5)
        else:
            raise ValueError(f"unknown saturation '{self.saturation}'")

    def pad(self, x: Tensor) -> Tensor:
        H, W = self.shape
        f = self.resize
        h, w = -H % f, -W % f + 2 * f

        x = torch.nn.functional.pad(x, pad=(w // 2, w - w // 2, 0, 0), mode="circular")
        x = torch.nn.functional.pad(x, pad=(0, 0, h // 2, h - h // 2), mode="constant")

        return x

    def unpad(self, x: Tensor) -> Tensor:
        H, W = self.shape
        f = self.resize
        h, w = -H % f, -W % f + 2 * f

        if h > 0:
            x = x[..., h // 2 : h // 2 - h, :]

        if w > 0:
            x = x[..., :, w // 2 : w // 2 - w]

        return x

    @property
    def latent_shape(self) -> int:
        H, W = self.shape
        f = self.resize
        h, w = -H % f, -W % f + 2 * f
        h, w = (H + h) // f, (W + w) // f

        latent_channels = self.encoder.descent[-1][-1].out_channels

        return h, w, latent_channels

    def encode(self, x: Tensor, t: Tensor, c: Optional[Tensor] = None) -> Tensor:
        H, W = self.shape
        x = rearrange(x, "... (H W) C -> ... C H W", H=H, W=W)
        x = self.pad(x)
        z = self.encoder(x)
        z = self.saturate(z)
        z = rearrange(z, "... C H W -> ... (H W) C")
        return z

    def decode(self, z: Tensor, t: Tensor, c: Optional[Tensor] = None) -> Tensor:
        H, W, _ = self.latent_shape
        if self.noise > 0:
            z = z + self.noise * torch.randn_like(z)
        z = rearrange(z, "... (H W) C -> ... C H W", H=H, W=W)
        x = self.decoder(z)
        x = self.unpad(x)
        x = rearrange(x, "... C H W -> ... (H W) C")
        return x

    def forward(self, x: Tensor, t: Tensor, c: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        z = self.encode(x, t, c)
        y = self.decode(z, t, c)
        return z, y


def conv_ae(
    in_channels: int,
    lat_channels: int,
    spatial: int = 2,
    # AE
    shape: Sequence[int] = (721, 1440),
    resize: int = 32,
    saturation: str = "softclip2",
    saturation_bound: float = 5.0,
    noise_level: float = 0.0,
    periodic_lon: bool = False,
    # Ignore
    latent_shape: Optional[Tuple] = None,
    name: Optional[str] = None,
    context_channels: Optional[int] = None,
    # Passthrough
    **kwargs,
) -> ConvAE:
    r"""Instantiate a convolutional autoencoder.

    Parameters
    ----------
    in_channels, lat_channels : int
        Numbers of physical input and latent channels.
    spatial : int, optional
        Number of spatial dimensions.
    shape : sequence of int, optional
        Physical grid shape.
    resize : int, optional
        Padding and latent-grid resize factor.
    saturation : str or None, optional
        Latent saturation function.
    saturation_bound : float, optional
        Scale used by bounded saturation functions.
    noise_level : float, optional
        Standard deviation of noise added before decoding.
    periodic_lon : bool, optional
        Whether longitude uses periodic padding.
    latent_shape, name, context_channels : object, optional
        Unused compatibility arguments.
    **kwargs
        Additional arguments passed to the encoder and decoder.

    Returns
    -------
    ConvAE
        Configured autoencoder.
    """

    encoder = ConvEncoder(
        in_channels=in_channels,
        out_channels=lat_channels,
        spatial=spatial,
        periodic_lon=periodic_lon,
        **kwargs,
    )

    decoder = ConvDecoder(
        in_channels=lat_channels,
        out_channels=in_channels,
        spatial=spatial,
        periodic_lon=periodic_lon,
        **kwargs,
    )

    autoencoder = ConvAE(
        encoder,
        decoder,
        shape=shape,
        resize=resize,
        saturation=saturation,
        saturation_bound=saturation_bound,
        noise=noise_level,
    )

    return autoencoder

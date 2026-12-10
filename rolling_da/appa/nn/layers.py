r"""Shared layers and modules."""

__all__ = [
    "ConvNd",
    "LayerNorm",
    "SineEncoding",
    "SineLayer",
    "SirenEmbedding",
    "Patchify",
    "Unpatchify",
]

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from collections.abc import Sequence as SequenceABC
from einops.layers.torch import Rearrange
from torch import Tensor
from torch.utils.checkpoint import checkpoint
from typing import Sequence, Union


class MixedPadConvNd(nn.Module):
    r"""Convolution wrapper with per-dimension padding modes.

    Parameters
    ----------
    conv : torch.nn.Module
        Convolution to apply after padding.
    padding : sequence of int
        Symmetric padding width for each spatial dimension.
    padding_mode : sequence of str
        PyTorch padding mode for each spatial dimension.
    """

    def __init__(
        self,
        conv: nn.Module,
        padding: Sequence[int],
        padding_mode: Sequence[str],
    ):
        super().__init__()

        self.conv = conv
        self.padding = tuple(padding)
        self.padding_mode = tuple(padding_mode)

    @property
    def weight(self):
        return self.conv.weight

    @property
    def bias(self):
        return self.conv.bias

    @property
    def out_channels(self):
        return self.conv.out_channels

    def forward(self, x: Tensor) -> Tensor:
        # Pad dimensions one at a time so latitude can be non-periodic while
        # longitude remains periodic.
        for dim, (pad, mode) in enumerate(zip(reversed(self.padding), reversed(self.padding_mode))):
            if pad == 0:
                continue

            pads = [0] * (2 * len(self.padding))
            pads[2 * dim] = pad
            pads[2 * dim + 1] = pad
            x = F.pad(x, tuple(pads), mode=mode)

        return self.conv(x)


def Linear(in_features: int, out_features: int, identity_init: bool = False, **kwargs):
    r"""Returns a linear layer with identity init option.

    Parameters
    ----------
    in_features, out_features : int
        Numbers of input and output features.
    identity_init : bool, optional
        Whether to initialize the layer near a pseudo-identity.
    **kwargs
        Keyword arguments passed to :class:`torch.nn.Linear`.

    Returns
    -------
    torch.nn.Linear
        Configured linear layer.
    """

    linear = nn.Linear(in_features, out_features, **kwargs)

    if identity_init:
        id_offset = torch.cat(
            [torch.eye(in_features)] * (out_features // in_features)
            + [torch.eye(out_features % in_features, in_features)],
            dim=0,
        )
        linear.weight.data.mul_(1e-2)
        linear.weight.data.add_(id_offset)

    return linear


def ConvNd(
    in_channels: int,
    out_channels: int,
    spatial: int = 2,
    identity_init: bool = False,
    **kwargs,
) -> nn.Module:
    r"""Returns an N-dimensional convolutional layer.

    Parameters
    ----------
    in_channels, out_channels : int
        Numbers of input and output channels.
    spatial : int, optional
        Number of spatial dimensions (1, 2 or 3).
    identity_init : bool, optional
        Whether to initialize the convolution near a pseudo-identity.
    **kwargs
        Keyword arguments passed to the selected PyTorch convolution.

    Returns
    -------
    torch.nn.Module
        Convolution, optionally wrapped for mixed padding.

    Raises
    ------
    NotImplementedError
        If the number of spatial dimensions is unsupported.
    """

    CONVS = {
        1: nn.Conv1d,
        2: nn.Conv2d,
        3: nn.Conv3d,
    }

    if spatial in CONVS:
        Conv = CONVS[spatial]
    else:
        raise NotImplementedError()

    padding = kwargs.get("padding", 0)
    padding_mode = kwargs.get("padding_mode", "zeros")
    mixed_padding = isinstance(padding_mode, SequenceABC) and not isinstance(padding_mode, str)

    if mixed_padding:
        if isinstance(padding, int):
            padding = [padding] * spatial

        kwargs = kwargs.copy()
        kwargs["padding"] = 0
        kwargs.pop("padding_mode")

    conv = Conv(in_channels, out_channels, **kwargs)

    if identity_init:
        kernel_size = conv.weight.shape[2:]
        kernel_center = [k // 2 for k in kernel_size]

        eye = torch.zeros_like(conv.weight.data)

        for i in range(out_channels):
            eye[(i, i % in_channels, *kernel_center)] = 1

        conv.weight.data.mul_(1e-2)
        conv.weight.data.add_(eye)
        if conv.bias is not None:
            conv.bias.data.zero_()

    if mixed_padding:
        return MixedPadConvNd(conv, padding=padding, padding_mode=padding_mode)
    else:
        return conv


class LayerNorm(nn.Module):
    r"""Standardize features along one or more dimensions.

    .. math:: y = \frac{x - \mathbb{E}[x]}{\sqrt{\mathbb{V}[x] + \epsilon}}

    Parameters
    ----------
    dim : int or sequence of int
        Dimensions to standardize.
    eps : float, optional
        Numerical stability term.

    References
    ----------
    .. [1] Lei Ba et al., "Layer Normalization", 2016,
       https://arxiv.org/abs/1607.06450.
    """

    def __init__(self, dim: Union[int, Sequence[int]], eps: float = 1e-5):
        super().__init__()

        self.dim = dim if isinstance(dim, int) else tuple(dim)

        self.register_buffer("eps", torch.as_tensor(eps))

    def extra_repr(self) -> str:
        return f"dim={self.dim}"

    def forward(self, x: Tensor) -> Tensor:
        r"""Standardize the input.

        Parameters
        ----------
        x : Tensor
            Input tensor.

        Returns
        -------
        Tensor
            Standardized tensor with the same shape and dtype as ``x``.
        """

        if x.dtype in (torch.float32, torch.float64):
            x32 = x
        else:
            x32 = x.to(dtype=torch.float32)

        variance, mean = torch.var_mean(x32, dim=self.dim, keepdim=True)

        y32 = (x32 - mean) * torch.rsqrt(variance + self.eps)

        return y32.to(dtype=x.dtype)


class SineEncoding(nn.Module):
    r"""Encode positions using sinusoidal features.

    .. math::
        e_{2i} & = \sin \left( x \times \omega^\frac{-2i}{D} \right) \\
        e_{2i+1} & = \cos \left( x \times \omega^\frac{-2i}{D} \right)

    Parameters
    ----------
    features : int
        Number of embedding features :math:`F`; must be even.
    omega : float, optional
        Base used to construct the frequency scales.

    References
    ----------
    .. [1] Vaswani et al., "Attention Is All You Need", 2017,
       https://arxiv.org/abs/1706.03762.
    """

    def __init__(self, features: int, omega: float = 1e2):
        super().__init__()

        assert features % 2 == 0

        freqs = torch.linspace(0, 1, features // 2, dtype=torch.float64)
        freqs = omega ** (-freqs)

        self.register_buffer("freqs", freqs.to(torch.float32))

    def forward(self, x: Tensor) -> Tensor:
        r"""Encode positions.

        Parameters
        ----------
        x : Tensor
            Positions of shape :math:`(*)`.

        Returns
        -------
        Tensor
            Embeddings of shape :math:`(*, F)`.
        """

        x = x[..., None]

        return torch.cat(
            (
                torch.sin(self.freqs * x),
                torch.cos(self.freqs * x),
            ),
            dim=-1,
        )


class SineLayer(nn.Module):
    r"""Sinusoidal layer adapted from SIREN.

    Parameters
    ----------
    in_features, out_features : int
        Numbers of input and output features.
    is_first : bool, optional
        Whether to use the first-layer weight initialization.
    omega_0 : float, optional
        Frequency multiplier.

    References
    ----------
    .. [1] https://github.com/vsitzmann/siren
    """

    def __init__(self, in_features, out_features, is_first=False, omega_0=30.0):
        super().__init__()
        self.omega_0 = omega_0

        self.in_features = in_features
        self.linear = nn.Linear(in_features, out_features)

        self.init_weights(is_first)

    @torch.no_grad()
    def init_weights(self, is_first):
        if is_first:
            weight_bound = 1 / self.in_features
        else:
            weight_bound = math.sqrt(6 / self.in_features) / self.omega_0

        self.linear.weight.uniform_(-weight_bound, weight_bound)

    def forward(self, x: Tensor) -> Tensor:
        return torch.sin(self.omega_0 * self.linear(x))


class SirenEmbedding(nn.Module):
    r"""Positional embedding based on a SIREN network.

    Parameters
    ----------
    n_pos_features : int
        Number of positional input features.
    channels : int
        Number of hidden and output channels.
    n_layers : int
        Number of additional hidden sine layers.
    checkpointing : bool, optional
        Whether to use gradient checkpointing.

    References
    ----------
    .. [1] "Implicit Neural Representations with Periodic Activation Functions",
       https://arxiv.org/abs/2006.09661.
    .. [2] "Geographic Location Encoding with Spherical Harmonics and Sinusoidal
       Representation Networks", https://arxiv.org/abs/2310.06743.
    """

    def __init__(
        self, n_pos_features: int, channels: int, n_layers: int, checkpointing: bool = False
    ):
        super().__init__()

        layers = []
        layers.append(SineLayer(n_pos_features, channels, is_first=True))
        layers.extend([SineLayer(channels, channels, is_first=False) for _ in range(n_layers)])
        layers.append(nn.Linear(channels, channels))

        self.siren = nn.Sequential(*layers)

        self.checkpointing = checkpointing

    def _forward(self, coords: Tensor) -> Tensor:
        return self.siren(coords)

    def forward(self, coords: Tensor) -> Tensor:
        if self.checkpointing:
            return checkpoint(self._forward, coords, use_reentrant=False)
        else:
            return self._forward(coords)


def Patchify(patch_size: Sequence[int], channel_last: bool = False) -> Rearrange:
    if len(patch_size) == 1:
        (l,) = patch_size
        if channel_last:
            return Rearrange("... C (L l) -> ... L (C l)", l=l)
        else:
            return Rearrange("... C (L l) -> ... (C l) L", l=l)
    elif len(patch_size) == 2:
        h, w = patch_size
        if channel_last:
            return Rearrange("... C (H h) (W w) -> ... H W (C h w)", h=h, w=w)
        else:
            return Rearrange("... C (H h) (W w) -> ... (C h w) H W", h=h, w=w)
    elif len(patch_size) == 3:
        l, h, w = patch_size
        if channel_last:
            return Rearrange("... C (L l) (H h) (W w) -> ... L H W (C l h w)", l=l, h=h, w=w)
        else:
            return Rearrange("... C (L l) (H h) (W w) -> ... (C l h w) L H W", l=l, h=h, w=w)
    elif len(patch_size) == 4:
        l, h, w, z = patch_size
        if channel_last:
            return Rearrange(
                "... C (L l) (H h) (W w) (Z z) -> ... L H W Z (C l h w z)", l=l, h=h, w=w, z=z
            )
        else:
            return Rearrange(
                "... C (L l) (H h) (W w) (Z z) -> ... (C l h w z) L H W Z", l=l, h=h, w=w, z=z
            )
    else:
        raise NotImplementedError()


def Unpatchify(patch_size: Sequence[int], channel_last: bool = False) -> Rearrange:
    if len(patch_size) == 1:
        (l,) = patch_size
        if channel_last:
            return Rearrange("... L (C l) -> ... C (L l)", l=l)
        else:
            return Rearrange("... (C l) L -> ... C (L l)", l=l)
    elif len(patch_size) == 2:
        h, w = patch_size
        if channel_last:
            return Rearrange("... H W (C h w) -> ... C (H h) (W w)", h=h, w=w)
        else:
            return Rearrange("... (C h w) H W -> ... C (H h) (W w)", h=h, w=w)
    elif len(patch_size) == 3:
        l, h, w = patch_size
        if channel_last:
            return Rearrange("... L H W (C l h w) -> ... C (L l) (H h) (W w)", l=l, h=h, w=w)
        else:
            return Rearrange("... (C l h w) L H W -> ... C (L l) (H h) (W w)", l=l, h=h, w=w)
    elif len(patch_size) == 4:
        l, h, w, z = patch_size
        if channel_last:
            return Rearrange(
                "... L H W Z (C l h w z) -> ... C (L l) (H h) (W w) (Z z)", l=l, h=h, w=w, z=z
            )
        else:
            return Rearrange(
                "... (C l h w z) L H W Z -> ... C (L l) (H h) (W w) (Z z)", l=l, h=h, w=w, z=z
            )
    else:
        raise NotImplementedError()

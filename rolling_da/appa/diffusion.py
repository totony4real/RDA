from typing import Callable, NamedTuple

import torch
import torch.nn as nn

from einops import rearrange, reduce
from functools import partial
from torch import Tensor
from torch import distributed as dist

from rolling_da.appa.math import gmres
from rolling_da.appa.nn.triggers import disable_checkpointing, disable_xfa


class Denoiser(nn.Module):
    r"""Denoiser model with EDM-style preconditioning.

    .. math:: d(x_t) \approx E[x | x_t]

    Parameters
    ----------
    backbone : nn.Module
        A noise-conditional network.
    prob_path : ProbabilityPath
        Probability path supplying the preconditioning coefficients.

    References
    ----------
    .. [1] Karras et al., "Elucidating the Design Space of Diffusion-Based
       Generative Models", 2022, https://arxiv.org/abs/2206.00364.
    """

    def __init__(self, backbone: nn.Module, prob_path):
        super().__init__()
        self.backbone = backbone
        self.prob_path = prob_path

    def forward(self, x: Tensor, noise_level: Tensor, **kwargs) -> Tensor:
        r"""Denoise a batch of noisy windows.

        Parameters
        ----------
        x : Tensor
            The noisy tensor.
        noise_level : Tensor
            The standard deviation of the noise of ``x``.
        **kwargs
            Keyword arguments passed to the backbone.

        Returns
        -------
        Tensor
            The denoised ``x``.
        """
        mul = torch.vmap(torch.vmap(torch.mul))

        x_out = self.backbone(mul(self.prob_path.c_in(noise_level), x), self.prob_path.c_noise(noise_level), **kwargs)

        return mul(self.prob_path.c_skip(noise_level), x) + mul(self.prob_path.c_out(noise_level), x_out)


class MMPSTerm(NamedTuple):
    """One MMPS observation ``y ~ N(A x, diag(var_y))`` with its own strength and clip.

    ``A`` maps tensors with shape :math:`(B, D)` to observations with shape
    :math:`(B, M)`; ``y`` has shape :math:`(B, M)` and ``var_y`` shape :math:`()`
    or :math:`(B, M)`. The likelihood score is scaled by ``strength_coefficient``
    and, when ``clip`` is positive, scaled down per sample to an RMS of at most ``clip``.

    Parameters
    ----------
    A : callable
        Observation operator.
    y : Tensor
        Observed values.
    var_y : Tensor
        Observation error variance.
    strength_coefficient : float, optional
        Multiplier for the likelihood correction.
    clip : float, optional
        Maximum per-sample correction RMS; nonpositive values disable clipping.
    """

    A: Callable[[Tensor], Tensor]
    y: Tensor
    var_y: Tensor
    strength_coefficient: float = 1.
    clip: float = 0.


class MMPSDenoiser(nn.Module):
    r"""Create an MMPS denoiser module in EDM-normalized coordinates.

    The input follows :math:`x_\sigma = x_0 + \sigma \epsilon`, where
    ``noise_level`` is the noise-to-signal ratio :math:`\sigma`. The wrapped
    denoiser estimates :math:`E[x_0 \mid x_\sigma]`.

    Parameters
    ----------
    denoiser : Denoiser
        A Gaussian denoiser.
    terms : sequence of MMPSTerm
        The observations. Each term is solved separately at the same clean
        estimate, with its own strength and clip, and the guided corrections
        add: the terms are treated as independent given :math:`x_\sigma`.
        Terms without observations or with zero strength are skipped; with
        none left, the denoiser is unconditioned.
    tweedie_covariance : bool, optional
        Whether to use the Tweedie covariance formula. If false, use
        the Gaussian-prior posterior covariance, with the EDM
        :math:`\sigma_\mathrm{data}` taken from the denoiser's probability
        path.
    iterations : int, optional
        The number of solver iterations.

    References
    ----------
    .. [1] Rozet et al., "Learning Diffusion Priors from Observations by
       Expectation Maximization", 2024, https://arxiv.org/abs/2405.13712.
    """

    def __init__(
        self,
        denoiser: Denoiser,
        terms,
        tweedie_covariance: bool = True,
        iterations: int = 1,
    ):
        super().__init__()

        self.denoiser = denoiser
        self.terms = tuple(
            MMPSTerm(term.A, torch.as_tensor(term.y), torch.as_tensor(term.var_y), *term[3:])
            for term in terms
        )
        self.tweedie_covariance = tweedie_covariance

        self.solve = partial(gmres, iterations=iterations)

    def forward(
        self,
        x: Tensor,
        noise_level: Tensor,
        **kwargs,
    ):
        terms = [
            term for term in self.terms
            if term.y.numel() and term.strength_coefficient != 0
        ]
        if not terms:
            return self.denoiser(x, noise_level, **kwargs)  # Unconditioned blanket.

        noise_variance = noise_level.square()
        data_variance = self.denoiser.prob_path.data_std**2
        posterior_variance = (
            data_variance * noise_variance / (data_variance + noise_variance)
        )

        def multiply_leading(value, target):
            multiply = torch.mul
            for _ in range(value.ndim):
                multiply = torch.vmap(multiply)
            return multiply(value, target)

        with torch.enable_grad():
            x = x.detach().requires_grad_()
            x_hat = self.denoiser(x, noise_level, **kwargs)

        # arXiv:2405.13712 (MMPS), used by Appa Sec. 3.3 Eq. (8): covariance uses
        # either Tweedie's scaled d x_hat / d x_t or the Gaussian posterior proxy.
        # fmt: off
        if self.tweedie_covariance:
            def cov_x(v):
                covariance_v = torch.autograd.grad(x_hat, x, v, retain_graph=True)[0]
                return multiply_leading(noise_variance, covariance_v)
        else:
            def cov_x(v):
                return multiply_leading(posterior_variance, v)
        # fmt: on

        guided = x_hat
        for index, term in enumerate(terms):
            with torch.enable_grad():
                y_hat = term.A(x_hat)

            def A(v, operator=term.A):
                with (
                    disable_xfa(),
                    disable_checkpointing(),
                ):  # jvp incompatible with xformers and checkpointing
                    return torch.func.jvp(operator, (x_hat.detach(),), (v,))[1]

            def At(v, y_hat=y_hat):
                return torch.autograd.grad(y_hat, x_hat, v, retain_graph=True)[0]

            def cov_y(v, var_y=term.var_y, A=A, At=At):
                return var_y * v + A(cov_x(At(v)))

            # arXiv:2306.10574 (SDA): posterior score = prior score + likelihood score;
            # Appa Sec. 3.3 Eq. (6-8) applies this in latent space with MMPS guidance.
            grad = term.y - y_hat
            grad = self.solve(A=cov_y, b=grad)
            # Later terms still need the graph through x_hat.
            likelihood_score = torch.autograd.grad(
                y_hat, x, grad, retain_graph=index + 1 < len(terms),
            )[0]

            if term.clip > 0:
                rms = reduce(likelihood_score.square(), 'B T ... -> B', 'mean').sqrt().clamp(min=1e-5)
                likelihood_score = multiply_leading((term.clip / rms).clamp(max=1), likelihood_score)

            guided = guided + term.strength_coefficient * multiply_leading(noise_variance, likelihood_score)
        return guided


class DistributedOverlappingTrajectoryDenoiser(nn.Module):
    """Denoise a channel-last trajectory by distributing temporal blankets.

    Parameters
    ----------
    denoiser : callable
        Denoiser applied independently to each blanket.
    blanket_size : int
        Number of frames in a blanket.
    blanket_stride : int
        Distance between blanket starts, from one to ``blanket_size``.
    rank : int, optional
        Global rank of this process.
    world_size : int, optional
        Number of ranks sharing the blankets.
    all_gather : callable or None, optional
        Gather operation returning a ``(world_size, ...)`` stack; required
        when ``world_size`` exceeds one.

    Raises
    ------
    ValueError
        If the blanket sizes are invalid or a distributed run has no gather operation.
    """

    def __init__(self, denoiser, blanket_size, blanket_stride, *, rank=0, world_size=1, all_gather=None):
        """Initialize the distributed blanket denoiser.

        Parameters
        ----------
        denoiser : callable
            Denoiser applied independently to each blanket.
        blanket_size : int
            Number of frames in a blanket.
        blanket_stride : int
            Distance between blanket starts.
        rank : int, optional
            Global rank of this process.
        world_size : int, optional
            Number of ranks sharing the blankets.
        all_gather : callable or None, optional
            Gather operation returning a ``(world_size, ...)`` stack, such as
            ``LightningModule.all_gather``; required for multiple ranks.

        Raises
        ------
        ValueError
            If ``blanket_size`` is not positive, ``blanket_stride`` is not between one
            and ``blanket_size``, or blankets are spread across ranks without
            ``all_gather``.
        """
        super().__init__()
        if world_size > 1 and all_gather is None:
            raise ValueError('Spreading blankets across ranks needs all_gather')
        self.rank = rank
        self.world_size = world_size
        self.all_gather = all_gather
        if blanket_size < 1:
            raise ValueError('blanket_size must be positive')
        if not 0 < blanket_stride <= blanket_size:
            raise ValueError('blanket_stride must be between one and blanket_size')
        self.denoiser = denoiser
        self.blanket_size = blanket_size
        self.blanket_stride = blanket_stride

    def forward(self, x, noise_level, *, date):
        if x.ndim != 5:
            raise ValueError('trajectory must have shape (B, T, H, W, C)')
        if noise_level.shape != x.shape[:2]:
            raise ValueError('noise_level must have shape (B, T)')
        if date.shape[:2] != x.shape[:2]:
            raise ValueError('date must have shape (B, T, ...)')
        frame_count = x.shape[1]
        if frame_count < self.blanket_size:
            raise ValueError('trajectory is shorter than one blanket')
        if (frame_count - self.blanket_size) % self.blanket_stride:
            raise ValueError('trajectory length does not fit complete blankets')

        blanket_count = (
            (frame_count - self.blanket_size) // self.blanket_stride + 1
        )
        rank, world_size = self.rank, self.world_size
        assignments = torch.arange(blanket_count).tensor_split(world_size)
        local_ids = assignments[rank].tolist()

        local_outputs = []
        for blanket_id in local_ids:
            start = blanket_id * self.blanket_stride
            stop = start + self.blanket_size
            output = self.denoiser(
                x[:, start:stop],
                noise_level[:, start:stop],
                date=date[:, start:stop],
                blanket_id=blanket_id,
            )
            local_outputs.append(output.detach())

        max_local_count = max(len(assignment) for assignment in assignments)
        padded = x.new_zeros(
            x.shape[0], max_local_count, self.blanket_size, *x.shape[2:]
        )
        if local_outputs:
            padded[:, :len(local_outputs)] = torch.stack(local_outputs, dim=1)

        if world_size > 1:
            gathered = list(self.all_gather(padded).unbind(0))
        else:
            gathered = [padded]
        blankets = torch.cat([
            rank_outputs[:, :len(assignment)]
            for rank_outputs, assignment in zip(gathered, assignments)
            if len(assignment)
        ], dim=1)

        if blanket_count == 1:
            return blankets[:, 0]
        overlap = self.blanket_size - self.blanket_stride
        left = overlap // 2
        right = left + self.blanket_stride
        segments = [blankets[:, 0, :right]]
        segments.extend(blankets[:, 1:-1, left:right].unbind(1))
        segments.append(blankets[:, -1, left:])
        return torch.cat(segments, dim=1)

import torch
import torch.nn as nn

from rolling_da.appa.diffusion import Denoiser
from rolling_da.prob_path import ElucidatedSchedule


class RecordingBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.x = None
        self.noise = None

    def forward(self, x, noise, **kwargs):
        self.x = x
        self.noise = noise
        return torch.ones_like(x)


def test_denoiser_uses_canonical_edm_preconditioning():
    backbone = RecordingBackbone()
    denoiser = Denoiser(backbone, ElucidatedSchedule(data_std=2.0))
    x = torch.full((1, 2, 1, 1, 1), 3.0)
    sigma = torch.tensor([[0.5, 4.0]])

    result = denoiser(x, sigma)

    denominator = sigma.square() + 4
    c_skip = 4 / denominator
    c_out = 2 * sigma / denominator.sqrt()
    c_in = 1 / denominator.sqrt()
    assert torch.allclose(
        backbone.x,
        c_in[..., None, None, None] * x,
    )
    assert torch.allclose(backbone.noise, torch.log(sigma) / 4)
    assert torch.allclose(
        result,
        c_skip[..., None, None, None] * x + c_out[..., None, None, None],
    )

import json
import h5py
import numpy as np
import pytest
import torch
from rda_sqg.model import build, load
from rda_sqg.observations import load_cache, operator, operator_jvp
from rda_sqg.prepare_data import make_observations
from rda_sqg.evaluate import startup


@pytest.mark.parametrize("mode", ["linear", "square_scaled", "arctan"])
def test_observation_derivative(mode):
    x = torch.randn(3, 4, requires_grad=True)
    v = torch.randn_like(x)
    _, exact = torch.autograd.functional.jvp(lambda z: operator(z, mode), x, v)
    torch.testing.assert_close(operator_jvp(x, v, mode), exact)


def test_checkpoint(tmp_path):
    cfg = {
        "window": 9,
        "commit_index": 4,
        "dim": 8,
        "dim_mults": [1, 2, 2],
        "attn_dim_head": 8,
        "attn_heads": 1,
        "beta": 0.0,
    }
    sde = build(cfg)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    torch.save(sde.eps.state_dict(), tmp_path / "state.pth")
    loaded, _ = load(tmp_path)
    for key, value in sde.eps.state_dict().items():
        torch.testing.assert_close(
            loaded.base.eps.state_dict()[key], value, rtol=0, atol=0
        )


def test_startup_and_cache(tmp_path):
    truth = torch.randn(8, 2, 64, 64)
    config = {
        "obs_mode": "arctan",
        "obs_fraction": 0.25,
        "obs_mask_seed": 42,
        "sigma_obs_physical": 0.01,
        "length": 8,
    }
    path = tmp_path / "valid.h5"
    cache = tmp_path / "observations.npz"
    with h5py.File(path, "w") as f:
        f["x"] = truth[None].numpy()
    make_observations(path, cache, config, [0])
    mask, y = load_cache(cache, 0, config, "cpu")
    assert mask.sum() == 1024 and y.shape == (8, 2048)
    wrong = dict(config, sigma_obs_physical=1.0)
    with pytest.raises(ValueError):
        load_cache(cache, 0, wrong, "cpu")
    before = torch.get_rng_state()
    a = startup(truth, 9, 20, 3.0, 42, 8.14285659790039, "cpu")
    assert torch.equal(before, torch.get_rng_state())
    assert a.shape == (20, 9, 8192)
    torch.testing.assert_close(a[:, 0], a[:, 8], rtol=0, atol=0)
    assert not torch.equal(a[0], a[1])

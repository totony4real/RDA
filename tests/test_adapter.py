import json
import h5py
import numpy as np
import torch
from rda_l63.model import build, load
from rda_l63.dynamics import prior, preprocess, postprocess, transition
from rda_l63.prepare_data import observations
from rda_l63.evaluate import sample


def test_checkpoint_and_startup(tmp_path):
    cfg = {
        "window": 5,
        "commit_index": 2,
        "embedding": 4,
        "width": 16,
        "depth": 1,
        "beta": 0.5,
    }
    sde = build(cfg)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    torch.save(sde.eps.state_dict(), tmp_path / "state_best.pth")
    loaded, _ = load(tmp_path)
    for key, value in sde.eps.state_dict().items():
        torch.testing.assert_close(loaded.eps.state_dict()[key], value, rtol=0, atol=0)
    settings = {
        "stride": 1,
        "steps": 2,
        "gamma": 0.03,
        "guidance_scale": 0,
        "guidance_clip": 0,
    }
    torch.manual_seed(1)
    out = sample(loaded, torch.zeros(8, 1), settings, length=8, members=4)
    assert out.shape == (4, 8, 3) and torch.isfinite(out).all()


def test_normalization_and_stochastic_transition():
    x = prior(4)
    torch.testing.assert_close(postprocess(preprocess(x)), x)
    torch.manual_seed(1)
    a = transition(x)
    torch.manual_seed(2)
    b = transition(x)
    assert not torch.equal(a, b)


def test_observation_cache(tmp_path):
    x = np.ones((3, 1000, 3), dtype=np.float32)
    data = tmp_path / "test.h5"
    out = tmp_path / "obs.h5"
    with h5py.File(data, "w") as f:
        f["x"] = x
    observations(data, out, 0)
    with h5py.File(out) as f:
        y = f["hi"][:]
    expected = np.random.RandomState(0).normal(x[:, :, :1] ** 2, 17 / 64)
    np.testing.assert_array_equal(y, expected)

"""Run RDA on held-out Lorenz-63 trajectories and score it against a particle filter."""

import argparse
import json
from pathlib import Path
import h5py
import torch
from rda import RollingFilter, mmps
from rda.metrics import energy_score, sliced_energy_distance
from lorenz import prior, preprocess, postprocess
from model import load

SIGMA_OBS = 17 / 64  # noise of y = x_1^2 in normalized units (17 in physical units)


def guidance(gamma):
    """MMPS guidance for y = x_1^2 + noise. `gamma` inflates the noise variance."""
    variance = SIGMA_OBS**2 + gamma
    jitter = 1e-4 * (variance + 1)

    def apply(sde, x, t, observations):
        slots = sorted(observations)
        y = torch.cat([observations[s] for s in slots]).expand(len(x), -1)
        observe = lambda clean: clean[:, slots, 0].square()
        jvp = lambda clean, v: 2 * clean[:, slots, 0] * v[:, slots, 0]
        return mmps(
            sde, x, t, observe, y, variance, jvp, solver="dense", jitter=jitter
        )

    return apply


def sample(sde, y, config, device):
    """Filter one trajectory given its observations y: [length, 1].
    Returns the ensemble [length, members, 3] in normalized units."""
    filt = RollingFilter(
        sde,
        config["steps"],
        guidance(config["gamma"]),
        config["guidance_scale"],
        config["guidance_clip"],
        config["passes"],
    )
    h, length = sde.history, config["length"]
    # Every member starts from a draw of the prior, repeated over the window.
    start = preprocess(prior(config["members"]).to(device))
    window = start[:, None].expand(-1, sde.window, -1)
    x = sde.noise(window, filt.times(window, 0.0))
    frames = [x[:, i] for i in range(h + 1)]
    observations = {n: y[n] for n in range(0, length, config["stride"])}
    x = filt.advance(x)
    frames += [frame for _, frame in filt.run(x, observations, h + 1, length)]
    return torch.stack(frames)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--test-h5", type=Path, required=True)
    p.add_argument("--observations", type=Path, required=True)
    p.add_argument("--pf-reference", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--samples", default="1,2,3,4,5,6,7,8,9")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()

    config = json.loads(a.config.read_text())
    length, burn_in = config["length"], config["burn_in"]
    a.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(config["seed"])
    sde = load(a.checkpoint, a.device)
    with h5py.File(a.test_h5) as f:
        truth = postprocess(torch.from_numpy(f["x"][:, :length]))
    with h5py.File(a.observations) as f:
        y = torch.from_numpy(f["hi"][:]).float().to(a.device)
    with h5py.File(a.pf_reference) as f:
        quantiles = torch.from_numpy(f["quantiles"][:, :length])
        levels = torch.from_numpy(f["quantile_levels"][:])

    rows = []
    for i in map(int, a.samples.split(",")):
        ensemble = postprocess(sample(sde, y[i], config, a.device)).cpu()
        sed = sliced_energy_distance(ensemble[burn_in:], quantiles[i, burn_in:], levels)
        es = energy_score(ensemble[burn_in:], truth[i, burn_in:])
        rows.append({"sample": i, "sed": sed.mean().item(), "es": es.mean().item()})
        torch.save({"ensemble": ensemble, "truth": truth[i]}, a.output / f"sample_{i}.pt")
        print(rows[-1], flush=True)

    summary = {"per_sample": rows, "config": config}
    for metric in ("sed", "es"):
        values = torch.tensor([row[metric] for row in rows])
        summary[metric + "_mean"] = values.mean().item()
        summary[metric + "_std"] = values.std().item() if len(rows) > 1 else 0.0
    (a.output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print({k: v for k, v in summary.items() if k.endswith(("mean", "std"))})


if __name__ == "__main__":
    main()

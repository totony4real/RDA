"""Evaluate selected RDA L63 settings; no tuning or baseline code."""

import argparse
import json
from pathlib import Path
import time
import h5py
import numpy as np
import torch
from rda import forward_noise, RollingFilter, mmps
from rda.metrics import compute_sed, compute_energy_score
from .model import load
from .dynamics import prior, preprocess, postprocess


def guidance(gamma, sigma_obs=0.265625):
    def apply(sde, x, t, observations):
        slots = sorted(observations)

        def prediction(z):
            return torch.cat(
                [z[:, slot, 0].square().unsqueeze(1) for slot in slots], dim=1
            )

        def jvp(z, v):
            return torch.cat(
                [(2 * z[:, slot, 0] * v[:, slot, 0]).unsqueeze(1) for slot in slots],
                dim=1,
            )

        target = torch.cat(
            [
                observations[slot].to(x).reshape(1, 1).expand(x.shape[0], 1)
                for slot in slots
            ],
            dim=1,
        )
        jitter = max(1e-6, 1e-4 * (sigma_obs**2 + gamma + 1))
        return mmps(
            sde,
            x,
            t,
            prediction,
            target,
            jvp,
            sigma_obs**2 + gamma,
            solver="dense",
            jitter=jitter,
            skip_nonfinite=True,
        )

    return apply


def sample(sde, y, config, length=1000, members=512, callback=None):
    device, dtype = sde.device.device, sde.device.dtype
    initial = preprocess(prior(members).to(device=device, dtype=dtype))
    repeated = initial[:, None, :].expand(-1, sde.shape[0], -1)
    x = forward_noise(
        sde, repeated, sde.local_times(0.0, batch=members, dtype=dtype, device=device)
    )
    c = sde.commit_index
    frames = [x[:, i].detach().clone() for i in range(min(c + 1, length))]
    obs = {i * config["stride"]: value for i, value in enumerate(y)}
    engine = RollingFilter(
        sde,
        steps=config["steps"],
        guidance=guidance(config["gamma"]),
        guidance_scale=config["guidance_scale"],
        guidance_clip=config["guidance_clip"],
        passes=config.get("renoise_denoise_passes", 1),
    )
    if length > c + 1:
        frames.extend(
            ensemble
            for _, ensemble in engine.run(
                x, obs, c + 1, length, shift_first=True, callback=callback
            )
        )
    return torch.stack(frames, dim=1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--test-h5", type=Path, required=True)
    p.add_argument("--observations", type=Path, required=True)
    p.add_argument("--pf-reference", type=Path, required=True)
    p.add_argument("--samples", default="1,2,3,4,5,6,7,8,9")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--length", type=int, default=1000)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    cfg = json.loads(a.config.read_text())
    torch.manual_seed(cfg["seed"])
    sde, _ = load(a.checkpoint, a.device)
    samples = [int(v) for v in a.samples.split(",")]
    with h5py.File(a.test_h5) as f:
        truth = postprocess(torch.from_numpy(f["x"][:, : a.length]).float())
    with h5py.File(a.observations) as f:
        y = torch.from_numpy(f[cfg["observation_key"]][:, :: cfg["stride"]]).float()
    with h5py.File(a.pf_reference) as f:
        q = torch.from_numpy(f["quantiles"][:]).float()
        levels = torch.from_numpy(f["quantile_levels"][:]).float()
        indices = f["sample_indices"][:] if "sample_indices" in f else np.arange(len(q))
    lookup = {int(n): i for i, n in enumerate(indices)}
    rows = []
    for index in samples:
        started = time.perf_counter()
        ens = postprocess(
            sample(sde, y[index].to(a.device), cfg, a.length, cfg["n_ensemble"])
        ).cpu()
        sed = compute_sed(
            ens, q[lookup[index], : a.length], levels, burn_in=cfg["burn_in"]
        )["sed_mean"]
        es = compute_energy_score(ens, truth[index], burn_in=cfg["burn_in"])["es_mean"]
        row = {
            "sample": index,
            "sed": sed,
            "es": es,
            "seconds": time.perf_counter() - started,
        }
        torch.save(
            {"ensemble": ens, "truth": truth[index], "sample": index, "config": cfg},
            a.output / f"sample_{index}.pt",
        )
        rows.append(row)
        print(json.dumps(row), flush=True)
    summary = {"per_sample": rows, "config": cfg}
    for metric in ("sed", "es"):
        values = torch.tensor([r[metric] for r in rows])
        summary[metric + "_mean"] = values.mean().item()
        summary[metric + "_std"] = values.std().item() if len(rows) > 1 else 0.0
    (a.output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()

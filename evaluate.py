"""Run RDA on held-out SQG trajectories and report RMSE and CRPS."""

import argparse
import json
from pathlib import Path
import h5py
import numpy as np
import torch
from tqdm import tqdm
from rda import RollingFilter, mmps, spatial_lowpass
from rda.metrics import rmse, fair_crps
from model import load, RAW_TO_PHYSICAL, SCALE, SIGMA_TRAIN
from observations import load as load_observations, operator, operator_jvp

FIELD = (2, 64, 64)


def initial_ensemble(truth, members, sigma, seed):
    """The first true state plus Gaussian noise of standard deviation sigma,
    [members, 2, 64, 64] in physical units."""
    # Add noise in raw units before conversion, as in the original experiment.
    noise = np.random.RandomState(seed).normal(
        scale=sigma / RAW_TO_PHYSICAL, size=(members, *truth.shape)
    )
    return (truth * SIGMA_TRAIN + torch.from_numpy(noise).float()) * RAW_TO_PHYSICAL


def guidance(mask, config):
    """MMPS guidance for observations of the masked grid points."""
    mode, variance = config["obs_mode"], config["sigma_obs"] ** 2

    def apply(sde, x, t, observations):
        slots = sorted(observations)
        y = torch.cat([observations[s] for s in slots]).expand(len(x), -1)

        def observed(window):  # [batch, L, 2*64*64] -> values at the observed points
            return window.unflatten(-1, FIELD)[:, slots][..., mask].flatten(1)

        observe = lambda clean: operator(observed(clean), mode)
        jvp = lambda clean, v: operator_jvp(observed(clean), observed(v), mode)
        return mmps(
            sde, x, t, observe, y, variance, jvp, iterations=config["gmres_iterations"]
        )

    return apply


def lowpass(config):
    """Low-pass filter for the guidance correction. Its cutoff stays at `start`
    for the first `warmup` fraction of the denoising steps, then rises to `end`."""
    if config["lowpass"] is None:
        return None
    start, end = config["lowpass"]["start"], config["lowpass"]["end"]
    warmup, power = config["lowpass"]["warmup"], config["lowpass"]["power"]

    def apply(correction, progress):
        ramp = min(max((progress - warmup) / (1 - warmup), 0.0), 1.0) ** power
        return spatial_lowpass(correction, start + (end - start) * ramp, FIELD)

    return apply


def sample(sde, truth, mask, y, config, seed, device):
    """Filter one trajectory given its observations y: [length, M]. `truth` is
    the first true state (normalized), used for the initial ensemble. Returns
    the ensemble [length - H, members, 2, 64, 64] in physical units, from frame H on."""
    filt = RollingFilter(
        sde,
        config["steps"],
        guidance(mask, config),
        config["guidance_scale"],
        config["guidance_clip"],
        lowpass=lowpass(config),
    )
    start = initial_ensemble(truth, config["members"], config["init_sigma"], seed)
    window = start.to(device).flatten(1)[:, None].expand(-1, sde.window, -1)
    x = sde.noise(window, filt.times(window, filt.t_start))
    observations = dict(enumerate(y))
    run = filt.run(x, observations, sde.history, config["length"])
    total = config["length"] - sde.history
    return torch.stack(
        [frame.unflatten(-1, FIELD).cpu() for _, frame in tqdm(run, total=total, leave=False)]
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True, help="normalized trajectories")
    p.add_argument("--observations", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--trajectories", default="3,4,5,6,7,8,9,10,11,12")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()

    config = json.loads(a.config.read_text())
    tail = config["metrics_tail"]
    a.output.mkdir(parents=True, exist_ok=True)
    sde = load(a.checkpoint, a.device)
    rows = []
    for index in map(int, a.trajectories.split(",")):
        seed = config["seed"] * 10000 + index
        torch.manual_seed(seed)
        with h5py.File(a.data) as f:
            truth = torch.from_numpy(f["x"][index, : config["length"]]).float()
        mask, y = load_observations(a.observations, index, a.device)
        ensemble = sample(sde, truth[0], mask, y, config, seed, a.device)
        truth = truth[sde.history :] * SCALE
        rows.append(
            {
                "trajectory": index,
                "rmse": rmse(ensemble, truth)[-tail:].mean().item(),
                "crps": fair_crps(ensemble, truth)[-tail:].mean().item(),
            }
        )
        torch.save(
            {"ensemble": ensemble, "truth": truth, "start": sde.history},
            a.output / f"traj_{index}.pt",
        )
        print(rows[-1], flush=True)

    summary = {"per_trajectory": rows, "config": config}
    for metric in ("rmse", "crps"):
        values = np.array([row[metric] for row in rows])
        summary[metric + "_mean"] = float(values.mean())
        summary[metric + "_std"] = float(values.std())
    (a.output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print({k: v for k, v in summary.items() if k.endswith(("mean", "std"))})


if __name__ == "__main__":
    main()

"""SQG paper evaluation with saved observations, without tuning dependencies."""

import argparse
import json
from pathlib import Path
import time
import numpy as np
import h5py
import torch
from tqdm import tqdm
from rda import RollingFilter, forward_noise, mmps, LowpassSchedule
from rda.metrics import rmse, fair_crps
from .model import load, SCALEFACT
from .observations import load_cache, operator, operator_jvp


def startup(truth, window, members, sigma, seed, scale, device):
    raw_per_normalized = float(scale) / float(SCALEFACT)
    truth_raw = truth[0].detach().cpu().numpy().astype(np.float32) * np.float32(
        raw_per_normalized
    )
    rng = np.random.RandomState(seed)
    noise = rng.normal(
        scale=float(sigma) / float(SCALEFACT), size=(members,) + truth_raw.shape
    ).astype(np.float32)
    guess = torch.from_numpy((truth_raw[None] + noise) * np.float32(SCALEFACT)).to(
        device=device, dtype=torch.float32
    )
    return (
        guess[:, None]
        .expand(-1, window, -1, -1, -1)
        .clone()
        .reshape(members, window, -1)
    )


def guidance(mask, config):
    def apply(sde, x, t, observations):
        slots = sorted(observations)
        b = x.shape[0]

        def prediction(z):
            frames = z.reshape(b, z.shape[1], 2, 64, 64)
            return torch.cat(
                [
                    operator(frames[:, slot, :, mask], config["obs_mode"]).reshape(
                        b, -1
                    )
                    for slot in slots
                ],
                dim=1,
            )

        def jvp(z, v):
            frames = z.reshape(b, z.shape[1], 2, 64, 64)
            vec = v.reshape_as(frames)
            return torch.cat(
                [
                    operator_jvp(
                        frames[:, slot, :, mask],
                        vec[:, slot, :, mask],
                        config["obs_mode"],
                    ).reshape(b, -1)
                    for slot in slots
                ],
                dim=1,
            )

        target = torch.cat(
            [observations[slot].unsqueeze(0).expand(b, -1) for slot in slots], dim=1
        )
        noise = torch.full_like(target, float(config["sigma_obs_physical"] ** 2))
        return mmps(
            sde,
            x,
            t,
            prediction,
            target,
            jvp,
            noise,
            solver="gmres",
            iterations=config["mmps_solver_iters"],
        )

    return apply


def sample(
    sde, truth, mask, y, config, seed, length=None, progress=True, callback=None
):
    members = config["n_particles"]
    length = length or config["length"]
    scale = float(sde._physical_scale.cpu())
    clean = startup(
        truth,
        sde.shape[0],
        members,
        config["startup_init_sigma_phys"],
        seed,
        scale,
        sde.device.device,
    )
    t_start = 1.0 / (sde.shape[0] - sde.commit_index)
    initial = forward_noise(
        sde,
        clean,
        sde.local_times(t_start, batch=members, device=clean.device, dtype=clean.dtype),
    )
    lp = LowpassSchedule(
        config["lowpass_schedule"],
        config["mmps_lowpass_frac"],
        config["lowpass_start"],
        config["lowpass_end"],
        config["lowpass_warmup_frac"],
        config["lowpass_schedule_alpha"],
    )
    filt = RollingFilter(
        sde,
        config["steps"],
        guidance(mask, config),
        config["guidance_scale"],
        config["guidance_clip"],
        lp,
        (2, 64, 64),
        config.get("passes", 1),
    )
    gen = filt.run(
        initial,
        {i: v for i, v in enumerate(y)},
        sde.commit_index,
        length,
        callback=callback,
    )
    if progress:
        gen = tqdm(gen, total=length - sde.commit_index, desc="RDA SQG", leave=False)
    return torch.stack([frame.reshape(members, 2, 64, 64).cpu() for _, frame in gen])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True, help="Normalized valid.h5")
    p.add_argument("--observations", type=Path, required=True)
    p.add_argument("--trajectories", default="3,4,5,6,7,8,9,10,11,12")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    cfg = json.loads(a.config.read_text())
    rows = []
    for index in map(int, a.trajectories.split(",")):
        seed = cfg["seed"] * 10000 + index
        torch.manual_seed(seed)
        np.random.seed(seed)
        sde, _ = load(a.checkpoint, a.device)
        scale = float(sde._physical_scale.cpu())
        with h5py.File(a.data) as f:
            truth = torch.from_numpy(f["x"][index, : cfg["length"]]).float()
        mask, y = load_cache(a.observations, index, cfg, a.device)
        started = time.perf_counter()
        post = sample(sde, truth, mask, y, cfg, seed)
        target = truth[sde.commit_index :]
        # Score in normalized units first, as in the original evaluator.
        r = rmse(post / scale, target)
        c = fair_crps(post / scale, target)
        tail = cfg["metrics_tail"]
        row = {
            "traj_index": index,
            "rmse_mean": float(r[-tail:].mean()) * scale,
            "crps_mean": float(c[-tail:].mean()) * scale,
            "seconds": time.perf_counter() - started,
        }
        rows.append(row)
        torch.save(
            {
                "pred_phys": post,
                "truth_phys": target * scale,
                "traj_index": index,
                "global_start": sde.commit_index,
                "obs_mask": mask.cpu(),
                "y_obs": y.cpu(),
                "rmse_ts_phys": r * scale,
                "crps_ts_phys": c * scale,
                "config": cfg,
            },
            a.output / f"traj_{index}.pt",
        )
        print(json.dumps(row), flush=True)
    summary = {"per_traj": rows, "config": cfg, "units": "physical"}
    for metric in ("rmse", "crps"):
        values = np.asarray([r[metric + "_mean"] for r in rows])
        summary[metric + "_mean"] = float(values.mean())
        summary[metric + "_std"] = float(values.std())
    (a.output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()

"""RDA-only SQG state snapshots, metric traces and member-averaged spectra."""

import argparse
from pathlib import Path
import numpy as np
import torch


def spectrum(frames):
    f = np.fft.fft2(frames, axes=(-2, -1))
    power = (np.abs(f) ** 2).mean(axis=0) if f.ndim == 3 else np.abs(f) ** 2
    k = np.fft.fftfreq(frames.shape[-1]) * frames.shape[-1]
    radius = np.sqrt(k[:, None] ** 2 + k[None, :] ** 2).astype(int)
    return np.bincount(radius.ravel(), weights=power.ravel()) / np.maximum(
        np.bincount(radius.ravel()), 1
    )


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prediction", type=Path)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--frame", type=int, default=99)
    p.add_argument("--channel", type=int, default=0)
    p.add_argument("--member", type=int, default=0)
    a = p.parse_args()
    d = torch.load(a.prediction, map_location="cpu", weights_only=True)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    t = a.frame - d["global_start"]
    c = a.channel
    ens = d["pred_phys"]
    truth = d["truth_phys"]
    if not (
        0 <= t < len(ens) and 0 <= c < ens.shape[2] and 0 <= a.member < ens.shape[1]
    ):
        p.error("Requested frame, channel or member is outside the saved ensemble")
    fields = [
        truth[t, c],
        ens[t, :, c].mean(0),
        ens[t, a.member, c],
        ens[t, :, c].std(0),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3))
    vmax = max(float(f.abs().max()) for f in fields[:3])
    for i, (ax, f, title) in enumerate(
        zip(axes, fields, ["Truth", "RDA mean", "RDA member", "RDA spread"])
    ):
        image = ax.imshow(
            f,
            cmap="RdBu_r" if i < 3 else "viridis",
            vmin=-vmax if i < 3 else 0,
            vmax=vmax if i < 3 else None,
        )
        ax.set_title(title)
        ax.set_axis_off()
        fig.colorbar(image, ax=ax, fraction=0.045)
    fig.tight_layout()
    fig.savefig(a.output_dir / "states.pdf")
    plt.close(fig)
    from rda.metrics import rmse, fair_crps

    r = d.get("rmse_ts_phys")
    pcrps = d.get("crps_ts_phys")
    if r is None:
        r = rmse(ens, truth)
    if pcrps is None:
        pcrps = fair_crps(ens, truth)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3))
    time = np.arange(d["global_start"], d["global_start"] + len(ens))
    axes[0].plot(time, r)
    axes[0].set_title("RMSE")
    axes[1].plot(time, pcrps)
    axes[1].set_title("CRPS")
    truth_power = spectrum(truth[t, c].numpy())
    member_power = spectrum(ens[t, :, c].numpy())
    wavenumbers = np.arange(1, len(truth_power))
    axes[2].loglog(wavenumbers, truth_power[1:], label="Truth")
    axes[2].loglog(wavenumbers, member_power[1:], label="RDA members")
    axes[2].legend()
    axes[2].set_title("Power spectrum")
    axes[2].set_xlabel("Radial wavenumber")
    for ax in axes[:2]:
        ax.set_xlabel("Frame index (zero-based)")
    fig.tight_layout()
    fig.savefig(a.output_dir / "metrics_spectra.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()

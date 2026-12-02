"""Plot one frame of an RDA ensemble against the truth, with error and spectra.

    uv run plot.py outputs/multimodal/traj_6.pt --output outputs/multimodal/figures
"""

import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch
from rda.metrics import rmse, fair_crps


def spectrum(fields):
    """Radially averaged power spectrum of [..., H, W] fields, averaged over the rest."""
    power = np.abs(np.fft.fft2(fields)) ** 2
    power = power.reshape(-1, *power.shape[-2:]).mean(axis=0)
    k = np.fft.fftfreq(fields.shape[-1]) * fields.shape[-1]
    radius = np.sqrt(k[:, None] ** 2 + k[None, :] ** 2).astype(int).ravel()
    return np.bincount(radius, weights=power.ravel()) / np.bincount(radius)


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("prediction", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--frame", type=int, default=99)
    p.add_argument("--channel", type=int, default=0)
    a = p.parse_args()

    saved = torch.load(a.prediction, weights_only=True)
    ensemble, truth, start = saved["ensemble"], saved["truth"], saved["start"]
    ens, true = ensemble[a.frame - start, :, a.channel], truth[a.frame - start, a.channel]
    a.output.mkdir(parents=True, exist_ok=True)

    panels = {
        "Truth": true,
        "RDA mean": ens.mean(0),
        "RDA member": ens[0],
        "RDA spread": ens.std(0),
    }
    vmax = max(float(f.abs().max()) for f in (true, ens.mean(0), ens[0]))
    fig, axes = plt.subplots(1, 4, figsize=(12, 3))
    for ax, (title, field) in zip(axes, panels.items()):
        style = (
            dict(cmap="viridis", vmin=0)
            if title == "RDA spread"
            else dict(cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        )
        fig.colorbar(ax.imshow(field, **style), ax=ax, fraction=0.045)
        ax.set_title(title)
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(a.output / "states.pdf")

    time = np.arange(start, start + len(ensemble))
    fig, axes = plt.subplots(1, 3, figsize=(12, 3))
    axes[0].plot(time, rmse(ensemble, truth))
    axes[0].set_title("RMSE")
    axes[1].plot(time, fair_crps(ensemble, truth))
    axes[1].set_title("CRPS")
    for ax in axes[:2]:
        ax.set_xlabel("Frame")
    axes[2].loglog(spectrum(true.numpy()), label="Truth")
    axes[2].loglog(spectrum(ens.numpy()), label="RDA members")
    axes[2].set_title("Power spectrum")
    axes[2].set_xlabel("Radial wavenumber")
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(a.output / "metrics_spectra.pdf")


if __name__ == "__main__":
    main()

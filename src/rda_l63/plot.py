"""Plot RDA posterior quantiles and truth from an evaluation output."""

import argparse
from pathlib import Path
import torch


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prediction", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    d = torch.load(a.prediction, map_location="cpu", weights_only=True)
    ens = d["ensemble"]
    truth = d["truth"]
    q = torch.quantile(ens, torch.tensor([0.05, 0.5, 0.95]), dim=0)
    fig, axes = plt.subplots(3, 1, figsize=(10, 6), sharex=True)
    for i, ax in enumerate(axes):
        ax.fill_between(
            range(len(truth)), q[0, :, i], q[2, :, i], alpha=0.25, label="RDA 5-95%"
        )
        ax.plot(q[1, :, i], lw=0.7, label="RDA median")
        ax.plot(truth[:, i], color="black", lw=0.7, label="Truth")
        ax.set_ylabel(f"x{i+1}")
    axes[0].legend(ncol=3)
    axes[-1].set_xlabel("Assimilation step")
    fig.tight_layout()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.output)
    plt.close(fig)


if __name__ == "__main__":
    main()

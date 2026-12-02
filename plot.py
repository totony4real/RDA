"""Plot the RDA ensemble (5-95% band and median) against the truth.

    uv run plot.py outputs/low/sample_1.pt --output posterior.pdf
"""

import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import torch


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("prediction", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()

    saved = torch.load(a.prediction, weights_only=True)
    truth = saved["truth"]
    low, median, high = torch.quantile(
        saved["ensemble"], torch.tensor([0.05, 0.5, 0.95]), dim=1
    )
    fig, axes = plt.subplots(3, 1, figsize=(10, 6), sharex=True)
    for i, ax in enumerate(axes):
        ax.fill_between(range(len(truth)), low[:, i], high[:, i], alpha=0.25, label="RDA 5-95%")
        ax.plot(median[:, i], lw=0.7, label="RDA median")
        ax.plot(truth[:, i], color="black", lw=0.7, label="Truth")
        ax.set_ylabel(f"$x_{i + 1}$")
    axes[0].legend(ncol=3)
    axes[-1].set_xlabel("Assimilation step")
    fig.tight_layout()
    fig.savefig(a.output)


if __name__ == "__main__":
    main()

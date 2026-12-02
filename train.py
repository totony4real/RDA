"""Train the rolling diffusion prior on random windows of SQG trajectories."""

import argparse
import json
from pathlib import Path
import h5py
import torch
from torch.utils.data import Dataset, DataLoader
from model import build


class Windows(Dataset):
    """One random window per trajectory and epoch, flattened to [L, 2*64*64]."""

    def __init__(self, path, window, exclude=()):
        with h5py.File(path) as f:
            keep = [i for i in range(len(f["x"])) if i not in exclude]
            self.data = f["x"][keep]
        self.window = window

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        x = torch.from_numpy(self.data[index]).float()
        start = torch.randint(0, len(x) - self.window + 1, size=()).item()
        return x[start : start + self.window].flatten(1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/train.json"))
    p.add_argument("--train-h5", type=Path, required=True)
    p.add_argument("--valid-h5", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()

    config = json.loads(a.config.read_text())
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    torch.manual_seed(config["seed"])
    sde = build(config, a.device)
    train = DataLoader(
        Windows(a.train_h5, config["window"]),
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        drop_last=True,
    )
    # The held-out evaluation trajectories take no part in checkpoint selection.
    valid = DataLoader(
        Windows(a.valid_h5, config["window"], config["valid_exclude_indices"]),
        batch_size=config["batch_size"],
        num_workers=2,
        pin_memory=True,
    )
    optimizer = torch.optim.AdamW(
        sde.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config["epochs"])

    best = float("inf")
    for epoch in range(config["epochs"]):
        sde.train()
        train_losses = []
        for x in train:
            loss = sde.loss(x.to(a.device))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(sde.parameters(), 1.0)
            optimizer.step()
            train_losses.append(loss.item())
        sde.eval()
        with torch.no_grad():
            valid_losses = [sde.loss(x.to(a.device)).item() for x in valid]
        scheduler.step()
        train_loss = sum(train_losses) / len(train_losses)
        valid_loss = sum(valid_losses) / len(valid_losses)
        if valid_loss < best:
            best = valid_loss
            torch.save(sde.denoiser.state_dict(), a.output / "state.pth")
        print(f"epoch {epoch}: train {train_loss:.5f} valid {valid_loss:.5f}", flush=True)


if __name__ == "__main__":
    main()

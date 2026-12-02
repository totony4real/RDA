"""Train the rolling diffusion prior on random windows of Lorenz-63 trajectories."""

import argparse
import json
from pathlib import Path
import h5py
import torch
from torch.utils.data import Dataset, DataLoader
from model import build


class Windows(Dataset):
    """One random window per trajectory and epoch."""

    def __init__(self, path, window):
        with h5py.File(path) as f:
            self.data = f["x"][:]
        self.window = window

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        x = torch.from_numpy(self.data[index])
        start = torch.randint(0, len(x) - self.window + 1, size=())
        return x[start : start + self.window]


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
    train, valid = (
        DataLoader(
            Windows(path, config["window"]),
            batch_size=config["batch_size"],
            shuffle=True,
            num_workers=1,
            persistent_workers=True,
        )
        for path in (a.train_h5, a.valid_h5)
    )
    optimizer = torch.optim.AdamW(
        sde.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )
    epochs = config["epochs"]
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda e: 1 - e / epochs)

    best = float("inf")
    for epoch in range(epochs):
        sde.train()
        train_losses = []
        for x in train:
            loss = sde.loss(x.to(a.device))
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            train_losses.append(loss.detach())
        sde.eval()
        with torch.no_grad():
            valid_loss = torch.stack([sde.loss(x.to(a.device)) for x in valid]).mean()
        if valid_loss < best:
            best = valid_loss.item()
            torch.save(sde.denoiser.state_dict(), a.output / "state_best.pth")
        train_loss = torch.stack(train_losses).mean().item()
        print(f"epoch {epoch}: train {train_loss:.5f} valid {valid_loss:.5f}", flush=True)
        scheduler.step()


if __name__ == "__main__":
    main()

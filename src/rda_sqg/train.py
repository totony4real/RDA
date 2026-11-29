"""SQG prior training; observations are not used for training or selection."""

import argparse
import json
from pathlib import Path
import h5py
import torch
from torch.utils.data import Dataset, DataLoader
from .model import build


class Windows(Dataset):
    def __init__(self, path, window, exclude=()):
        with h5py.File(path) as f:
            count = len(f["x"])
            if any(i < 0 or i >= count for i in exclude):
                raise ValueError("Invalid validation exclusion")
            indices = [i for i in range(count) if i not in exclude]
            if not indices:
                raise ValueError("No trajectories remain")
            self.data = f["x"][indices]
        self.window = window

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        x = torch.from_numpy(self.data[index]).float()
        start = torch.randint(0, len(x) - self.window + 1, size=()).item()
        return x[start : start + self.window].flatten(1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/training.json"))
    p.add_argument("--train-h5", type=Path, required=True)
    p.add_argument("--valid-h5", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int)
    a = p.parse_args()
    cfg = json.loads(a.config.read_text())
    if a.epochs is not None:
        cfg["epochs"] = a.epochs
    cfg["seed"] = a.seed
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    torch.manual_seed(a.seed)
    sde = build(cfg, a.device)
    train = DataLoader(
        Windows(a.train_h5, cfg["window"]),
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=a.workers,
        pin_memory=True,
        drop_last=True,
    )
    valid = DataLoader(
        Windows(a.valid_h5, cfg["window"], cfg["valid_exclude_indices"]),
        batch_size=cfg["batch_size"],
        shuffle=False,
        num_workers=a.workers,
        pin_memory=True,
    )
    if not len(train):
        raise ValueError("Training dataset is smaller than one full batch")
    opt = torch.optim.AdamW(
        sde.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    best = float("inf")
    with (a.output / "training.jsonl").open("w") as log:
        for epoch in range(cfg["epochs"]):
            losses = [[], []]
            sde.train()
            for x in train:
                loss = sde.loss(x.to(a.device))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(sde.parameters(), 1.0)
                opt.step()
                losses[0].append(loss.item())
            sde.eval()
            with torch.no_grad():
                for x in valid:
                    losses[1].append(sde.loss(x.to(a.device)).item())
            tr, va = [sum(v) / len(v) for v in losses]
            scheduler.step()
            if va < best:
                best = va
                torch.save(sde.eps.state_dict(), a.output / "state.pth")
            row = {
                "epoch": epoch,
                "train_loss": tr,
                "valid_loss": va,
                "lr": opt.param_groups[0]["lr"],
            }
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(row, flush=True)
    torch.save(sde.eps.state_dict(), a.output / "state_last.pth")


if __name__ == "__main__":
    main()

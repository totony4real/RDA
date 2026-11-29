"""Train the RDA prior with the paper's random-window protocol."""

import argparse
import json
from pathlib import Path
import h5py
import torch
from torch.utils.data import Dataset, DataLoader
from .model import build


class Windows(Dataset):
    def __init__(self, path, window):
        with h5py.File(path) as f:
            self.data = f["x"][:]
        self.window = window

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        x = torch.from_numpy(self.data[index])
        start = torch.randint(0, len(x) - self.window + 1, size=())
        return torch.narrow(x, dim=0, start=start, length=self.window)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/training.json"))
    p.add_argument("--train-h5", type=Path, required=True)
    p.add_argument("--valid-h5", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--epochs", type=int)
    a = p.parse_args()
    cfg = json.loads(a.config.read_text())
    if a.epochs is not None:
        cfg["epochs"] = a.epochs
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    torch.manual_seed(cfg.get("seed", 0))
    sde = build(cfg, a.device)
    loaders = [
        DataLoader(
            Windows(path, cfg["window"]),
            batch_size=cfg["batch_size"],
            shuffle=True,
            num_workers=a.workers,
            persistent_workers=a.workers > 0,
        )
        for path in (a.train_h5, a.valid_h5)
    ]
    opt = torch.optim.AdamW(
        sde.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: 1 - t / cfg["epochs"])
    best = float("inf")
    with (a.output / "training.jsonl").open("w") as log:
        for epoch in range(cfg["epochs"]):
            losses = [[], []]
            sde.train()
            for x in loaders[0]:
                loss = sde.loss(x.to(a.device))
                loss.backward()
                opt.step()
                opt.zero_grad()
                losses[0].append(loss.detach())
            sde.eval()
            with torch.no_grad():
                for x in loaders[1]:
                    losses[1].append(sde.loss(x.to(a.device)))
            train, valid = [torch.stack(v).mean().item() for v in losses]
            if valid < best:
                best = valid
                torch.save(sde.eps.state_dict(), a.output / "state_best.pth")
            row = {
                "epoch": epoch,
                "train_loss": train,
                "valid_loss": valid,
                "lr": opt.param_groups[0]["lr"],
            }
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(row, flush=True)
            scheduler.step()
    torch.save(sde.eps.state_dict(), a.output / "state.pth")


if __name__ == "__main__":
    main()

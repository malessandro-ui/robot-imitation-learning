from __future__ import annotations

import os
import json
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from robo_il.models.diffusion_policy import DiffusionPolicyLite
from robo_il.utils.diffusion import DiffusionSchedule, make_schedule, q_sample
from robo_il.utils.sequence_dataset import SeqDatasetConfig, make_train_val


@dataclass
class TrainDiffusionConfig:
    demos_dir: str = "data/demos"
    out_dir: str = "checkpoints/diffusion_lite"

    horizon: int = 16
    frame_stack: int = 2

    timesteps: int = 100
    schedule: str = "cosine"

    batch_size: int = 128
    lr: float = 3e-4
    weight_decay: float = 1e-4
    epochs: int = 25
    num_workers: int = 2
    seed: int = 0
    device: str = "auto"


def _pick_device(device: str) -> torch.device:
    if device == "cpu":
        return torch.device("cpu")
    if device == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if device == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train(cfg: TrainDiffusionConfig):
    os.makedirs(cfg.out_dir, exist_ok=True)
    set_seed(cfg.seed)
    dev = _pick_device(cfg.device)

    train_ds, val_ds = make_train_val(SeqDatasetConfig(
        demos_dir=cfg.demos_dir,
        horizon=cfg.horizon,
        frame_stack=cfg.frame_stack,
        seed=cfg.seed,
    ))

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, drop_last=False)

    model = DiffusionPolicyLite(frame_stack=cfg.frame_stack, horizon=cfg.horizon).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    sched_cfg = DiffusionSchedule(timesteps=cfg.timesteps, schedule=cfg.schedule)
    betas, alphas, alpha_bar, sqrt_alpha_bar, sqrt_one_minus_alpha_bar = make_schedule(sched_cfg, device=dev)

    best_val = float("inf")
    history = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        tr = 0.0
        n = 0

        for rgb, prop, aseq in tqdm(train_loader, desc=f"Epoch {epoch}/{cfg.epochs} [train]"):
            rgb = rgb.to(dev)     # (B, 3K, 84, 84)
            prop = prop.to(dev)   # (B, 7)
            x0 = aseq.to(dev)     # (B, H, 4)

            B = x0.shape[0]
            t = torch.randint(0, cfg.timesteps, (B,), device=dev, dtype=torch.long)
            noise = torch.randn_like(x0)

            x_t = q_sample(x0, t, sqrt_alpha_bar, sqrt_one_minus_alpha_bar, noise)
            eps_pred = model(x_t, rgb, prop, t)

            loss = F.mse_loss(eps_pred, noise)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            tr += float(loss.item()) * B
            n += B

        tr /= max(1, n)

        model.eval()
        va = 0.0
        n = 0
        with torch.no_grad():
            for rgb, prop, aseq in tqdm(val_loader, desc=f"Epoch {epoch}/{cfg.epochs} [val]"):
                rgb = rgb.to(dev)
                prop = prop.to(dev)
                x0 = aseq.to(dev)

                B = x0.shape[0]
                t = torch.randint(0, cfg.timesteps, (B,), device=dev, dtype=torch.long)
                noise = torch.randn_like(x0)

                x_t = q_sample(x0, t, sqrt_alpha_bar, sqrt_one_minus_alpha_bar, noise)
                eps_pred = model(x_t, rgb, prop, t)
                loss = F.mse_loss(eps_pred, noise)

                va += float(loss.item()) * B
                n += B

        va /= max(1, n)

        row = {"epoch": epoch, "train_eps_mse": tr, "val_eps_mse": va}
        history.append(row)
        print(row)

        torch.save({"model": model.state_dict(), "cfg": asdict(cfg)}, os.path.join(cfg.out_dir, "last.pt"))
        if va < best_val:
            best_val = va
            torch.save({"model": model.state_dict(), "cfg": asdict(cfg)}, os.path.join(cfg.out_dir, "best.pt"))

        with open(os.path.join(cfg.out_dir, "history.json"), "w") as f:
            json.dump(history, f, indent=2)

    print(f"Done. Best val eps MSE: {best_val:.6f}")
    print(f"Saved to: {cfg.out_dir}")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--demos_dir", type=str, default="data/demos")
    p.add_argument("--out_dir", type=str, default="checkpoints/diffusion_lite")
    p.add_argument("--horizon", type=int, default=16)
    p.add_argument("--frame_stack", type=int, default=2)
    p.add_argument("--timesteps", type=int, default=100)
    p.add_argument("--schedule", type=str, default="cosine")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="auto")
    args = p.parse_args()

    train(TrainDiffusionConfig(**vars(args)))

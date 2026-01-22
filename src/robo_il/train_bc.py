from __future__ import annotations

import os
import time
import argparse
import glob
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from robo_il.models.bc_cnn import BCCNNPolicy
from robo_il.utils.replay_buffer import DatasetConfig, make_train_val


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def demos_have_proprio(demos_dir: str) -> bool:
    files = sorted(glob.glob(os.path.join(demos_dir, "ep_*.npz")))
    if not files:
        raise FileNotFoundError(f"No episodes found in {demos_dir}")
    d = np.load(files[0])
    return "proprio" in d.files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos_dir", type=str, required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--frame_stack", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", type=str, default="checkpoints/bc_cnn")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    device = pick_device()
    torch.manual_seed(args.seed)

    has_prop = demos_have_proprio(args.demos_dir)
    print(f"[dataset] proprio: {'yes' if has_prop else 'no'}")

    ds_cfg = DatasetConfig(frame_stack=args.frame_stack)
    train_ds, val_ds = make_train_val(args.demos_dir, ds_cfg, val_frac=args.val_frac, seed=args.seed)

    # IMPORTANT: for stability on macOS, keep num_workers=0
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    in_ch = 3 * args.frame_stack
    proprio_dim = 7 if has_prop else 0  # for Kuka: 7, for Atlas: 0
    model = BCCNNPolicy(in_ch=in_ch, proprio_dim=proprio_dim).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    best_val = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        train_loss = 0.0

        for batch in tqdm(train_loader, desc=f"BC train {epoch}/{args.epochs}"):
            # Support either (x_img, x_prop, y) or (x_img, y)
            if isinstance(batch, (list, tuple)) and len(batch) == 3:
                x_img, x_prop, y = batch
                x_prop = x_prop.to(device)
                pred = model(x_img.to(device), x_prop)
            elif isinstance(batch, (list, tuple)) and len(batch) == 2:
                x_img, y = batch
                pred = model(x_img.to(device), None)
            else:
                raise RuntimeError(f"Unexpected batch format: {type(batch)} len={len(batch) if hasattr(batch,'__len__') else 'NA'}")

            y = y.to(device)
            loss = loss_fn(pred, y)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            train_loss += float(loss.item())

        train_loss /= max(1, len(train_loader))

        model.eval()
        val_loss = 0.0
        n_val = 0
        with torch.no_grad():
            for batch in val_loader:
                if isinstance(batch, (list, tuple)) and len(batch) == 3:
                    x_img, x_prop, y = batch
                    pred = model(x_img.to(device), x_prop.to(device))
                else:
                    x_img, y = batch
                    pred = model(x_img.to(device), None)

                y = y.to(device)
                v = loss_fn(pred, y)
                val_loss += float(v.item())
                n_val += 1

        if n_val > 0:
            val_loss /= n_val
        else:
            # if val set is empty, don't blow up training
            val_loss = float("nan")

        dt = time.time() - t0
        print(f"[epoch {epoch}] train_mse={train_loss:.6f} val_mse={val_loss:.6f} time={dt:.1f}s device={device}")

        # save last
        last_path = os.path.join(args.out_dir, "last.pt")
        torch.save({"model": model.state_dict(), "args": vars(args), "has_proprio": has_prop}, last_path)

        # save best (ignore nan)
        if (not np.isnan(val_loss)) and val_loss < best_val:
            best_val = val_loss
            best_path = os.path.join(args.out_dir, "best.pt")
            torch.save({"model": model.state_dict(), "args": vars(args), "has_proprio": has_prop}, best_path)
            print(f"  -> saved best to {best_path} (val_mse={best_val:.6f})")


if __name__ == "__main__":
    main()

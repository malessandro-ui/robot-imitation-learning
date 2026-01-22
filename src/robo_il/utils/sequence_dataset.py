from __future__ import annotations

import glob
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class SeqDatasetConfig:
    demos_dir: str = "data/demos"
    horizon: int = 16
    frame_stack: int = 1
    train_split: float = 0.95
    seed: int = 0


def _list_npz(demos_dir: str) -> List[str]:
    paths = sorted(glob.glob(os.path.join(demos_dir, "*.npz")))
    if not paths:
        raise FileNotFoundError(f"No .npz demos found in {demos_dir}. Run collector first.")
    return paths


class RoboILSequenceDataset(Dataset):
    """
    Each sample:
      - stacked_rgb_t: (3*K, H, W) float in [0,1]
      - proprio_t: (7,) float
      - action_seq: (HORIZON, 4) float in [-1,1] (clipped)
    We do NOT include future observations; diffusion predicts future actions conditioned on current obs.
    """

    def __init__(self, paths: List[str], horizon: int = 16, frame_stack: int = 1):
        self.paths = paths
        self.horizon = int(horizon)
        self.frame_stack = int(frame_stack)
        assert self.horizon >= 2
        assert self.frame_stack >= 1

        self._episodes: List[Dict[str, np.ndarray]] = []
        self._index: List[Tuple[int, int]] = []  # (ep_idx, t)

        for ep_idx, pth in enumerate(paths):
            ep = dict(np.load(pth))
            self._episodes.append(ep)
            T = ep["actions"].shape[0]
            # we need t..t+horizon-1 within episode
            for t in range(0, T - self.horizon + 1):
                self._index.append((ep_idx, t))

        # sanity
        sample = self._episodes[0]["rgb"]
        assert sample.ndim == 4 and sample.shape[-1] == 3

    def __len__(self):
        return len(self._index)

    def __getitem__(self, idx: int):
        ep_idx, t = self._index[idx]
        ep = self._episodes[ep_idx]

        rgb = ep["rgb"]          # (T,H,W,3)
        proprio = ep["proprio"]  # (T,7)
        actions = ep["actions"]  # (T,4)

        # stacked frames for time t
        frames = []
        for k in range(self.frame_stack):
            tt = max(0, t - (self.frame_stack - 1 - k))
            frames.append(rgb[tt])
        stacked = np.concatenate(frames, axis=-1)  # (H,W,3K)

        stacked = torch.from_numpy(stacked).permute(2, 0, 1).float() / 255.0
        prop = torch.from_numpy(proprio[t]).float()

        aseq = actions[t:t + self.horizon]
        aseq = np.clip(aseq, -1.0, 1.0).astype(np.float32)
        aseq = torch.from_numpy(aseq).float()  # (horizon, 4)

        return stacked, prop, aseq


def make_train_val(cfg: SeqDatasetConfig):
    paths = _list_npz(cfg.demos_dir)
    rng = np.random.default_rng(cfg.seed)
    rng.shuffle(paths)

    n_train = int(len(paths) * cfg.train_split)
    train_paths = paths[:n_train]
    val_paths = paths[n_train:]

    train_ds = RoboILSequenceDataset(train_paths, horizon=cfg.horizon, frame_stack=cfg.frame_stack)
    val_ds = RoboILSequenceDataset(val_paths, horizon=cfg.horizon, frame_stack=cfg.frame_stack)

    return train_ds, val_ds

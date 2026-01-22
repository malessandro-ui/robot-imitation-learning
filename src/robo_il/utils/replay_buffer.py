from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional, List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class Episode:
    rgb: np.ndarray                 # (T,H,W,3) uint8
    actions: np.ndarray             # (T,4) float32
    proprio: Optional[np.ndarray]   # (T,D) float32 or None


class ReplayBuffer(Dataset):
    """
    Loads demonstration episodes saved as .npz:
      - required keys: rgb, actions
      - optional key: proprio

    __getitem__ returns a *single timestep* sample:
      (x_img, x_prop, y)

    Where:
      - x_img: (3*frame_stack, H, W) float32 in [0,1]
      - x_prop:
          * if dataset has proprio -> (D,) float32
          * if dataset has no proprio anywhere -> (0,) float32 (empty)
      - y: (4,) float32
    """

    def __init__(self, demos_dir: str, frame_stack: int = 1):
        self.demos_dir = demos_dir
        self.frame_stack = int(frame_stack)
        assert self.frame_stack >= 1

        self.files: List[str] = sorted(
            os.path.join(demos_dir, f)
            for f in os.listdir(demos_dir)
            if f.endswith(".npz")
        )
        if not self.files:
            raise FileNotFoundError(f"No .npz episodes found in: {demos_dir}")

        # Detect if dataset has proprio, and its dimensionality if so
        self.has_proprio: bool = False
        self.proprio_dim: int = 0

        # Scan a few files to infer proprio presence/dim
        for fp in self.files[: min(25, len(self.files))]:
            with np.load(fp) as data:
                if "proprio" in data.files:
                    self.has_proprio = True
                    prop = data["proprio"]
                    if prop.ndim != 2:
                        raise ValueError(f"Expected proprio to be (T,D), got shape {prop.shape} in {fp}")
                    self.proprio_dim = int(prop.shape[1])
                    break

        # Build index: list of (file_idx, t) for valid timesteps (frame stacking)
        self.index: List[Tuple[int, int]] = []
        self._lengths: List[int] = []

        for i, fp in enumerate(self.files):
            with np.load(fp) as data:
                if "rgb" not in data.files or "actions" not in data.files:
                    raise KeyError(f"Episode missing required keys rgb/actions: {fp}")
                rgb = data["rgb"]
                T = int(rgb.shape[0])

                if T < self.frame_stack:
                    # Not enough frames for stacking; skip safely
                    continue

            self._lengths.append(T)
            for t in range(self.frame_stack - 1, T):
                self.index.append((i, t))

        if not self.index:
            raise RuntimeError(
                f"No valid samples built from {demos_dir}. "
                f"Check episodes have at least frame_stack={self.frame_stack} frames."
            )

        # Cache last episode
        self._cached_file_idx: Optional[int] = None
        self._cached_ep: Optional[Episode] = None

    def __len__(self) -> int:
        return len(self.index)

    def _get_episode(self, file_idx: int) -> Episode:
        if self._cached_file_idx == file_idx and self._cached_ep is not None:
            return self._cached_ep

        fp = self.files[file_idx]
        with np.load(fp) as data:
            rgb = data["rgb"]             # (T,H,W,3)
            actions = data["actions"]     # (T,4)
            proprio = data["proprio"] if ("proprio" in data.files) else None

        # normalize dtypes
        if rgb.dtype != np.uint8:
            rgb = rgb.astype(np.uint8)
        actions = actions.astype(np.float32, copy=False)

        if proprio is not None:
            if proprio.ndim != 2:
                raise ValueError(f"Expected proprio to be (T,D), got shape {proprio.shape} in {fp}")
            # If dataset inferred a proprio_dim, enforce consistency
            if self.has_proprio and self.proprio_dim > 0 and int(proprio.shape[1]) != self.proprio_dim:
                raise ValueError(
                    f"Inconsistent proprio_dim in {fp}: got {proprio.shape[1]}, expected {self.proprio_dim}"
                )
            proprio = proprio.astype(np.float32, copy=False)

        ep = Episode(rgb=rgb, actions=actions, proprio=proprio)
        self._cached_file_idx = file_idx
        self._cached_ep = ep
        return ep

    def __getitem__(self, idx: int):
        file_idx, t = self.index[idx]
        ep = self._get_episode(file_idx)

        k = self.frame_stack

        # frame stack: [t-k+1 ... t] -> (k,H,W,3)
        frames = ep.rgb[t - k + 1 : t + 1]

        # Convert to float tensor in [0,1], stack on channel: (3*k,H,W)
        frames_t = torch.from_numpy(frames).to(torch.float32) / 255.0
        frames_t = frames_t.permute(0, 3, 1, 2).contiguous()  # (k,3,H,W)
        x_img = frames_t.reshape(k * 3, frames_t.shape[-2], frames_t.shape[-1])  # (3k,H,W)

        y = torch.from_numpy(ep.actions[t]).to(torch.float32)  # (4,)

        # proprio handling:
        if not self.has_proprio:
            # dataset is vision-only (Atlas): return an empty tensor (0,)
            x_prop = torch.empty((0,), dtype=torch.float32)
        else:
            # dataset expects proprio dimension D
            if ep.proprio is None:
                # missing in this episode: fill zeros of correct dim
                x_prop = torch.zeros((self.proprio_dim,), dtype=torch.float32)
            else:
                x_prop = torch.from_numpy(ep.proprio[t]).to(torch.float32)  # (D,)

        return x_img, x_prop, y


@dataclass
class DatasetConfig:
    frame_stack: int = 1


def make_train_val(demos_dir: str, ds_cfg: DatasetConfig, val_frac: float = 0.1, seed: int = 0):
    """
    Utility to create train/val splits for ReplayBuffer.
    """
    ds = ReplayBuffer(demos_dir, frame_stack=ds_cfg.frame_stack)
    n = len(ds)
    n_val = int(n * val_frac)

    rng = np.random.default_rng(seed)
    idxs = rng.permutation(n)
    val_idxs = idxs[:n_val]
    train_idxs = idxs[n_val:]

    train_ds = torch.utils.data.Subset(ds, train_idxs)
    val_ds = torch.utils.data.Subset(ds, val_idxs)
    return train_ds, val_ds

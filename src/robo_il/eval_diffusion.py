from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List

import imageio
import numpy as np
import torch
from tqdm import tqdm

from robo_il.envs.kuka_pick_place import KukaPickPlaceEnv, EnvConfig
from robo_il.models.diffusion_policy import DiffusionPolicyLite
from robo_il.utils.diffusion import DiffusionSchedule, sample_action_sequence


@dataclass
class EvalDiffusionConfig:
    checkpoint: str = "checkpoints/diffusion_lite/best.pt"
    episodes: int = 50
    max_steps: int = 200

    horizon: int = 16
    frame_stack: int = 2
    timesteps: int = 100
    schedule: str = "cosine"

    gui: bool = False
    device: str = "auto"
    out_videos_dir: str = "videos"
    save_video_every: int = 10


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


def _stack_frames(frames: List[np.ndarray], k: int) -> np.ndarray:
    assert len(frames) > 0
    if len(frames) < k:
        frames = [frames[0]] * (k - len(frames)) + frames
    out = frames[-k:]
    return np.concatenate(out, axis=-1)


@torch.no_grad()
def evaluate(cfg: EvalDiffusionConfig):
    os.makedirs(cfg.out_videos_dir, exist_ok=True)
    dev = _pick_device(cfg.device)

    ckpt = torch.load(cfg.checkpoint, map_location="cpu")
    model = DiffusionPolicyLite(frame_stack=cfg.frame_stack, horizon=cfg.horizon)
    model.load_state_dict(ckpt["model"])
    model.to(dev)
    model.eval()

    sched = DiffusionSchedule(timesteps=cfg.timesteps, schedule=cfg.schedule)

    env = KukaPickPlaceEnv(EnvConfig(gui=cfg.gui, max_steps=cfg.max_steps))

    successes = 0
    for ep in tqdm(range(cfg.episodes), desc="Evaluating (diffusion)"):
        obs, info = env.reset(seed=ep)
        frame_buf: List[np.ndarray] = [obs["rgb"]]
        vid_frames = []

        for t in range(cfg.max_steps):
            stacked = _stack_frames(frame_buf, cfg.frame_stack)
            rgb = torch.from_numpy(stacked).permute(2, 0, 1).float() / 255.0
            rgb = rgb.unsqueeze(0).to(dev)
            prop = torch.from_numpy(obs["proprio"]).float().unsqueeze(0).to(dev)

            cond = model.encode_cond(rgb, prop)  # (1, C)
            aseq = sample_action_sequence(model.denoiser, cond, horizon=cfg.horizon, action_dim=4, schedule=sched, device=dev)
            a0 = aseq[:, 0].squeeze(0).cpu().numpy().astype(np.float32)
            a0 = np.clip(a0, -1.0, 1.0)

            obs, r, terminated, truncated, info = env.step(a0)
            frame_buf.append(obs["rgb"])

            if (ep % cfg.save_video_every) == 0:
                vid_frames.append(obs["rgb"])

            if info.get("is_success", False):
                successes += 1
                break
            if terminated or truncated:
                break

        if (ep % cfg.save_video_every) == 0 and len(vid_frames) > 0:
            out_path = os.path.join(cfg.out_videos_dir, f"diff_rollout_ep{ep:03d}.mp4")
            imageio.mimsave(out_path, vid_frames, fps=20)

    env.close()
    sr = successes / cfg.episodes
    print(f"Successes: {successes}/{cfg.episodes} ({sr*100:.1f}%)")
    return sr


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, default="checkpoints/diffusion_lite/best.pt")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--max_steps", type=int, default=200)
    p.add_argument("--horizon", type=int, default=16)
    p.add_argument("--frame_stack", type=int, default=2)
    p.add_argument("--timesteps", type=int, default=100)
    p.add_argument("--schedule", type=str, default="cosine")
    p.add_argument("--gui", action="store_true")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--out_videos_dir", type=str, default="videos")
    p.add_argument("--save_video_every", type=int, default=10)
    args = p.parse_args()

    evaluate(EvalDiffusionConfig(**vars(args)))

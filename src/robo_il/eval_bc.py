from __future__ import annotations

import os
import argparse
import numpy as np
import torch
import imageio.v2 as imageio
from tqdm import trange

from robo_il.envs.kuka_pick_place import KukaPickPlaceEnv, EnvConfig
from robo_il.models.bc_cnn import BCCNNPolicy


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def stack_frames(frames, frame_stack: int):
    # frames: list of (H,W,3) uint8
    k = frame_stack
    assert len(frames) >= k
    x = np.stack(frames[-k:], axis=0).astype(np.float32) / 255.0  # (k,H,W,3)
    x = np.transpose(x, (0, 3, 1, 2))  # (k,3,H,W)
    x = x.reshape(k * 3, x.shape[2], x.shape[3])  # (3k,H,W)
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--frame_stack", type=int, default=1)
    ap.add_argument("--gui", action="store_true")
    ap.add_argument("--save_videos", action="store_true")
    ap.add_argument("--video_dir", type=str, default="videos/bc")
    args = ap.parse_args()

    device = pick_device()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model = BCCNNPolicy(in_ch=3 * args.frame_stack).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    os.makedirs(args.video_dir, exist_ok=True)

    env = KukaPickPlaceEnv(EnvConfig(gui=args.gui, max_steps=300))
    successes = 0

    for ep in trange(args.episodes, desc="BC eval"):
        obs, info = env.reset(seed=1000 + ep)
        frames = [obs["rgb"]]

        done = False
        for _ in range(env.cfg.max_steps):
            x_img = stack_frames(frames, args.frame_stack)
            x_img = torch.from_numpy(x_img).unsqueeze(0).to(device)
            x_prop = torch.from_numpy(obs["proprio"]).unsqueeze(0).float().to(device)

            with torch.no_grad():
                act = model(x_img, x_prop).squeeze(0).cpu().numpy()

            obs, _, terminated, truncated, info = env.step(act)
            frames.append(obs["rgb"])

            if info.get("is_success", False):
                successes += 1
                done = True
                break
            if terminated or truncated:
                break

        if args.save_videos and (ep < 10):  # save first 10
            path = os.path.join(args.video_dir, f"ep_{ep:03d}.mp4")
            imageio.mimsave(path, frames, fps=20)
    env.close()

    sr = successes / max(1, args.episodes)
    print(f"BC success rate: {sr*100:.1f}% ({successes}/{args.episodes}) on device={device}")


if __name__ == "__main__":
    main()

import os
import argparse
import numpy as np
import imageio.v2 as imageio

from robo_il.envs.atlas_sprint import AtlasSprintEnv, EnvConfig as AtlasSprintEnvConfig

def run_one(seed: int, out_path: str, steps: int = 250):
    cfg = AtlasSprintEnvConfig(
        gui=False,
        max_steps=steps,
        terrain_type="construction",
        randomize_construction=True,
    )
    env = AtlasSprintEnv(cfg)
    obs, info = env.reset(seed=seed)

    frames = []
    for t in range(steps):
        action = np.array([1.0, 0.0], dtype=np.float32)
        obs, r, term, trunc, info = env.step(action)
        frames.append(obs["rgb"])
        if term or trunc:
            break

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    imageio.mimsave(out_path, frames, fps=20)
    env.close()
    print("saved:", out_path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, default="videos")
    ap.add_argument("--steps", type=int, default=2000)  # Increased for longer episodes
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()

    for s in args.seeds:
        out = os.path.join(args.out_dir, f"construction_seed_{s}.gif")
        run_one(seed=s, out_path=out, steps=args.steps)

if __name__ == "__main__":
    main()

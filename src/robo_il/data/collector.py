# src/robo_il/data/collector.py
from __future__ import annotations

import os
import time
import math
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Literal

import numpy as np
from tqdm import tqdm
import pybullet as p
from robo_il.envs.kuka_pick_place import KukaPickPlaceEnv, EnvConfig as KukaEnvConfig
from robo_il.envs.atlas_pick_place import AtlasPickPlaceEnv, EnvConfig as AtlasEnvConfig
from robo_il.envs.atlas_sprint import AtlasSprintEnv, EnvConfig as AtlasSprintEnvConfig


EnvName = Literal["kuka", "atlas", "atlas_sprint"]


@dataclass
class DemoConfig:
    # AtlasSprintEnv terrain type
    terrain_type: str = "stadium"  # 'stadium' or 'pedestrian' or 'construction'
    # general
    env: EnvName = "kuka"
    episodes: int = 200
    out_dir: str = "data/demos"
    max_steps: int = 1800
    gui: bool = False
    seed: int = 0
    sleep_gui: bool = False
    sleep_dt: float = 0.02
    start_idx: int = 0
    overwrite: bool = False
    save_obs: bool = True
    save_info: bool = True
    save_reward_dones: bool = True
    compress: bool = True
    fps: int = 20  # for replay/debug, not encoding

    # policy knobs (atlas pick/place)
    attach_after: int = 10
    hover_z: float = 0.90
    approach_z: float = 0.72
    lift_z: float = 0.98
    place_after_lift: bool = False
    place_xy_gain: float = 1.0

    # policy knobs (atlas sprint)
    sprint_yaw_gain: float = 1.5

    # policy knobs (kuka)
    kuka_push_backoff: float = 0.07
    kuka_push_through: float = 0.12

    # logging/debug
    print_every_ep: int = 0  # 0 disables
    debug_first_episode: bool = False


# -----------------------------
# Scripted policies
# -----------------------------
def scripted_policy_kuka(obs: Dict[str, np.ndarray], info: Dict[str, Any], cfg: DemoConfig) -> np.ndarray:
    cube = info["cube_pos"]
    goal = info["goal_pos"]
    ee = info["ee_target"]

    cube_xy = cube[:2].astype(np.float32)
    goal_xy = goal[:2].astype(np.float32)

    to_goal = goal_xy - cube_xy
    norm = float(np.linalg.norm(to_goal) + 1e-6)
    dir_xy = to_goal / norm

    behind = cube_xy - float(cfg.kuka_push_backoff) * dir_xy
    push_through = cube_xy + float(cfg.kuka_push_through) * dir_xy

    z_low = 0.055
    z_hover = 0.20

    ee_xy = ee[:2].astype(np.float32)
    ee_z = float(ee[2])

    if float(np.linalg.norm(ee_xy - behind)) > 0.12:
        target = np.array([behind[0], behind[1], z_hover], dtype=np.float32)
    else:
        if abs(ee_z - z_low) > 0.03:
            target = np.array([behind[0], behind[1], z_low], dtype=np.float32)
        else:
            target = np.array([push_through[0], push_through[1], z_low], dtype=np.float32)

    delta = target - ee
    dpos_scale = 0.02
    a = (delta / dpos_scale).astype(np.float32)
    a = np.clip(a, -1.0, 1.0)

    return np.array([a[0], a[1], a[2], -1.0], dtype=np.float32)


def scripted_policy_atlas(obs: Dict[str, np.ndarray], info: Dict[str, Any], t: int, cfg: DemoConfig) -> np.ndarray:
    obj = info["obj_pos"].astype(np.float32)
    ee = info["ee_target"].astype(np.float32)
    attached = int(info.get("attached", np.array([0], dtype=np.int32))[0])

    hover = np.array([obj[0], obj[1], float(cfg.hover_z)], dtype=np.float32)
    approach = np.array([obj[0], obj[1], float(cfg.approach_z)], dtype=np.float32)
    lift = np.array([obj[0], obj[1], float(cfg.lift_z)], dtype=np.float32)

    if attached == 0:
        if t < int(cfg.attach_after):
            target = hover
            grip = -1.0
        else:
            target = approach
            grip = 1.0
    else:
        target = lift
        if cfg.place_after_lift and ("goal_pos" in info):
            goal = info["goal_pos"].astype(np.float32)
            xy = ee[:2] + float(cfg.place_xy_gain) * (goal[:2] - ee[:2])
            target = np.array([xy[0], xy[1], float(cfg.lift_z)], dtype=np.float32)
        grip = 1.0

    delta = target - ee
    dpos_scale = 0.03
    a = (delta / dpos_scale).astype(np.float32)
    a = np.clip(a, -1.0, 1.0)

    return np.array([a[0], a[1], a[2], grip], dtype=np.float32)


def _wrap_to_pi(x: float) -> float:
    return float((x + np.pi) % (2 * np.pi) - np.pi)


def _yaw_from_quat_xyzw(q: np.ndarray) -> float:
    # q expected [x,y,z,w]
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return float(math.atan2(siny_cosp, cosy_cosp))


def scripted_policy_atlas_sprint(obs: Dict[str, np.ndarray], info: Dict[str, Any], cfg: DemoConfig) -> np.ndarray:
    """
    Atlas sprint policy for AtlasSprintEnv.
    Action: [vx_cmd, vy_cmd, yaw_rate_cmd] in [-1,1]
    Requires info keys:
      - base_pos: [x,y,z]
      - goal_pos: [gx,gy]  (or [gx,gy,*])
    Optional:
      - base_orn: quat [x,y,z,w] for yaw control
    """
    base = info["base_pos"].astype(np.float32)
    goal = info["goal_pos"].astype(np.float32)
    to = goal[:2] - base[:2]
    d = float(np.linalg.norm(to) + 1e-9)
    dir_xy = to / d

    # Always command full speed toward the goal
    vx = dir_xy[0]
    vy = dir_xy[1]
    yaw_rate = 0.0
    if "base_orn" in info:
        yaw = _yaw_from_quat_xyzw(info["base_orn"].astype(np.float32))
        yaw_goal = float(math.atan2(float(dir_xy[1]), float(dir_xy[0])))
        yaw_err = _wrap_to_pi(yaw_goal - yaw)
        # If not facing the goal, command strong yaw rate and reduce forward speed
        if abs(yaw_err) > 0.2:
            yaw_rate = float(np.clip(float(cfg.sprint_yaw_gain) * yaw_err / math.pi, -1.0, 1.0))
            vx *= 0.5
            vy *= 0.5
        else:
            yaw_rate = float(np.clip(float(cfg.sprint_yaw_gain) * yaw_err / math.pi, -1.0, 1.0))

    # Stop if very close to the goal
    if d < 0.2:
        return np.zeros(3, dtype=np.float32)

    # Command full normalized velocity (max speed handled by env)
    return np.array([vx, vy, yaw_rate], dtype=np.float32)


# -----------------------------
# Env creation
# -----------------------------
def make_env(cfg: DemoConfig):
    if cfg.env == "kuka":
        return KukaPickPlaceEnv(KukaEnvConfig(gui=cfg.gui, max_steps=cfg.max_steps))
    if cfg.env == "atlas":
        return AtlasPickPlaceEnv(AtlasEnvConfig(gui=cfg.gui, max_steps=cfg.max_steps))
    if cfg.env == "atlas_sprint":
        return AtlasSprintEnv(AtlasSprintEnvConfig(gui=cfg.gui, max_steps=cfg.max_steps, terrain_type=cfg.terrain_type))
    raise ValueError(f"Unknown env: {cfg.env}")


def _next_available_index(out_dir: str, prefix: str = "ep_", suffix: str = ".npz") -> int:
    if not os.path.isdir(out_dir):
        return 0
    best = -1
    for name in os.listdir(out_dir):
        if not (name.startswith(prefix) and name.endswith(suffix)):
            continue
        mid = name[len(prefix) : -len(suffix)]
        if mid.isdigit():
            best = max(best, int(mid))
    return best + 1


def _boolish_success(v: Any) -> bool:
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, np.ndarray):
        if v.size == 0:
            return False
        try:
            return bool(v.reshape(-1)[0])
        except Exception:
            return False
    return False


def collect_demos(cfg: DemoConfig) -> float:
    os.makedirs(cfg.out_dir, exist_ok=True)

    if cfg.start_idx < 0:
        cfg.start_idx = _next_available_index(cfg.out_dir)

    env = make_env(cfg)
    successes = 0

    for ep in tqdm(range(cfg.episodes), desc=f"Collecting demos ({cfg.env})"):
        ep_idx = cfg.start_idx + ep
        ep_path = os.path.join(cfg.out_dir, f"ep_{ep_idx:05d}.npz")

        if (not cfg.overwrite) and os.path.exists(ep_path):
            continue

        obs, info = env.reset(seed=cfg.seed + ep)

        rgbs: List[np.ndarray] = []
        proprios: List[np.ndarray] = []
        actions: List[np.ndarray] = []
        rewards: List[float] = []
        dones: List[int] = []
        infos: List[Dict[str, Any]] = []

        if cfg.debug_first_episode and ep == 0:
            print("[debug] reset info keys:", sorted(list(info.keys())))

        terminated = False
        truncated = False

        for t in range(cfg.max_steps):
            if cfg.env == "kuka":
                action = scripted_policy_kuka(obs, info, cfg)
            elif cfg.env == "atlas":
                action = scripted_policy_atlas(obs, info, t=t, cfg=cfg)
            else:
                action = scripted_policy_atlas_sprint(obs, info, cfg)

            if cfg.save_obs:
                rgbs.append(obs["rgb"])
                if "proprio" in obs:
                    proprios.append(obs["proprio"])

            actions.append(action)

            obs, reward, terminated, truncated, info = env.step(action)

            if cfg.save_reward_dones:
                rewards.append(float(reward))
                dones.append(int(bool(terminated) or bool(truncated)))

            if cfg.save_info:
                infos.append(dict(info))

            if cfg.gui and cfg.sleep_gui:
                time.sleep(float(cfg.sleep_dt))

            if _boolish_success(info.get("is_success", False)):
                successes += 1
                break

            if terminated or truncated:
                break

        save_kwargs: Dict[str, Any] = {
            "actions": np.stack(actions, axis=0) if actions else np.zeros((0,), dtype=np.float32),
        }

        if cfg.save_obs:
            save_kwargs["rgb"] = np.stack(rgbs, axis=0) if rgbs else np.zeros((0, 0, 0, 3), dtype=np.uint8)
            if proprios:
                save_kwargs["proprio"] = np.stack(proprios, axis=0)

        if cfg.save_reward_dones:
            save_kwargs["rewards"] = np.asarray(rewards, dtype=np.float32)
            save_kwargs["dones"] = np.asarray(dones, dtype=np.int8)

        if cfg.save_info and infos:
            def _to_serializable(x: Any):
                if isinstance(x, np.ndarray):
                    return x
                if isinstance(x, (np.floating, np.integer)):
                    return np.array(x)
                return x

            packed: Dict[str, Any] = {}
            keys = set().union(*[d.keys() for d in infos])
            for k in sorted(keys):
                vals = []
                ok = True
                for dct in infos:
                    v = _to_serializable(dct.get(k, None))
                    if isinstance(v, np.ndarray):
                        vals.append(v)
                    elif v is None:
                        vals.append(np.array(np.nan, dtype=np.float32))
                    else:
                        ok = False
                        break
                if ok:
                    try:
                        packed[f"info_{k}"] = np.stack(vals, axis=0)
                    except Exception:
                        pass
            save_kwargs.update(packed)

        if cfg.compress:
            np.savez_compressed(ep_path, **save_kwargs)
        else:
            np.savez(ep_path, **save_kwargs)

        if cfg.print_every_ep and ((ep + 1) % int(cfg.print_every_ep) == 0):
            sr = successes / max(1, (ep + 1))
            print(f"[collector] {ep+1}/{cfg.episodes} saved. running success={sr*100:.1f}%")

    env.close()
    sr = successes / max(1, cfg.episodes)
    print(f"Saved {cfg.episodes} episodes to {cfg.out_dir}. Success rate during collection: {sr*100:.1f}%")
    return sr


def main():
    import argparse
    ap = argparse.ArgumentParser()

    # general
    ap.add_argument("--env", type=str, default="kuka", choices=["kuka", "atlas", "atlas_sprint"])
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--out_dir", type=str, default="data/demos")
    ap.add_argument("--max_steps", type=int, default=1800)
    ap.add_argument("--gui", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sleep_gui", action="store_true")
    ap.add_argument("--sleep_dt", type=float, default=0.02)
    ap.add_argument("--start_idx", type=int, default=-1, help="start episode index; -1 = auto-append")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no_compress", action="store_true")
    ap.add_argument("--no_save_info", action="store_true")
    ap.add_argument("--no_save_reward_dones", action="store_true")
    ap.add_argument("--print_every_ep", type=int, default=0)
    ap.add_argument("--debug_first_episode", action="store_true")

    # atlas pick/place policy knobs
    ap.add_argument("--attach_after", type=int, default=10)
    ap.add_argument("--hover_z", type=float, default=0.90)
    ap.add_argument("--approach_z", type=float, default=0.72)
    ap.add_argument("--lift_z", type=float, default=0.98)
    ap.add_argument("--place_after_lift", action="store_true")
    ap.add_argument("--place_xy_gain", type=float, default=1.0)

    # atlas sprint knobs
    ap.add_argument("--sprint_yaw_gain", type=float, default=1.5)

    # kuka policy knobs
    ap.add_argument("--kuka_push_backoff", type=float, default=0.07)
    ap.add_argument("--kuka_push_through", type=float, default=0.12)
    # terrain type for atlas_sprint
    ap.add_argument(
        "--terrain_type",
        type=str,
        default="stadium",
        choices=["stadium", "pedestrian", "construction"],
        help="Terrain type for atlas_sprint: 'stadium' | 'pedestrian' | 'construction'",
    )

    args = ap.parse_args()
    args_dict = vars(args)

    # Build DemoConfig using only fields that actually exist on the dataclass
    dc_fields = set(DemoConfig.__dataclass_fields__.keys())
    filtered = {k: v for k, v in args_dict.items() if k in dc_fields}
    cfg = DemoConfig(**filtered)

    # Apply "negated" flags
    if "no_compress" in args_dict:
        cfg.compress = not bool(args_dict["no_compress"])
    if "no_save_info" in args_dict:
        cfg.save_info = not bool(args_dict["no_save_info"])
    if "no_save_reward_dones" in args_dict:
        cfg.save_reward_dones = not bool(args_dict["no_save_reward_dones"])

    collect_demos(cfg)


if __name__ == "__main__":
    main()

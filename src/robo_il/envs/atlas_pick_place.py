# src/robo_il/envs/atlas_pick_place.py
from __future__ import annotations

import math
import time
import os
import glob
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, Tuple, Optional, List

import gymnasium as gym
import numpy as np
import pybullet as p
import pybullet_data


@dataclass
class CameraConfig:
    width: int = 84
    height: int = 84
    fov: float = 60.0
    near: float = 0.02
    far: float = 4.0
    # more zoomed-out, top-down view
    eye: Tuple[float, float, float] = (0.65, 0.0, 1.5)
    target: Tuple[float, float, float] = (0.65, 0.0, 0.65)
    up: Tuple[float, float, float] = (0.0, 0.0, 1.0)


@dataclass
class EnvConfig:
    gui: bool = False
    control_hz: int = 20
    sim_hz: int = 240
    max_steps: int = 200
    dpos_scale: float = 0.03

    # task geometry
    table_xy: Tuple[float, float] = (0.65, 0.0)
    table_z: float = 0.0
    object_spawn_xy: Tuple[float, float] = (0.62, 0.10)
    goal_xy: Tuple[float, float] = (0.62, -0.10)

    # IMPORTANT for the code: "picked" should mean attached + lifted, not just a bounce.
    lift_success_z: float = 0.25  # object base z above this => "picked up" (when attached)
    place_radius: float = 0.10

    # grasping
    grasp_dist: float = 0.12  # wrist origin can be offset on this humanoid
    grasp_parent_offset: Tuple[float, float, float] = (0.0, 0.0, 0.05)

    # Stability knobs (macOS + pybullet can crash with constraints/self-collision)
    use_self_collision: bool = False  # IMPORTANT: remember to keep False to reduce heap corruption risk
    use_constraint_grasp: bool = False  # IMPORTANT: keep False; use kinematic attach instead

    # When "attached", we kinematically move the object to follow the wrist.
    # This avoids createConstraint/removeConstraint (often implicated in crashes).
    attach_kinematic_max_step: float = 0.06  # max meters per control step (prevents teleport jitter)

    camera: CameraConfig = field(default_factory=CameraConfig)


class AtlasPickPlaceEnv(gym.Env):
    """
    Atlas-style humanoid: fixed base (no walking), right-arm IK reach + grasp + lift.

    Action (4D):
      [dx, dy, dz, grip]
      - dx,dy,dz are end-effector target deltas in meters (scaled by cfg.dpos_scale)
      - grip > 0 attaches object (if near); grip < 0 releases

    Notes:
      - To reduce macOS heap-corruption crashes, this env defaults to:
        - self-collision OFF
        - constraint-based grasp OFF (uses kinematic attach)
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    # These defaults were originally for pybullet_data humanoid/humanoid.urdf.
    # For Atlas v4 they may be different; use --dump_joints to identify.
    DEFAULT_EE_LINK_INDEX: Optional[int] = 5  # right_wrist link index (placeholder; verify for Atlas v4)
    DEFAULT_ARM_JOINT_INDICES: Optional[List[int]] = [1, 3, 4]  # chest + right_shoulder + right_elbow (placeholder)

    def __init__(self, cfg: Optional[EnvConfig] = None):
        super().__init__()
        self.cfg = cfg or EnvConfig()

        self.dt = 1.0 / self.cfg.control_hz
        self.sim_steps_per_ctrl = int(self.cfg.sim_hz / self.cfg.control_hz)
        assert self.sim_steps_per_ctrl >= 1

        self.action_space = gym.spaces.Box(
            low=np.array([-1, -1, -1, -1], dtype=np.float32),
            high=np.array([1, 1, 1, 1], dtype=np.float32),
            dtype=np.float32,
        )
        self.observation_space = gym.spaces.Dict(
            {
                "rgb": gym.spaces.Box(
                    low=0,
                    high=255,
                    shape=(self.cfg.camera.height, self.cfg.camera.width, 3),
                    dtype=np.uint8,
                ),
            }
        )

        self.client_id: Optional[int] = None
        self.robot_id: Optional[int] = None
        self.obj_id: Optional[int] = None
        self.goal_id: Optional[int] = None
        self.hand_target_id: Optional[int] = None  # visual dot

        # If you ever re-enable constraint grasp, we keep the field
        self.grasp_cid: Optional[int] = None

        # Kinematic attach state (recommended)
        self.attached: bool = False
        self._attach_local_offset: Optional[np.ndarray] = None  # object local offset in EE frame (world-space approx)

        self.ee_link: Optional[int] = None
        self.arm_joints: Optional[List[int]] = None

        self._step = 0
        self._last_rgb: Optional[np.ndarray] = None

        # EE target position (world)
        self._ee_target_pos = np.array([0.72, 0.10, 0.80], dtype=np.float32)

        # grip state: -1 open, +1 close
        self._grip = -1.0

    # ----------------------------
    # lifecycle
    # ----------------------------
    def close(self):
        if self.client_id is not None:
            p.disconnect(self.client_id)
            self.client_id = None

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        self._step = 0
        self._grip = -1.0
        self._last_rgb = None

        self.grasp_cid = None
        self.attached = False
        self._attach_local_offset = None

        if self.client_id is None:
            mode = p.GUI if self.cfg.gui else p.DIRECT
            self.client_id = p.connect(mode)
        else:
            p.resetSimulation(physicsClientId=self.client_id)

        p.setGravity(0, 0, -9.81, physicsClientId=self.client_id)
        p.setTimeStep(1.0 / self.cfg.sim_hz, physicsClientId=self.client_id)

        # Keep pybullet_data as the default search path for built-in assets (plane.urdf, etc.)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())

        # ground & table
        plane_path = os.path.join(pybullet_data.getDataPath(), "plane.urdf")
        p.loadURDF(plane_path, physicsClientId=self.client_id)
        self._spawn_table()

        # robot
        atlas_urdf = self._find_atlas_urdf()
        print("Loaded URDF:", atlas_urdf)  # Debug: show which URDF is loaded

        flags = 0
        if self.cfg.use_self_collision:
            flags |= p.URDF_USE_SELF_COLLISION

        # IMPORTANT: pybullet only keeps one additionalSearchPath; switch to Atlas dir only during load
        atlas_assets_dir = os.path.dirname(atlas_urdf)

        p.setAdditionalSearchPath(atlas_assets_dir)
        self.robot_id = p.loadURDF(
            atlas_urdf,
            [0.0, 0.0, 0.0],
            p.getQuaternionFromEuler([0, 0, 0]),
            useFixedBase=True,  # IMPORTANT: stable demos
            flags=flags,
            physicsClientId=self.client_id,
        )
        # restore search path so later loads of plane.urdf etc always work
        p.setAdditionalSearchPath(pybullet_data.getDataPath())

        # choose ee + joints
        self.ee_link = self.DEFAULT_EE_LINK_INDEX
        self.arm_joints = self.DEFAULT_ARM_JOINT_INDICES
        if self.ee_link is None or self.arm_joints is None:
            raise RuntimeError(
                "Atlas env needs ee_link + arm_joints set.\n"
                "Run: python -m robo_il.envs.atlas_pick_place --dump_joints\n"
                "Then paste the output and we’ll fill DEFAULT_EE_LINK_INDEX + DEFAULT_ARM_JOINT_INDICES."
            )

        # spawn object and goal
        self._spawn_object_and_goal()

        # EE target dot
        self._spawn_hand_target_marker()

        # set initial EE target above object
        ox, oy, _oz = p.getBasePositionAndOrientation(self.obj_id, physicsClientId=self.client_id)[0]
        self._ee_target_pos = np.array([ox, oy, 0.86], dtype=np.float32)

        # settle
        for _ in range(30):
            p.stepSimulation(physicsClientId=self.client_id)

        obs = self._get_obs()
        info = self._get_info()
        return obs, info

    def step(self, action: np.ndarray):
        self._step += 1
        action = np.asarray(action, dtype=np.float32).clip(-1, 1)

        # update target
        dpos = action[:3] * self.cfg.dpos_scale
        self._ee_target_pos = self._ee_target_pos + dpos
        # clamp region above table
        self._ee_target_pos[0] = float(np.clip(self._ee_target_pos[0], 0.45, 0.95))
        self._ee_target_pos[1] = float(np.clip(self._ee_target_pos[1], -0.35, 0.35))
        self._ee_target_pos[2] = float(np.clip(self._ee_target_pos[2], 0.55, 1.15))

        # grip
        gcmd = float(action[3])
        if gcmd > 0.2:
            self._grip = 1.0
        elif gcmd < -0.2:
            self._grip = -1.0

        # control arm toward target
        self._apply_right_arm_ik(self._ee_target_pos)

        # update hand-target visual dot
        if self.hand_target_id is not None:
            p.resetBasePositionAndOrientation(
                self.hand_target_id,
                self._ee_target_pos.tolist(),
                p.getQuaternionFromEuler([0, 0, 0]),
                physicsClientId=self.client_id,
            )

        # grasp attach/release
        if self.cfg.use_constraint_grasp:
            # (not recommended on macOS)
            if self._grip > 0 and self.grasp_cid is None:
                self._maybe_attach_object_constraint()
            if self._grip < 0 and self.grasp_cid is not None:
                p.removeConstraint(self.grasp_cid, physicsClientId=self.client_id)
                self.grasp_cid = None
        else:
            # recommended: kinematic attach
            if self._grip > 0 and not self.attached:
                self._maybe_attach_object_kinematic()
            if self._grip < 0 and self.attached:
                self._detach_object_kinematic()

        # step sim
        for _ in range(self.sim_steps_per_ctrl):
            # If attached, keep object following wrist during sim ticks too
            if self.attached and (not self.cfg.use_constraint_grasp):
                self._update_attached_object_kinematic()
            p.stepSimulation(physicsClientId=self.client_id)
            if self.cfg.gui:
                time.sleep(1.0 / self.cfg.sim_hz)

        obs = self._get_obs()

        picked = self._is_picked()
        placed = self._is_placed()

        success = bool(picked or placed)
        reward = 1.0 if success else 0.0
        terminated = success
        truncated = self._step >= self.cfg.max_steps

        info = self._get_info()
        info.update({"picked": picked, "placed": placed, "is_success": success})
        return obs, reward, terminated, truncated, info

    def render(self):
        if self._last_rgb is None:
            self._last_rgb = self._render_rgb()
        return self._last_rgb

    # ----------------------------
    # helpers
    # ----------------------------
    def _spawn_table(self):
        half_extents = [0.35, 0.30, 0.02]
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents, physicsClientId=self.client_id)
        vis = p.createVisualShape(
            p.GEOM_BOX, halfExtents=half_extents, rgbaColor=[0.95, 0.95, 0.95, 1.0], physicsClientId=self.client_id
        )
        p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=col,
            baseVisualShapeIndex=vis,
            basePosition=[self.cfg.table_xy[0], self.cfg.table_xy[1], self.cfg.table_z + half_extents[2]],
            baseOrientation=p.getQuaternionFromEuler([0, 0, 0]),
            physicsClientId=self.client_id,
        )

    def _spawn_object_and_goal(self):
        # object (bright red cube)
        cube_half = 0.02
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[cube_half] * 3, physicsClientId=self.client_id)
        vis = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[cube_half] * 3,
            rgbaColor=[0.90, 0.10, 0.10, 1.0],
            physicsClientId=self.client_id,
        )
        x, y = self.cfg.object_spawn_xy
        self.obj_id = p.createMultiBody(
            baseMass=0.2,
            baseCollisionShapeIndex=col,
            baseVisualShapeIndex=vis,
            basePosition=[x, y, self.cfg.table_z + 0.07],
            baseOrientation=p.getQuaternionFromEuler([0, 0, 0]),
            physicsClientId=self.client_id,
        )
        p.changeDynamics(self.obj_id, -1, lateralFriction=1.0, physicsClientId=self.client_id)

        # goal (green disk)
        gx, gy = self.cfg.goal_xy
        gvis = p.createVisualShape(
            p.GEOM_CYLINDER,
            radius=0.06,
            length=0.005,
            rgbaColor=[0.10, 0.85, 0.20, 1.0],
            physicsClientId=self.client_id,
        )
        self.goal_id = p.createMultiBody(
            baseMass=0,
            baseVisualShapeIndex=gvis,
            basePosition=[gx, gy, self.cfg.table_z + 0.045],
            baseOrientation=p.getQuaternionFromEuler([0, 0, 0]),
            physicsClientId=self.client_id,
        )

    def _spawn_hand_target_marker(self):
        vis = p.createVisualShape(
            p.GEOM_SPHERE, radius=0.015, rgbaColor=[0.20, 0.40, 0.95, 1.0], physicsClientId=self.client_id
        )
        self.hand_target_id = p.createMultiBody(
            baseMass=0,
            baseVisualShapeIndex=vis,
            basePosition=self._ee_target_pos.tolist(),
            baseOrientation=p.getQuaternionFromEuler([0, 0, 0]),
            physicsClientId=self.client_id,
        )

    def _apply_right_arm_ik(self, ee_target_world: np.ndarray):
        assert self.robot_id is not None
        assert self.ee_link is not None
        assert self.arm_joints is not None

        # keep palm roughly facing down
        ee_orn = p.getQuaternionFromEuler([math.pi, 0, -math.pi / 2])

        q_full = p.calculateInverseKinematics(
            self.robot_id,
            self.ee_link,
            ee_target_world.tolist(),
            ee_orn,
            maxNumIterations=150,
            residualThreshold=1e-4,
            physicsClientId=self.client_id,
        )

        for j in self.arm_joints:
            p.setJointMotorControl2(
                self.robot_id,
                j,
                p.POSITION_CONTROL,
                targetPosition=float(q_full[j]),
                force=250,
                physicsClientId=self.client_id,
            )

    # -------- Grasping: recommended (kinematic attach) --------
    def _maybe_attach_object_kinematic(self):
        """If close enough, enter 'attached' state and remember offset from wrist to object."""
        assert self.robot_id is not None and self.obj_id is not None and self.ee_link is not None

        ee_pos = np.array(
            p.getLinkState(self.robot_id, self.ee_link, physicsClientId=self.client_id)[0], dtype=np.float32
        )
        obj_pos = np.array(
            p.getBasePositionAndOrientation(self.obj_id, physicsClientId=self.client_id)[0], dtype=np.float32
        )

        if float(np.linalg.norm(ee_pos - obj_pos)) < float(self.cfg.grasp_dist):
            px, py, pz = self.cfg.grasp_parent_offset
            # Store desired object position relative to EE in world coords (approx)
            self._attach_local_offset = np.array([px, py, pz], dtype=np.float32)
            self.attached = True

            # Make object a bit "stickier" while attached
            p.changeDynamics(self.obj_id, -1, lateralFriction=2.0, physicsClientId=self.client_id)
            p.changeDynamics(self.obj_id, -1, linearDamping=0.9, angularDamping=0.9, physicsClientId=self.client_id)

            # Snap once immediately
            self._update_attached_object_kinematic()

    def _update_attached_object_kinematic(self):
        """Move object toward EE+offset with a max step, to avoid teleport explosions."""
        if not self.attached:
            return
        assert self.robot_id is not None and self.obj_id is not None and self.ee_link is not None
        assert self._attach_local_offset is not None

        ee_pos = np.array(
            p.getLinkState(self.robot_id, self.ee_link, physicsClientId=self.client_id)[0], dtype=np.float32
        )
        target = ee_pos + self._attach_local_offset

        cur_pos, _cur_orn = p.getBasePositionAndOrientation(self.obj_id, physicsClientId=self.client_id)
        cur_pos = np.array(cur_pos, dtype=np.float32)

        delta = target - cur_pos
        d = float(np.linalg.norm(delta) + 1e-9)
        max_step = float(self.cfg.attach_kinematic_max_step)
        if d > max_step:
            target = cur_pos + (delta / d) * max_step

        # Keep cube upright
        p.resetBasePositionAndOrientation(
            self.obj_id,
            target.tolist(),
            p.getQuaternionFromEuler([0.0, 0.0, 0.0]),
            physicsClientId=self.client_id,
        )

        # Zero velocities to reduce jitter
        p.resetBaseVelocity(self.obj_id, [0, 0, 0], [0, 0, 0], physicsClientId=self.client_id)

    def _detach_object_kinematic(self):
        """Exit attached state; restore dynamics a bit."""
        if not self.attached:
            return
        assert self.obj_id is not None
        self.attached = False
        self._attach_local_offset = None
        p.changeDynamics(self.obj_id, -1, lateralFriction=1.0, physicsClientId=self.client_id)
        p.changeDynamics(self.obj_id, -1, linearDamping=0.04, angularDamping=0.04, physicsClientId=self.client_id)

    # -------- Grasping: optional (constraint) --------
    def _maybe_attach_object_constraint(self):
        """Attach object to end-effector if close enough (fake grasp). NOT recommended on macOS."""
        assert self.robot_id is not None and self.obj_id is not None and self.ee_link is not None
        ee_pos = np.array(
            p.getLinkState(self.robot_id, self.ee_link, physicsClientId=self.client_id)[0], dtype=np.float32
        )
        obj_pos = np.array(
            p.getBasePositionAndOrientation(self.obj_id, physicsClientId=self.client_id)[0], dtype=np.float32
        )

        if float(np.linalg.norm(ee_pos - obj_pos)) < float(self.cfg.grasp_dist):
            px, py, pz = self.cfg.grasp_parent_offset
            self.grasp_cid = p.createConstraint(
                parentBodyUniqueId=self.robot_id,
                parentLinkIndex=self.ee_link,
                childBodyUniqueId=self.obj_id,
                childLinkIndex=-1,
                jointType=p.JOINT_FIXED,
                jointAxis=[0, 0, 0],
                parentFramePosition=[px, py, pz],
                childFramePosition=[0.0, 0.0, 0.0],
                physicsClientId=self.client_id,
            )

    def _render_rgb(self) -> np.ndarray:
        cam = self.cfg.camera
        view = p.computeViewMatrix(cam.eye, cam.target, cam.up)
        proj = p.computeProjectionMatrixFOV(cam.fov, cam.width / cam.height, cam.near, cam.far)
        img = p.getCameraImage(
            cam.width,
            cam.height,
            view,
            proj,
            renderer=p.ER_BULLET_HARDWARE_OPENGL if self.cfg.gui else p.ER_TINY_RENDERER,
            physicsClientId=self.client_id,
        )
        rgba = np.array(img[2], dtype=np.uint8).reshape(cam.height, cam.width, 4)
        rgb = rgba[..., :3]
        return rgb

    def _get_obs(self) -> Dict[str, np.ndarray]:
        rgb = self._render_rgb()
        self._last_rgb = rgb
        return {"rgb": rgb}

    def _get_info(self) -> Dict[str, np.ndarray]:
        assert self.obj_id is not None
        obj_pos, _ = p.getBasePositionAndOrientation(self.obj_id, physicsClientId=self.client_id)
        info = {
            "obj_pos": np.array(obj_pos, dtype=np.float32),
            "step": np.array([self._step], dtype=np.int32),
        }
        if self.goal_id is not None:
            gpos, _ = p.getBasePositionAndOrientation(self.goal_id, physicsClientId=self.client_id)
            info["goal_pos"] = np.array(gpos, dtype=np.float32)

        info["ee_target"] = self._ee_target_pos.copy()

        # Attached flag (works for both modes)
        attached_flag = 1 if (self.attached or (self.grasp_cid is not None)) else 0
        info["attached"] = np.array([attached_flag], dtype=np.int32)
        return info

    def _is_picked(self) -> bool:
        # picked requires attachment + lifted height
        attached_now = self.attached or (self.grasp_cid is not None)
        if not attached_now:
            return False
        assert self.obj_id is not None
        z = p.getBasePositionAndOrientation(self.obj_id, physicsClientId=self.client_id)[0][2]
        return bool(z > self.cfg.lift_success_z)

    def _is_placed(self) -> bool:
        if self.goal_id is None or self.obj_id is None:
            return False
        obj = np.array(
            p.getBasePositionAndOrientation(self.obj_id, physicsClientId=self.client_id)[0][:2], dtype=np.float32
        )
        goal = np.array(
            p.getBasePositionAndOrientation(self.goal_id, physicsClientId=self.client_id)[0][:2], dtype=np.float32
        )
        return bool(float(np.linalg.norm(obj - goal)) < self.cfg.place_radius)

    def _find_atlas_urdf(self) -> str:
        """
        Prefer the Atlas URDF vendored into this repo under:
          assets/robots/atlas/atlas_description/atlas_v4_with_multisense.urdf

        Fall back to pybullet_data search if it isn't found.
        """
        # src/robo_il/envs/atlas_pick_place.py -> repo root is 3 parents up
        repo_root = Path(__file__).resolve().parents[3]

        local_urdf = repo_root / "assets/robots/atlas/atlas_description/atlas_v4_with_multisense.urdf"
        if local_urdf.exists():
            return str(local_urdf)

        # Fallback: search inside pybullet_data (old behavior)
        base = pybullet_data.getDataPath()
        patterns = [
            os.path.join(base, "**", "*atlas*.urdf"),
            os.path.join(base, "**", "*Atlas*.urdf"),
            os.path.join(base, "**", "*humanoid*.urdf"),
        ]
        matches: List[str] = []
        for pat in patterns:
            matches += glob.glob(pat, recursive=True)

        matches = sorted(matches, key=lambda s: ("atlas" not in s.lower(), len(s)))
        if not matches:
            raise FileNotFoundError(
                f"Could not find Atlas URDF.\n"
                f"Tried local: {local_urdf}\n"
                f"Also searched under pybullet_data: {base}"
            )
        return matches[0]


# ---- convenience: dump joints for URDF ----
def _dump_joints():
    cid = p.connect(p.DIRECT)

    env = AtlasPickPlaceEnv(EnvConfig(gui=False))
    urdf = env._find_atlas_urdf()

    # Switch search path to Atlas dir only while loading Atlas
    urdf_dir = os.path.dirname(urdf)
    p.setAdditionalSearchPath(urdf_dir)
    rid = p.loadURDF(urdf, [0, 0, 0], useFixedBase=True)

    print("URDF:", urdf)
    print("numJoints:", p.getNumJoints(rid))
    for j in range(p.getNumJoints(rid)):
        info = p.getJointInfo(rid, j)
        jname = info[1].decode("utf-8", errors="ignore")
        lname = info[12].decode("utf-8", errors="ignore")
        jtype = info[2]
        print(f"{j:03d}  type={jtype}  joint={jname:30s}  link={lname}")

    p.disconnect(cid)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--dump_joints", action="store_true")
    args = ap.parse_args()
    if args.dump_joints:
        _dump_joints()

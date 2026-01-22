from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, Tuple, Optional

import gymnasium as gym
import numpy as np
import pybullet as p
import pybullet_data


@dataclass
class CameraConfig:
    width: int = 256
    height: int = 256
    fov: float = 60.0
    near: float = 0.02
    far: float = 2.0

    # I'm using yaw/pitch camera instead of (eye, target, up) to avoid blank renders on macOS.
    target: Tuple[float, float, float] = (0.55, 0.0, 0.10)
    distance: float = 1.05
    yaw: float = 45.0
    pitch: float = -35.0
    roll: float = 0.0
    up_axis: int = 2


@dataclass
class EnvConfig:
    gui: bool = False
    control_hz: int = 20
    sim_hz: int = 240
    max_steps: int = 300
    dpos_scale: float = 0.02
    grip_speed: float = 0.03
    place_radius: float = 0.10
    lift_height: float = 0.12
    camera: CameraConfig = field(default_factory=CameraConfig)


class KukaPickPlaceEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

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
                "proprio": gym.spaces.Box(
                    low=-np.pi,
                    high=np.pi,
                    shape=(7,),
                    dtype=np.float32,
                ),
            }
        )

        self.client_id: Optional[int] = None
        self.robot_id: Optional[int] = None
        self.cube_id: Optional[int] = None
        self.target_id: Optional[int] = None

        self.kuka_ee_link = 6
        self.joint_indices = list(range(7))

        self._ee_target_pos = np.array([0.55, 0.0, 0.25], dtype=np.float32)
        self._grip = -1.0
        self._step = 0
        self._last_rgb: Optional[np.ndarray] = None

    def close(self):
        if self.client_id is not None:
            p.disconnect(self.client_id)
            self.client_id = None

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        self._step = 0

        if self.client_id is None:
            mode = p.GUI if self.cfg.gui else p.DIRECT
            self.client_id = p.connect(mode)

            # IMPORTANT: Remember to set search path on *this* client so assets load reliably
            p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.client_id)
        else:
            p.resetSimulation(physicsClientId=self.client_id)
            p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.client_id)

        p.setGravity(0, 0, -9.81, physicsClientId=self.client_id)
        p.setTimeStep(1.0 / self.cfg.sim_hz, physicsClientId=self.client_id)

        p.loadURDF("plane.urdf", physicsClientId=self.client_id)
        p.loadURDF(
            "table/table.urdf",
            [0.5, 0.0, -0.65],
            p.getQuaternionFromEuler([0, 0, 0]),
            useFixedBase=True,
            physicsClientId=self.client_id,
        )

        self.robot_id = p.loadURDF(
            "kuka_iiwa/model.urdf",
            [0.0, 0.0, 0.0],
            p.getQuaternionFromEuler([0, 0, 0]),
            useFixedBase=True,
            physicsClientId=self.client_id,
        )

        init_q = [0.0, 0.6, 0.0, -1.2, 0.0, 1.0, 0.0]
        for j, q in zip(self.joint_indices, init_q):
            p.resetJointState(self.robot_id, j, q, physicsClientId=self.client_id)

        cube_xy = self._sample_xy()
        self.cube_id = p.loadURDF(
            "cube_small.urdf",
            [cube_xy[0], cube_xy[1], 0.02],
            p.getQuaternionFromEuler([0, 0, 0]),
            physicsClientId=self.client_id,
        )

        goal_xy = self._sample_xy()
        # Create a visual target marker (no URDF dependency)
        vis = p.createVisualShape(
            shapeType=p.GEOM_CYLINDER,
            radius=0.03,
            length=0.01,
            rgbaColor=[0.1, 0.8, 0.2, 1.0],
            physicsClientId=self.client_id,
        )
        self.target_id = p.createMultiBody(
            baseMass=0,
            baseVisualShapeIndex=vis,
            basePosition=[goal_xy[0], goal_xy[1], 0.005],
            baseOrientation=p.getQuaternionFromEuler([0, 0, 0]),
            physicsClientId=self.client_id,
        )

        self._ee_target_pos = np.array([0.55, 0.0, 0.25], dtype=np.float32)
        self._grip = -1.0

        for _ in range(30):
            p.stepSimulation(physicsClientId=self.client_id)

        obs = self._get_obs()
        info = self._get_info()
        return obs, info

    def step(self, action: np.ndarray):
        self._step += 1
        action = np.asarray(action, dtype=np.float32).clip(-1, 1)

        dpos = action[:3] * self.cfg.dpos_scale
        gcmd = float(action[3])

        self._ee_target_pos = self._ee_target_pos + dpos
        self._ee_target_pos[0] = float(np.clip(self._ee_target_pos[0], 0.35, 0.75))
        self._ee_target_pos[1] = float(np.clip(self._ee_target_pos[1], -0.25, 0.25))
        self._ee_target_pos[2] = float(np.clip(self._ee_target_pos[2], 0.02, 0.45))

        if gcmd > 0.2:
            self._grip = min(1.0, self._grip + self.cfg.grip_speed)
        elif gcmd < -0.2:
            self._grip = max(-1.0, self._grip - self.cfg.grip_speed)

        self._apply_control(self._ee_target_pos, self._grip)

        for _ in range(self.sim_steps_per_ctrl):
            p.stepSimulation(physicsClientId=self.client_id)
            if self.cfg.gui:
                time.sleep(1.0 / self.cfg.sim_hz)

        obs = self._get_obs()
        success = self._is_success()
        reward = 1.0 if success else 0.0
        terminated = success
        truncated = self._step >= self.cfg.max_steps

        info = self._get_info()
        info["is_success"] = success

        return obs, reward, terminated, truncated, info

    def render(self):
        if self._last_rgb is None:
            self._last_rgb = self._render_rgb()
        return self._last_rgb

    def _sample_xy(self) -> Tuple[float, float]:
        x = float(self.np_random.uniform(0.45, 0.70))
        y = float(self.np_random.uniform(-0.18, 0.18))
        return x, y

    def _apply_control(self, ee_pos: np.ndarray, grip: float):
        assert self.robot_id is not None

        ee_orn = p.getQuaternionFromEuler([math.pi, 0, 0])

        q = p.calculateInverseKinematics(
            self.robot_id,
            self.kuka_ee_link,
            ee_pos.tolist(),
            ee_orn,
            maxNumIterations=100,
            residualThreshold=1e-4,
            physicsClientId=self.client_id,
        )

        for j in self.joint_indices:
            p.setJointMotorControl2(
                self.robot_id,
                j,
                p.POSITION_CONTROL,
                targetPosition=float(q[j]),
                force=400,
                physicsClientId=self.client_id,
            )

        assert self.cube_id is not None
        if grip > 0.2:
            p.changeDynamics(self.cube_id, -1, lateralFriction=2.0, physicsClientId=self.client_id)
        else:
            p.changeDynamics(self.cube_id, -1, lateralFriction=0.6, physicsClientId=self.client_id)

    def _render_rgb(self) -> np.ndarray:
        """
        Robust headless rendering on macOS:
        - Use computeViewMatrixFromYawPitchRoll looking at the workspace
        - Use Tiny renderer when headless to avoid blank frames
        """
        assert self.client_id is not None

        cam = self.cfg.camera

        view = p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=list(cam.target),
            distance=float(cam.distance),
            yaw=float(cam.yaw),
            pitch=float(cam.pitch),
            roll=float(cam.roll),
            upAxisIndex=int(cam.up_axis),
            physicsClientId=self.client_id,
        )

        aspect = float(cam.width) / float(cam.height)
        proj = p.computeProjectionMatrixFOV(
            fov=float(cam.fov),
            aspect=aspect,
            nearVal=float(cam.near),
            farVal=float(cam.far),
            physicsClientId=self.client_id,
        )

        # IMPORTANT: Tiny renderer is most reliable in DIRECT mode on my macOS.
        # Hardware OpenGL rendering can produce blank/white frames headlessly.
        renderer = p.ER_BULLET_HARDWARE_OPENGL if self.cfg.gui else p.ER_TINY_RENDERER

        w, h, rgba, depth, seg = p.getCameraImage(
            width=int(cam.width),
            height=int(cam.height),
            viewMatrix=view,
            projectionMatrix=proj,
            renderer=renderer,
            physicsClientId=self.client_id,
        )

        rgba = np.array(rgba, dtype=np.uint8).reshape(int(h), int(w), 4)
        rgb = rgba[:, :, :3].copy()
        return rgb

    def _get_obs(self) -> Dict[str, np.ndarray]:
        rgb = self._render_rgb()
        self._last_rgb = rgb

        assert self.robot_id is not None
        q = []
        for j in self.joint_indices:
            js = p.getJointState(self.robot_id, j, physicsClientId=self.client_id)
            q.append(js[0])
        proprio = np.array(q, dtype=np.float32)

        return {"rgb": rgb, "proprio": proprio}

    def _get_info(self) -> Dict[str, np.ndarray]:
        assert self.cube_id is not None
        assert self.target_id is not None
        cube_pos, _ = p.getBasePositionAndOrientation(self.cube_id, physicsClientId=self.client_id)
        goal_pos, _ = p.getBasePositionAndOrientation(self.target_id, physicsClientId=self.client_id)
        return {
            "cube_pos": np.array(cube_pos, dtype=np.float32),
            "goal_pos": np.array(goal_pos, dtype=np.float32),
            "ee_target": self._ee_target_pos.copy(),
            "grip": np.array([self._grip], dtype=np.float32),
            "step": np.array([self._step], dtype=np.int32),
        }

    def _is_success(self) -> bool:
        assert self.cube_id is not None
        assert self.target_id is not None
        cube_pos, _ = p.getBasePositionAndOrientation(self.cube_id, physicsClientId=self.client_id)
        goal_pos, _ = p.getBasePositionAndOrientation(self.target_id, physicsClientId=self.client_id)

        # Push-to-goal success: cube within radius in XY plane
        d = np.linalg.norm(np.array(cube_pos[:2]) - np.array(goal_pos[:2]))
        return bool(d < self.cfg.place_radius)

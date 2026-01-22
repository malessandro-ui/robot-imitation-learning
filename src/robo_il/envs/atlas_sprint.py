# src/robo_il/envs/atlas_sprint.py , Marc Sylvestre Project v27.5)
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple, List

import gymnasium as gym
import numpy as np
import pybullet as p
import pybullet_data


@dataclass
class CameraConfig:
    width: int = 1280
    height: int = 720
    fov: float = 60.0
    near: float = 0.02
    far: float = 8.0

    chase_back: float = 2.2
    chase_up: float = 1.2
    look_ahead: float = 1.0


@dataclass
class EnvConfig:
    gui: bool = False
    control_hz: int = 20
    sim_hz: int = 240
    max_steps: int = 600

    # Terrain selection
    terrain_type: str = "stadium"  # "stadium" | "pedestrian" | "construction"

    # sprint task
    start_xy: Tuple[float, float] = (0.0, 0.0)
    goal_xy: Tuple[float, float] = (8.0, 0.0)
    goal_radius: float = 0.35

    # termination (tune per URDF)
    fall_z: float = 0.75
    max_tilt_rad: float = 1.1  # ~63 degrees

    # physics stability
    num_solver_iters: int = 120
    num_substeps: int = 1
    enable_cone_friction: bool = True

    # reward weights
    progress_w: float = 1.0
    alive_bonus: float = 0.02
    ctrl_w: float = 0.0015
    yaw_align_w: float = 0.05

    # ---- Arm pose + swing tuning ----
    arm_tuck_shx: float = 0.05
    arm_base_shy: float = -0.25
    arm_base_ely: float = 1.05
    arm_base_elx: float = 0.0
    arm_swing_shy_amp: float = 0.90
    arm_swing_ely_amp: float = 0.25
    arm_swing_speed_gain: float = 1.0
    arm_swing_phase_lead: float = 0.0

    arm_shx_clip: Tuple[float, float] = (-0.4, 0.4)
    arm_shy_clip: Tuple[float, float] = (-1.6, 1.6)
    arm_ely_clip: Tuple[float, float] = (0.2, 2.2)

    arm_force: float = 120.0
    arm_pos_gain: float = 0.35
    arm_vel_gain: float = 0.15

    # ---- Pedestrian / Construction base dims ----
    street_length: float = 34.0
    lane_width: float = 2.2
    lane_clear_margin: float = 0.65  # extra clearance from lane edge to any obstacles
    curb_height: float = 0.06
    curb_thickness: float = 0.12
    sidewalk_width: float = 1.8

    # ---- Construction zone richness , includes various obstacles/ common daily items in this zone ----
    construction_seed: int = 0
    construction_cones: int = 90
    construction_barriers: int = 16
    construction_frames: int = 10
    construction_tape_lines: int = 10
    construction_visual_only: bool = False  # if True: fewer collisions (faster), still looks dense

    camera: CameraConfig = field(default_factory=CameraConfig)


class AtlasSprintEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(self, cfg: Optional[EnvConfig] = None):
        super().__init__()
        self.cfg = cfg or EnvConfig()

        self.dt = 1.0 / self.cfg.control_hz
        self.sim_steps_per_ctrl = int(self.cfg.sim_hz / self.cfg.control_hz)
        assert self.sim_steps_per_ctrl >= 1

        # Action: [speed_scale, yaw_rate_scale] in env code.
        self.action_space = gym.spaces.Box(
            low=np.array([-1, -1], dtype=np.float32),
            high=np.array([1, 1], dtype=np.float32),
            dtype=np.float32,
        )

        self.observation_space = gym.spaces.Dict(
            {
                "rgb": gym.spaces.Box(
                    low=0,
                    high=255,
                    shape=(self.cfg.camera.height, self.cfg.camera.width, 3),
                    dtype=np.uint8,
                )
            }
        )

        self.client_id: Optional[int] = None
        self.robot_id: Optional[int] = None
        self.goal_id: Optional[int] = None
        self.start_id: Optional[int] = None

        self._step = 0
        self._last_rgb: Optional[np.ndarray] = None
        self._prev_dist: float = 0.0

        self._gait_phase = 0.0
        self._gait_period = 0.8

        self._joint_name_to_idx: Optional[Dict[str, int]] = None
        self._arm_map: Dict[str, Optional[int]] = {}

        self._terrain_ids: List[int] = []

    def close(self):
        if self.client_id is not None:
            p.disconnect(self.client_id)
            self.client_id = None

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        self._step = 0
        self._last_rgb = None
        self._gait_phase = 0.0
        self._terrain_ids = []

        if self.client_id is None:
            mode = p.GUI if self.cfg.gui else p.DIRECT
            self.client_id = p.connect(mode)
        else:
            p.resetSimulation(physicsClientId=self.client_id)

        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81, physicsClientId=self.client_id)
        p.setTimeStep(1.0 / self.cfg.sim_hz, physicsClientId=self.client_id)

        p.setPhysicsEngineParameter(
            numSolverIterations=int(self.cfg.num_solver_iters),
            numSubSteps=int(self.cfg.num_substeps),
            enableConeFriction=int(bool(self.cfg.enable_cone_friction)),
            physicsClientId=self.client_id,
        )

        # Terrain select
        if self.cfg.terrain_type == "stadium":
            self._load_stadium()
        elif self.cfg.terrain_type == "pedestrian":
            self._load_pedestrian_street(seed=seed)
        elif self.cfg.terrain_type == "construction":
            self._load_construction_zone(seed=seed)
        else:
            raise ValueError(f"Unknown terrain_type: {self.cfg.terrain_type}")

        self._spawn_markers()

        atlas_urdf = self._find_atlas_urdf()
        atlas_assets_dir = os.path.dirname(atlas_urdf)
        p.setAdditionalSearchPath(atlas_assets_dir)

        sx, sy = self.cfg.start_xy
        self.robot_id = p.loadURDF(
            atlas_urdf,
            [sx, sy, 1.05],
            p.getQuaternionFromEuler([0, 0, 0]),
            useFixedBase=False,
            flags=0,
            physicsClientId=self.client_id,
        )

        p.changeDynamics(
            self.robot_id,
            -1,
            lateralFriction=1.2,
            spinningFriction=0.02,
            rollingFriction=0.01,
            linearDamping=0.04,
            angularDamping=0.06,
            physicsClientId=self.client_id,
        )

        for _ in range(30):
            p.stepSimulation(physicsClientId=self.client_id)

        self._prev_dist = self._dist_to_goal()

        self._joint_name_to_idx = self._build_joint_name_map()
        self._arm_map = self._setup_arm_joint_map(self._joint_name_to_idx)

        self._apply_arm_pose(speed_scale=0.0)

        obs = self._get_obs()
        info = self._get_info(progress=0.0, fallen=0, is_success=0)
        return obs, info

    def step(self, action: np.ndarray):
        self._step += 1
        a = np.asarray(action, dtype=np.float32)

        # backward compatible flow:
        if a.shape[0] >= 3:
            vx, vy, yaw_rate = float(a[0]), float(a[1]), float(a[2])
            speed_scale = float(np.clip(math.sqrt(vx * vx + vy * vy), -1.0, 1.0))
            yaw_scale = float(np.clip(yaw_rate, -1.0, 1.0))
        else:
            a = a.clip(-1, 1)
            speed_scale = float(a[0])
            yaw_scale = float(a[1])

        self._gait_phase += self.dt / self._gait_period
        if self._gait_phase > 1.0:
            self._gait_phase -= 1.0

        # --- Leg gait , aiming for athletic motion ---
        max_step_length = 0.85
        max_step_height = 0.45
        step_length = max_step_length * speed_scale
        step_height = max_step_height * (0.7 + 0.3 * abs(speed_scale))

        stance_ratio = 0.35

        stance = {"hpx": 0.0, "hpy": -0.7, "kny": 1.2, "aky": -0.5, "akx": 0.0}
        swing = {"hpx": 0.0, "hpy": 0.2, "kny": 0.2, "aky": -0.15, "akx": 0.0}

        joint_targets: Dict[str, float] = {}

        for side in ["l", "r"]:
            leg_phase = self._gait_phase if side == "l" else (self._gait_phase + 0.5) % 1.0
            in_stance_bucket = leg_phase >= stance_ratio
            if not in_stance_bucket:
                swing_phase = float(np.clip(leg_phase / stance_ratio, 0.0, 1.0))
                jt = dict(swing)
                jt["hpy"] = float(jt["hpy"] + step_length * (0.35 + 0.65 * swing_phase))
                jt["kny"] = float(1.0 + 0.6 * math.sin(math.pi * swing_phase))
                jt["aky"] = float(-0.2)
                jt["hpy"] = float(jt["hpy"] + 0.35 * step_height * math.sin(math.pi * swing_phase))
            else:
                jt = dict(stance)
                jt["hpy"] = float(jt["hpy"] - 0.25 * abs(speed_scale))

            for j in ["hpz", "hpx", "hpy", "kny", "aky", "akx"]:
                joint_targets[f"{side}_leg_{j}"] = float(jt.get(j, 0.0))

        self._apply_arm_pose(speed_scale=speed_scale, extra_targets=joint_targets)

        if self._joint_name_to_idx is None:
            raise RuntimeError("joint_name_to_idx not initialized. Call reset() first.")

        for jname, target in joint_targets.items():
            idx = self._joint_name_to_idx.get(jname, None)
            if idx is None:
                continue
            p.setJointMotorControl2(
                bodyUniqueId=self.robot_id,
                jointIndex=idx,
                controlMode=p.POSITION_CONTROL,
                targetPosition=float(target),
                force=220.0,
                positionGain=0.55,
                velocityGain=0.22,
                physicsClientId=self.client_id,
            )

        for _ in range(self.sim_steps_per_ctrl):
            p.stepSimulation(physicsClientId=self.client_id)
            if self.cfg.gui:
                time.sleep(1.0 / self.cfg.sim_hz)

        obs = self._get_obs()

        dist = self._dist_to_goal()
        progress = float(self._prev_dist - dist)
        self._prev_dist = dist

        fallen = int(self._is_fallen())
        is_success = int(dist < float(self.cfg.goal_radius) and not fallen)

        terminated = bool(is_success or fallen)
        truncated = bool(self._step >= self.cfg.max_steps)

        reward = 0.0
        reward += float(self.cfg.progress_w) * progress
        reward += float(self.cfg.alive_bonus)
        reward += float(self.cfg.yaw_align_w) * self._facing_goal_bonus()
        reward -= float(self.cfg.ctrl_w) * float(np.sum(np.asarray(action, dtype=np.float32) ** 2))

        info = self._get_info(progress=progress, fallen=fallen, is_success=is_success)
        return obs, float(reward), terminated, truncated, info

    def render(self):
        if self._last_rgb is None:
            self._last_rgb = self._render_rgb()
        return self._last_rgb
    # TERRAIN LOADERS
    def _load_stadium(self):
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../"))
        stadium_dir = os.path.join(
            project_root,
            "assets/robots/atlas/pybullet-gym/pybulletgym/envs/assets/scenes/stadium",
        )
        stadium_sdf = os.path.join(stadium_dir, "stadium.sdf")
        if not os.path.exists(stadium_sdf):
            raise FileNotFoundError(f"stadium.sdf not found at {stadium_sdf}")

        p.setAdditionalSearchPath(stadium_dir)
        stadium_objects = p.loadSDF(stadium_sdf, physicsClientId=self.client_id)
        for obj_id in stadium_objects:
            p.resetBasePositionAndOrientation(obj_id, [0, 0, 0], [0, 0, 0, 1], physicsClientId=self.client_id)
            self._terrain_ids.append(int(obj_id))

    def _load_pedestrian_street(self, seed: Optional[int] = None):
        self._make_asphalt_with_sidewalks(seed=seed, add_construction=False)

    def _load_construction_zone(self, seed: Optional[int] = None):
        # Base sand terrain + construction objects
        self._make_sand_with_construction(seed=seed)

    def _make_sand_with_construction(self, seed: Optional[int]):
        assert self.client_id is not None

        rng_seed = int(self.cfg.construction_seed)
        if seed is not None:
            rng_seed = rng_seed ^ int(seed)
        rng = np.random.default_rng(rng_seed)

        # --- Sand ground plane ---
        sand_color = [0.92, 0.85, 0.65, 1.0]  
        plane_shape = p.createCollisionShape(p.GEOM_PLANE, physicsClientId=self.client_id)
        plane_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=plane_shape,
            basePosition=[0, 0, 0],
            baseOrientation=[0, 0, 0, 1],
            physicsClientId=self.client_id,
        )
        self._terrain_ids.append(int(plane_id))
        p.changeDynamics(plane_id, -1, lateralFriction=1.2, spinningFriction=0.03, rollingFriction=0.03, physicsClientId=self.client_id)
        p.changeVisualShape(plane_id, -1, rgbaColor=sand_color, textureUniqueId=-1, physicsClientId=self.client_id)

        # Added some random sand bumps
        for _ in range(18):
            x = rng.uniform(-4, 12)
            y = rng.uniform(-3, 3)
            r = rng.uniform(0.3, 0.7)
            h = rng.uniform(0.03, 0.10)
            sand_bump = p.createVisualShape(p.GEOM_CYLINDER, radius=r, length=h, rgbaColor=[0.93, 0.87, 0.68, 0.7], physicsClientId=self.client_id)
            bid = p.createMultiBody(baseMass=0, baseVisualShapeIndex=sand_bump, basePosition=[x, y, 0.5*h], physicsClientId=self.client_id)
            self._terrain_ids.append(int(bid))

        # I added construction set (cones, barriers, frames, caution tape)
        length = float(self.cfg.street_length)
        lane_w = float(self.cfg.lane_width)
        half_lane = 0.5 * lane_w
        sx, _ = self.cfg.start_xy
        gx, _ = self.cfg.goal_xy
        base_x = 0.5 * float(sx + gx)
        self._spawn_construction_set(rng=rng, base_x=base_x, length=length, half_lane=half_lane)

    def _make_asphalt_with_sidewalks(self, seed: Optional[int], add_construction: bool):
        assert self.client_id is not None

        rng_seed = int(self.cfg.construction_seed)
        if seed is not None:
            rng_seed = rng_seed ^ int(seed)
        rng = np.random.default_rng(rng_seed)

        # --- Ground plane 
        plane_shape = p.createCollisionShape(p.GEOM_PLANE, physicsClientId=self.client_id)
        plane_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=plane_shape,
            basePosition=[0, 0, 0],
            baseOrientation=[0, 0, 0, 1],
            physicsClientId=self.client_id,
        )
        self._terrain_ids.append(int(plane_id))
        p.changeDynamics(plane_id, -1, lateralFriction=1.1, spinningFriction=0.01, rollingFriction=0.01, physicsClientId=self.client_id)

        # Asphalt like texture from pybullet_data
        tex_id = -1
        for candidate in ["concrete.png", "stone.png", "floor.png", "checker_blue.png"]:
            cpath = os.path.join(pybullet_data.getDataPath(), candidate)
            if os.path.exists(cpath):
                try:
                    tex_id = p.loadTexture(cpath, physicsClientId=self.client_id)
                    break
                except Exception:
                    tex_id = -1
        if tex_id >= 0:
            p.changeVisualShape(plane_id, -1, textureUniqueId=tex_id, physicsClientId=self.client_id)

        # Curbs + sidewalks as long boxes 
        length = float(self.cfg.street_length)
        lane_w = float(self.cfg.lane_width)
        half_lane = 0.5 * lane_w
        curb_h = float(self.cfg.curb_height)
        curb_t = float(self.cfg.curb_thickness)
        sidewalk_w = float(self.cfg.sidewalk_width)

        sx, _ = self.cfg.start_xy
        gx, _ = self.cfg.goal_xy
        base_x = 0.5 * float(sx + gx)

        curb_half = [0.5 * length, 0.5 * curb_t, 0.5 * curb_h]
        curb_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=curb_half, physicsClientId=self.client_id)
        curb_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=curb_half, rgbaColor=[0.18, 0.18, 0.18, 1.0], physicsClientId=self.client_id)

        left_curb_y = half_lane + 0.5 * curb_t
        right_curb_y = -half_lane - 0.5 * curb_t

        for y in [left_curb_y, right_curb_y]:
            cid = p.createMultiBody(
                baseMass=0,
                baseCollisionShapeIndex=curb_col,
                baseVisualShapeIndex=curb_vis,
                basePosition=[base_x, y, curb_h * 0.5],
                baseOrientation=[0, 0, 0, 1],
                physicsClientId=self.client_id,
            )
            self._terrain_ids.append(int(cid))
            p.changeDynamics(cid, -1, lateralFriction=1.0, physicsClientId=self.client_id)

        slab_h = max(0.01, 0.5 * curb_h)
        slab_half = [0.5 * length, 0.5 * sidewalk_w, slab_h]
        slab_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=slab_half, physicsClientId=self.client_id)
        slab_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=slab_half, rgbaColor=[0.28, 0.28, 0.28, 1.0], physicsClientId=self.client_id)

        left_slab_y = half_lane + curb_t + 0.5 * sidewalk_w
        right_slab_y = -half_lane - curb_t - 0.5 * sidewalk_w

        for y in [left_slab_y, right_slab_y]:
            sid = p.createMultiBody(
                baseMass=0,
                baseCollisionShapeIndex=slab_col,
                baseVisualShapeIndex=slab_vis,
                basePosition=[base_x, y, slab_h],
                baseOrientation=[0, 0, 0, 1],
                physicsClientId=self.client_id,
            )
            self._terrain_ids.append(int(sid))
            p.changeDynamics(sid, -1, lateralFriction=1.0, physicsClientId=self.client_id)

        #  Visual decals: hazard stripes + crosswalk (visual-only thin boxes) ---
        self._spawn_visual_decals(rng=rng, base_x=base_x)

        if add_construction:
            self._spawn_construction_set(rng=rng, base_x=base_x, length=length, half_lane=half_lane)

        # --- Background buildings (for pedestrian landscape only) ---
        if not add_construction:
            # I placed a few simple box buildings far from the street
            building_colors = [
                [0.7, 0.7, 0.75, 1.0],
                [0.6, 0.65, 0.7, 1.0],
                [0.8, 0.8, 0.85, 1.0],
                [0.5, 0.55, 0.6, 1.0],
            ]
            for i in range(6):
                bx = rng.uniform(sx-8, gx+12)
                by = rng.choice([-8.0, 8.0]) + rng.uniform(-1.5, 1.5)
                bw = rng.uniform(1.8, 3.5)
                bd = rng.uniform(2.5, 5.0)
                bh = rng.uniform(4.0, 8.0)
                color = building_colors[i % len(building_colors)]
                vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.5*bw, 0.5*bd, 0.5*bh], rgbaColor=color, physicsClientId=self.client_id)
                bid = p.createMultiBody(baseMass=0, baseVisualShapeIndex=vis, basePosition=[bx, by, 0.5*bh], physicsClientId=self.client_id)
                self._terrain_ids.append(int(bid))

    def _spawn_visual_decals(self, rng: np.random.Generator, base_x: float):
        assert self.client_id is not None
        def plate(x, y, lx, ly, rgba):
            h = 0.002
            half = [0.5 * lx, 0.5 * ly, h]
            vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=rgba, physicsClientId=self.client_id)
            bid = p.createMultiBody(baseMass=0, baseVisualShapeIndex=vis, basePosition=[x, y, h], physicsClientId=self.client_id)
            self._terrain_ids.append(int(bid))

        # Crosswalk stripes near the middle
        sx, _ = self.cfg.start_xy
        gx, _ = self.cfg.goal_xy
        mid = 0.5 * (sx + gx)
        for i in range(7):
            plate(mid + 0.15 * i, 0.0, 0.10, 1.6, [0.92, 0.92, 0.92, 1.0])

        # Hazard stripe patch off to the side
        hx = mid + 1.6
        for i in range(10):
            col = [0.95, 0.85, 0.05, 1.0] if (i % 2 == 0) else [0.1, 0.1, 0.1, 1.0]
            plate(hx + 0.10 * i, 1.7, 0.08, 0.35, col)

    def _spawn_construction_set(self, rng: np.random.Generator, base_x: float, length: float, half_lane: float):
        """
        Dense construction zone:
          - many cones along lane edges and in chicanes (but NOT inside clear corridor)
          - jersey barriers outside corridor
          - metal frames (scaffolding feel)
          - caution tape lines (yellow segments between posts)
        """
        assert self.client_id is not None

        clear = half_lane + float(self.cfg.lane_clear_margin)

        # Placement range in x (cover start->goal and a bit beyond)
        sx, _ = self.cfg.start_xy
        gx, _ = self.cfg.goal_xy
        x_min = min(sx, gx) - 1.0
        x_max = max(sx, gx) + 8.0

        visual_only = bool(self.cfg.construction_visual_only)

        # ---------------- Cones ----------------
        # Cone = cylinder + small top. Use collision unless visual_only True.
        cone_h = 0.28
        cone_r = 0.09

        cone_vis = p.createVisualShape(
            p.GEOM_CYLINDER,
            radius=cone_r,
            length=cone_h,
            rgbaColor=[0.95, 0.35, 0.05, 1.0],
            physicsClientId=self.client_id,
        )
        cone_col = None
        if not visual_only:
            cone_col = p.createCollisionShape(p.GEOM_CYLINDER, radius=cone_r, height=cone_h, physicsClientId=self.client_id)

        # Two strong edge rows + randomized extras outside corridor
        n = int(self.cfg.construction_cones)
        for i in range(n):
            # bias cones near lane edges
            edge_side = 1.0 if (i % 2 == 0) else -1.0
            y_edge = edge_side * (clear + rng.uniform(0.05, 0.45))
            x = float(rng.uniform(x_min, x_max))

            # occasional “chicane” lumps but still outside clear
            if rng.random() < 0.18:
                y_edge = edge_side * (clear + rng.uniform(0.45, 0.95))

            if abs(y_edge) < clear:
                y_edge = math.copysign(clear + 0.2, y_edge)

            cid = p.createMultiBody(
                baseMass=0 if visual_only else 0.5,
                baseCollisionShapeIndex=-1 if visual_only else cone_col,
                baseVisualShapeIndex=cone_vis,
                basePosition=[x, float(y_edge), cone_h * 0.5],
                baseOrientation=[0, 0, 0, 1],
                physicsClientId=self.client_id,
            )
            self._terrain_ids.append(int(cid))
            if not visual_only:
                p.changeDynamics(cid, -1, lateralFriction=0.8, rollingFriction=0.02, spinningFriction=0.02, physicsClientId=self.client_id)

        # ---------------- Jersey barriers ----------------
        # Long rectangles placed along sidewalks / outside corridor
        b_len = 1.4
        b_w = 0.28
        b_h = 0.45
        b_half = [0.5 * b_len, 0.5 * b_w, 0.5 * b_h]
        bar_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=b_half, rgbaColor=[0.88, 0.88, 0.88, 1.0], physicsClientId=self.client_id)
        bar_col = None if visual_only else p.createCollisionShape(p.GEOM_BOX, halfExtents=b_half, physicsClientId=self.client_id)

        for _ in range(int(self.cfg.construction_barriers)):
            x = float(rng.uniform(x_min, x_max))
            side = 1.0 if rng.random() < 0.5 else -1.0
            y = float(side * (clear + 1.05 + rng.uniform(0.0, 0.8)))
            yaw = float(rng.uniform(-0.35, 0.35))
            q = p.getQuaternionFromEuler([0, 0, yaw])

            bid = p.createMultiBody(
                baseMass=0 if visual_only else 15.0,
                baseCollisionShapeIndex=-1 if visual_only else bar_col,
                baseVisualShapeIndex=bar_vis,
                basePosition=[x, y, b_h * 0.5],
                baseOrientation=q,
                physicsClientId=self.client_id,
            )
            self._terrain_ids.append(int(bid))
            if not visual_only:
                p.changeDynamics(bid, -1, lateralFriction=1.0, physicsClientId=self.client_id)

        # ---------------- Scaffolding-like frames ----------------
        # Simple thin boxes forming “portal frames” on sidewalks
        post_r = 0.04
        post_h = 1.7
        beam_h = 0.05
        beam_w = 0.08
        span = 1.2

        # Use boxes for speed
        post_half = [post_r, post_r, 0.5 * post_h]
        beam_half = [0.5 * span, 0.5 * beam_w, 0.5 * beam_h]
        frame_color = [0.55, 0.55, 0.60, 1.0]

        post_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=post_half, rgbaColor=frame_color, physicsClientId=self.client_id)
        beam_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=beam_half, rgbaColor=frame_color, physicsClientId=self.client_id)
        post_col = None if visual_only else p.createCollisionShape(p.GEOM_BOX, halfExtents=post_half, physicsClientId=self.client_id)
        beam_col = None if visual_only else p.createCollisionShape(p.GEOM_BOX, halfExtents=beam_half, physicsClientId=self.client_id)

        for _ in range(int(self.cfg.construction_frames)):
            x = float(rng.uniform(x_min, x_max))
            side = 1.0 if rng.random() < 0.5 else -1.0
            y_center = float(side * (clear + 1.4 + rng.uniform(0.0, 0.8)))
            yaw = float(rng.uniform(-0.4, 0.4))
            q = p.getQuaternionFromEuler([0, 0, yaw])

            # two posts
            for dy in [-0.35, 0.35]:
                pid = p.createMultiBody(
                    baseMass=0 if visual_only else 5.0,
                    baseCollisionShapeIndex=-1 if visual_only else post_col,
                    baseVisualShapeIndex=post_vis,
                    basePosition=[x, y_center + dy, post_h * 0.5],
                    baseOrientation=q,
                    physicsClientId=self.client_id,
                )
                self._terrain_ids.append(int(pid))
                if not visual_only:
                    p.changeDynamics(pid, -1, lateralFriction=0.9, physicsClientId=self.client_id)

            # top beam
            bid = p.createMultiBody(
                baseMass=0 if visual_only else 6.0,
                baseCollisionShapeIndex=-1 if visual_only else beam_col,
                baseVisualShapeIndex=beam_vis,
                basePosition=[x, y_center, post_h - 0.1],
                baseOrientation=q,
                physicsClientId=self.client_id,
            )
            self._terrain_ids.append(int(bid))
            if not visual_only:
                p.changeDynamics(bid, -1, lateralFriction=0.9, physicsClientId=self.client_id)

        # ---------------- Caution tape ----------------
        # Represent tape as a chain of short yellow segments between anchor posts.
        tape_seg_len = 0.18
        tape_half = [0.5 * tape_seg_len, 0.02, 0.01]
        tape_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=tape_half, rgbaColor=[0.95, 0.85, 0.05, 1.0], physicsClientId=self.client_id)
        tape_col = None if visual_only else p.createCollisionShape(p.GEOM_BOX, halfExtents=tape_half, physicsClientId=self.client_id)

        # anchor posts
        a_half = [0.03, 0.03, 0.55]
        a_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=a_half, rgbaColor=[0.15, 0.15, 0.15, 1.0], physicsClientId=self.client_id)
        a_col = None if visual_only else p.createCollisionShape(p.GEOM_BOX, halfExtents=a_half, physicsClientId=self.client_id)

        lines = int(self.cfg.construction_tape_lines)
        for _ in range(lines):
            side = 1.0 if rng.random() < 0.5 else -1.0
            y = float(side * (clear + 0.75 + rng.uniform(0.0, 0.8)))
            x0 = float(rng.uniform(x_min, x_max - 1.2))
            x1 = x0 + float(rng.uniform(0.8, 2.0))
            z = float(rng.uniform(0.6, 0.95))

            # anchors
            for xx in [x0, x1]:
                aid = p.createMultiBody(
                    baseMass=0 if visual_only else 2.0,
                    baseCollisionShapeIndex=-1 if visual_only else a_col,
                    baseVisualShapeIndex=a_vis,
                    basePosition=[xx, y, a_half[2]],
                    baseOrientation=[0, 0, 0, 1],
                    physicsClientId=self.client_id,
                )
                self._terrain_ids.append(int(aid))
                if not visual_only:
                    p.changeDynamics(aid, -1, lateralFriction=0.8, physicsClientId=self.client_id)

            # segments
            span = x1 - x0
            k = max(3, int(span / tape_seg_len))
            for i in range(k):
                t = (i + 0.5) / k
                xx = x0 + t * span
                # slight sag & flutter
                zz = z - 0.05 * math.sin(math.pi * t) + float(rng.uniform(-0.01, 0.01))
                tid = p.createMultiBody(
                    baseMass=0 if visual_only else 0.2,
                    baseCollisionShapeIndex=-1 if visual_only else tape_col,
                    baseVisualShapeIndex=tape_vis,
                    basePosition=[xx, y, zz],
                    baseOrientation=[0, 0, 0, 1],
                    physicsClientId=self.client_id,
                )
                self._terrain_ids.append(int(tid))
                if not visual_only:
                    p.changeDynamics(tid, -1, lateralFriction=0.3, physicsClientId=self.client_id)

    # ----------------------------
    # markers / joints / arms / info / render (UNCHANGED from your version)
    # ----------------------------
    def _spawn_markers(self):
        sx, sy = self.cfg.start_xy
        svis = p.createVisualShape(
            p.GEOM_CYLINDER, radius=0.25, length=0.01, rgbaColor=[0.15, 0.35, 0.95, 1.0], physicsClientId=self.client_id
        )
        self.start_id = p.createMultiBody(
            baseMass=0,
            baseVisualShapeIndex=svis,
            basePosition=[sx, sy, 0.005],
            baseOrientation=p.getQuaternionFromEuler([0, 0, 0]),
            physicsClientId=self.client_id,
        )

        gx, gy = self.cfg.goal_xy
        gvis = p.createVisualShape(
            p.GEOM_CYLINDER,
            radius=float(self.cfg.goal_radius),
            length=0.01,
            rgbaColor=[0.10, 0.85, 0.20, 1.0],
            physicsClientId=self.client_id,
        )
        self.goal_id = p.createMultiBody(
            baseMass=0,
            baseVisualShapeIndex=gvis,
            basePosition=[gx, gy, 0.005],
            baseOrientation=p.getQuaternionFromEuler([0, 0, 0]),
            physicsClientId=self.client_id,
        )

    def _build_joint_name_map(self) -> Dict[str, int]:
        assert self.robot_id is not None
        n = p.getNumJoints(self.robot_id, physicsClientId=self.client_id)
        m: Dict[str, int] = {}
        for i in range(n):
            jinfo = p.getJointInfo(self.robot_id, i, physicsClientId=self.client_id)
            jname = jinfo[1].decode("utf-8", errors="ignore")
            m[jname] = i
        return m

    def _find_first(self, name_to_idx: Dict[str, int], candidates: List[str]) -> Optional[int]:
        for c in candidates:
            if c in name_to_idx:
                return name_to_idx[c]
        return None

    def _setup_arm_joint_map(self, name_to_idx: Dict[str, int]) -> Dict[str, Optional[int]]:
        left = {
            "shx": ["l_arm_shx", "left_arm_shx", "l_shx", "l_shoulder_x", "l_shoulder_roll", "l_shoulder_abd"],
            "shy": ["l_arm_shy", "left_arm_shy", "l_shy", "l_shoulder_y", "l_shoulder_pitch"],
            "ely": ["l_arm_ely", "left_arm_ely", "l_ely", "l_elbow_y", "l_elbow_pitch"],
            "elx": ["l_arm_elx", "left_arm_elx", "l_elx", "l_elbow_x", "l_elbow_roll"],
        }
        right = {
            "shx": ["r_arm_shx", "right_arm_shx", "r_shx", "r_shoulder_x", "r_shoulder_roll", "r_shoulder_abd"],
            "shy": ["r_arm_shy", "right_arm_shy", "r_shy", "r_shoulder_y", "r_shoulder_pitch"],
            "ely": ["r_arm_ely", "right_arm_ely", "r_ely", "r_elbow_y", "r_elbow_pitch"],
            "elx": ["r_arm_elx", "right_arm_elx", "r_elx", "r_elbow_x", "r_elbow_roll"],
        }

        arm_map = {
            "l_shx": self._find_first(name_to_idx, left["shx"]),
            "l_shy": self._find_first(name_to_idx, left["shy"]),
            "l_ely": self._find_first(name_to_idx, left["ely"]),
            "l_elx": self._find_first(name_to_idx, left["elx"]),
            "r_shx": self._find_first(name_to_idx, right["shx"]),
            "r_shy": self._find_first(name_to_idx, right["shy"]),
            "r_ely": self._find_first(name_to_idx, right["ely"]),
            "r_elx": self._find_first(name_to_idx, right["elx"]),
        }
        return arm_map

    def _apply_arm_pose(self, speed_scale: float, extra_targets: Optional[Dict[str, float]] = None):
        if self._joint_name_to_idx is None or not self._arm_map:
            return
        if self.robot_id is None:
            return

        s = float(np.clip(abs(speed_scale) * float(self.cfg.arm_swing_speed_gain), 0.0, 1.0))
        phi = 2.0 * math.pi * float(self._gait_phase + self.cfg.arm_swing_phase_lead)

        left_shy = float(self.cfg.arm_base_shy + s * self.cfg.arm_swing_shy_amp * math.sin(phi))
        right_shy = float(self.cfg.arm_base_shy + s * self.cfg.arm_swing_shy_amp * math.sin(phi + math.pi))

        left_ely = float(self.cfg.arm_base_ely + s * self.cfg.arm_swing_ely_amp * (0.5 + 0.5 * math.sin(phi + math.pi / 2)))
        right_ely = float(self.cfg.arm_base_ely + s * self.cfg.arm_swing_ely_amp * (0.5 + 0.5 * math.sin(phi + math.pi + math.pi / 2)))

        left_shx = float(self.cfg.arm_tuck_shx)
        right_shx = float(-self.cfg.arm_tuck_shx)

        left_shx = float(np.clip(left_shx, *self.cfg.arm_shx_clip))
        right_shx = float(np.clip(right_shx, *self.cfg.arm_shx_clip))
        left_shy = float(np.clip(left_shy, *self.cfg.arm_shy_clip))
        right_shy = float(np.clip(right_shy, *self.cfg.arm_shy_clip))
        left_ely = float(np.clip(left_ely, *self.cfg.arm_ely_clip))
        right_ely = float(np.clip(right_ely, *self.cfg.arm_ely_clip))

        arm_targets: List[Tuple[Optional[int], float]] = [
            (self._arm_map.get("l_shx"), left_shx),
            (self._arm_map.get("r_shx"), right_shx),
            (self._arm_map.get("l_shy"), left_shy),
            (self._arm_map.get("r_shy"), right_shy),
            (self._arm_map.get("l_ely"), left_ely),
            (self._arm_map.get("r_ely"), right_ely),
        ]

        if self._arm_map.get("l_elx") is not None:
            arm_targets.append((self._arm_map.get("l_elx"), float(self.cfg.arm_base_elx)))
        if self._arm_map.get("r_elx") is not None:
            arm_targets.append((self._arm_map.get("r_elx"), float(self.cfg.arm_base_elx)))

        for idx, tgt in arm_targets:
            if idx is None:
                continue
            p.setJointMotorControl2(
                bodyUniqueId=self.robot_id,
                jointIndex=int(idx),
                controlMode=p.POSITION_CONTROL,
                targetPosition=float(tgt),
                force=float(self.cfg.arm_force),
                positionGain=float(self.cfg.arm_pos_gain),
                velocityGain=float(self.cfg.arm_vel_gain),
                physicsClientId=self.client_id,
            )

        if extra_targets is not None:
            pass

    def _base_pos_orn(self):
        assert self.robot_id is not None
        pos, orn = p.getBasePositionAndOrientation(self.robot_id, physicsClientId=self.client_id)
        return np.array(pos, dtype=np.float32), np.array(orn, dtype=np.float32)

    def _dist_to_goal(self) -> float:
        pos, _ = self._base_pos_orn()
        gx, gy = self.cfg.goal_xy
        return float(np.linalg.norm(pos[:2] - np.array([gx, gy], dtype=np.float32)))

    def _is_fallen(self) -> bool:
        pos, orn = self._base_pos_orn()
        if float(pos[2]) < float(self.cfg.fall_z):
            return True
        roll, pitch, _yaw = p.getEulerFromQuaternion(orn.tolist())
        if abs(float(roll)) > float(self.cfg.max_tilt_rad) or abs(float(pitch)) > float(self.cfg.max_tilt_rad):
            return True
        return False

    def _facing_goal_bonus(self) -> float:
        pos, orn = self._base_pos_orn()
        _roll, _pitch, yaw = p.getEulerFromQuaternion(orn.tolist())
        forward = np.array([math.cos(float(yaw)), math.sin(float(yaw))], dtype=np.float32)
        gx, gy = self.cfg.goal_xy
        to_goal = np.array([gx, gy], dtype=np.float32) - pos[:2]
        n = float(np.linalg.norm(to_goal) + 1e-9)
        to_goal = to_goal / n
        c = float(np.clip(np.dot(forward, to_goal), -1.0, 1.0))
        return max(0.0, c)

    def _render_rgb(self) -> np.ndarray:
        assert self.robot_id is not None
        cam = self.cfg.camera

        pos, orn = self._base_pos_orn()
        _r, _p, yaw = p.getEulerFromQuaternion(orn.tolist())
        yaw = float(yaw)

        back = np.array([-math.cos(yaw), -math.sin(yaw)], dtype=np.float32)
        eye = pos[:3] + np.array([back[0] * cam.chase_back, back[1] * cam.chase_back, cam.chase_up], dtype=np.float32)
        target = pos[:3] + np.array([math.cos(yaw) * cam.look_ahead, math.sin(yaw) * cam.look_ahead, 0.6], dtype=np.float32)

        view = p.computeViewMatrix(eye.tolist(), target.tolist(), [0, 0, 1])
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
        return rgba[..., :3]

    def _get_obs(self) -> Dict[str, np.ndarray]:
        rgb = self._render_rgb()
        self._last_rgb = rgb
        return {"rgb": rgb}

    def _get_info(self, progress: float, fallen: int, is_success: int) -> Dict[str, np.ndarray]:
        assert self.robot_id is not None
        pos, orn = self._base_pos_orn()
        v_lin, v_ang = p.getBaseVelocity(self.robot_id, physicsClientId=self.client_id)

        gx, gy = self.cfg.goal_xy
        dist = float(np.linalg.norm(pos[:2] - np.array([gx, gy], dtype=np.float32)))

        return {
            "base_pos": pos.astype(np.float32),
            "base_orn": orn.astype(np.float32),
            "base_lin_vel": np.array(v_lin, dtype=np.float32),
            "base_ang_vel": np.array(v_ang, dtype=np.float32),
            "goal_pos": np.array([gx, gy], dtype=np.float32),
            "dist_to_goal": np.array([dist], dtype=np.float32),
            "progress": np.array([progress], dtype=np.float32),
            "fallen": np.array([fallen], dtype=np.int32),
            "is_success": np.array([is_success], dtype=np.int32),
            "step": np.array([self._step], dtype=np.int32),
        }

    def _find_atlas_urdf(self) -> str:
        repo_root = Path(__file__).resolve().parents[3]
        local_urdf = repo_root / "assets/robots/atlas/atlas_description/atlas_v4_with_multisense.urdf"
        if local_urdf.exists():
            return str(local_urdf)
        raise FileNotFoundError(f"Atlas URDF not found at {local_urdf}")

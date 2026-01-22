Robot Imitation Learning (robo_il)

Overview
Robot Imitation Learning is a modular research codebase for collecting demonstrations and training imitation learning policies (Behavioral Cloning + Diffusion) in simulated , real life inspired environments using PyBullet and Gymnasium. It supports locomotion (Atlas sprinting over multiple terrains) and manipulation (Atlas + Kuka robotic arm pick-and-place), with an end-to-end workflow: demo collection -> dataset -> training -> evaluation -> visualization.

Why this repo
Many imitation learning repos are either monolithic and hard to extend, or too minimal/toy-like to support real robotics workflows. robo_il is designed for rapid iteration on environments, datasets, and policy architectures while keeping a consistent pipeline across tasks.

Supported tasks

Locomotion
- Atlas Sprinting
  - Multiple terrain types (stadium / pedestrian / construction-sand variants)
  - Configurable terrain generation + obstacles
  - Camera + proprioception observations
  - Reward shaping hooks (speed, stability, heading, fall detection)

Manipulation
- Atlas Pick-and-Place
- Kuka Pick-and-Place
  - Vision + proprioception input
  - Scripted expert for demo generation
  - Task randomization hooks (object positions, targets, camera pose)

Core features
- Flexible environments
  - Modular PyBullet environments for Atlas and Kuka
  - Dataclass-based configuration (camera, physics, reward, terrain)
  - CLI overrides for quick experimentation

- Demo collection
  - Scripted “expert” policies to generate demonstrations
  - Batch demo generation CLI with seeding and output management
  - Episode-level .npz outputs for easy inspection

- Policy training
  - Behavioral Cloning (BC) for mapping observation -> action
  - Diffusion Policy for sequence modeling / planning over action chunks
  - Utilities for dataset management, normalization, and train/val splits

- Evaluation and visualization
  - Scripts for evaluating trained policies and optionally saving videos
  - Tools for visualizing and inspecting demos frame-by-frame
  - Terrain/layout rendering utilities

- Extensible and research-friendly
  - Modular separation of envs, data, models, and utils
  - Easy to add new tasks, robots, sensors, or policy architectures

Repository layout
robot-imitation-learning/
├── src/robo_il/
│   ├── data/                Demo collection and dataset utilities
│   ├── envs/                PyBullet environments (Atlas, Kuka, etc.)
│   ├── models/              Policy models (BC, diffusion)
│   ├── utils/               Replay buffers, sequence datasets, diffusion helpers, misc utils
│   ├── train_bc.py          Train behavioral cloning policy
│   ├── train_diffusion.py   Train diffusion policy
│   ├── eval_bc.py           Evaluate BC policy
│   ├── eval_diffusion.py    Evaluate diffusion policy
│   └── ...
├── scripts/                 Visualization and rendering scripts
├── data/                    Collected demos, checkpoints, videos (outputs)
├── requirements.txt         Python dependencies
├── pyproject.toml           Optional packaging/tooling
└── README.md                Project documentation

Installation

Option A: conda (recommended)
1) Create and activate an environment
conda create -n roboil python=3.11 -y
conda activate roboil

2) Install core dependencies
pip install pybullet gymnasium numpy torch tqdm imageio matplotlib

3) Optional but recommended extras (logging/video/CLI UX)
pip install opencv-python tensorboard rich tyro

4) Install the project in editable mode (from repo root)
pip install -e .

Assets note (URDF/SDF)
Some environments require robot assets (e.g., Atlas URDF trees) outside of pybullet_data. Common locations:
- assets/robots/atlas/...
- assets/robots/atlas/pybullet-gym/...
If the Atlas model fails to load or spawns incorrectly, verify the URDF path exists and that PyBullet can load it.

Quickstart

1) Collect demos (Atlas sprint)
python -m robo_il.data.collector \
  --env atlas_sprint \
  --episodes 40 \
  --out_dir data/demos_atlas_sprint \
  --max_steps 600 \
  --seed 0

2) Train a BC policy
python -m robo_il.train_bc \
  --demos_dir data/demos_atlas_sprint \
  --run_name bc_atlas_sprint

3) Evaluate BC and save videos
python -m robo_il.eval_bc \
  --checkpoint checkpoints/bc_atlas_sprint/latest.pt \
  --episodes 10 \
  --save_videos \
  --video_dir videos/bc_atlas_sprint

Demo collection

Collector entrypoint
- src/robo_il/data/collector.py

Example: collect 100 episodes on construction terrain
python -m robo_il.data.collector \
  --env atlas_sprint \
  --episodes 100 \
  --out_dir data/demos_atlas_sprint \
  --terrain_type construction \
  --max_steps 600 \
  --seed 0

Typical collector options (may vary by repo implementation)
- --env atlas_sprint | atlas_pick_place | kuka_pick_place | ...
- --episodes number of episodes
- --out_dir output directory
- --max_steps per-episode horizon
- --seed determinism/reproducibility
- --terrain_type stadium | pedestrian | construction | ...

Reproducibility tip
For consistent demos across machines, control:
- --seed
- physics timestep and sim substeps
- any domain randomization toggles (if enabled)

Dataset format

Demos are stored episode-by-episode as .npz files:
data/demos_atlas_sprint/ep_00000.npz
data/demos_atlas_sprint/ep_00001.npz
...

A typical episode contains arrays like:
- images or obs_rgb for camera frames (if enabled)
- proprio for joint/base state (if enabled)
- actions for actuator commands
- rewards, dones, infos (optional, depending on collector)

Inspect an episode file quickly
python - <<'PY'
import numpy as np, sys, glob, os
path = sorted(glob.glob("data/demos_atlas_sprint/ep_*.npz"))[0]
d = np.load(path, allow_pickle=True)
print("Episode:", path)
print("Keys:", list(d.keys()))
for k in d.keys():
    v = d[k]
    try:
        print(k, "shape:", v.shape, "dtype:", v.dtype)
    except Exception:
        print(k, "type:", type(v))
PY

Training

Behavioral Cloning (BC)
- Trainer: src/robo_il/train_bc.py
- Model:   src/robo_il/models/bc_cnn.py (commonly a vision encoder + proprio encoder -> MLP head)

Example training command (adjust flags to match your scripts)
python -m robo_il.train_bc \
  --demos_dir data/demos_atlas_sprint \
  --batch_size 64 \
  --lr 3e-4 \
  --num_epochs 50 \
  --val_split 0.1 \
  --run_name bc_atlas_sprint

Diffusion Policy
- Trainer: src/robo_il/train_diffusion.py
- Model:   src/robo_il/models/diffusion_policy.py

Example training command (adjust flags to match your scripts)
python -m robo_il.train_diffusion \
  --demos_dir data/demos_atlas_sprint \
  --horizon 16 \
  --action_chunk 8 \
  --num_epochs 200 \
  --run_name diff_atlas_sprint

Evaluation

BC evaluation
python -m robo_il.eval_bc \
  --checkpoint checkpoints/bc_atlas_sprint/latest.pt \
  --episodes 20 \
  --seed 0 \
  --save_videos \
  --video_dir videos/bc_atlas_sprint

Diffusion evaluation
python -m robo_il.eval_diffusion \
  --checkpoint checkpoints/diff_atlas_sprint/latest.pt \
  --episodes 20 \
  --seed 0 \
  --save_videos \
  --video_dir videos/diff_atlas_sprint

Recommended metrics to log
- success rate (manipulation)
- distance to goal / time-to-goal (manipulation)
- average forward speed and stability (locomotion)
- fall count and time-to-fall (locomotion)
- episode return (if reward is meaningful)

Visualization

Render construction layouts / terrains
python scripts/render_construction_layouts.py --out_dir videos --steps 2000

Inspect demos frame-by-frame (repo-specific viewer)
python data/demos_atlas_sprint/view_selected_npz.py

Optional: convert frames in an episode to a video (works if your .npz stores RGB frames)
python - <<'PY'
import numpy as np, imageio.v2 as imageio, glob, os
paths = sorted(glob.glob("data/demos_atlas_sprint/ep_*.npz"))
if not paths:
    raise SystemExit("No episodes found in data/demos_atlas_sprint/")
p = paths[0]
d = np.load(p, allow_pickle=True)
key = None
for cand in ["images", "obs_rgb", "rgb", "frames"]:
    if cand in d.files:
        key = cand
        break
if key is None:
    raise SystemExit(f"No RGB frames found in {p}. Keys are: {d.files}")
frames = d[key]
os.makedirs("videos", exist_ok=True)
out = "videos/episode_preview.mp4"
imageio.mimwrite(out, frames, fps=20)
print("Wrote", out)
PY

Configuration

Most envs and trainers use dataclasses like CameraConfig and EnvConfig.
Common customizations:
- Camera resolution: edit CameraConfig in the env file (e.g., src/robo_il/envs/atlas_sprint.py)
- Physics: timestep, substeps, joint gains
- Terrain: terrain_type and randomization parameters
- Reward shaping: speed/stability/heading terms and fall detection thresholds

Best practice
Log the resolved configuration for every run (seed, env config, model config, git commit hash if possible).

Troubleshooting

Symptom: robot is crawling / stuck on the floor
Common causes:
- Spawn too low (base z-height incorrect) leading to immediate ground contact
- Fall detection triggers instantly due to a bad threshold or bug
- Control mode mismatch (sending position targets while joints are in torque mode, or gains are wrong)
- Wrong joint index mapping (actions applied to unintended joints)
- URDF inertial/scaling issues (masses/inertias unrealistic)

Debug checklist:
1) Confirm base pose after reset is reasonable (Atlas often needs base z > ~1.0m depending on model).
2) Print base position and contacts at step 0.
3) Verify actuator joint list and ensure action dimension matches the actuators exactly.
4) Temporarily disable fall termination to see whether the robot can stabilize.
5) Run with GUI enabled and visually confirm the robot loads correctly and is not intersecting the ground.

Quick GUI sanity check (if your env supports gui flag)
python -m robo_il.data.collector \
  --env atlas_sprint \
  --episodes 1 \
  --out_dir /tmp/roboil_sanity \
  --max_steps 300 \
  --seed 0 \
  --gui 1

URDF warnings: "no axis element for Joint"
Often harmless, but if motion is wrong, inspect joint axis/limits and confirm joint types match your controller assumptions.

PyBullet crashes / heap corruption (macOS can be finicky)
- Try a clean env and reinstall pybullet
- Avoid mixing conda/pip wheels inconsistently
- Reduce video rendering frequency and memory usage
- Consider pinning versions in requirements.txt once stable

Development

Adding a new environment
1) Create src/robo_il/envs/my_env.py
2) Register it in your env registry (if present)
3) Implement reset, step, render, and define observation/action specs clearly
4) Add a scripted policy for demos (recommended)
5) Add a dataset adapter if the observation layout differs

Suggested sanity test for every env
- reset -> step with zero action -> confirm stable
- step with scripted action -> confirm motion is plausible
- verify observation keys/shapes and action dimension match

License
MIT Licenese

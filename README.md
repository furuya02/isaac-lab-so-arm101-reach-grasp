# isaac-lab-so-arm101-reach-grasp

A modification of the SO-ARM101 Reach task that makes the gripper **fingertip (TCP = `gripper_frame_link`) reach the target point in a graspable orientation**, trained with PPO (Isaac Lab + rsl_rl).

This repository publishes **only the two modified files** against the base repository [MuammerBay/isaac_so_arm101](https://github.com/MuammerBay/isaac_so_arm101). The original Reach task is left untouched; a grasp-oriented config class is added instead.

- Environment: Isaac Lab 2.3.0 + Isaac Sim 5.1.0 / PPO (rsl_rl) / Python 3.11 + NVIDIA GPU (CUDA 12.8)
- Added tasks:
  - Train: `Isaac-SO-ARM101-Reach-Grasp-v0`
  - Play: `Isaac-SO-ARM101-Reach-Grasp-Play-v0`

> Article (Japanese): link to be added after publication.

## 1 Included files

```
isaac-lab-so-arm101-reach-grasp/
├── src/isaac_so_arm101/tasks/reach/
│   ├── joint_pos_env_cfg.py   # adds SoArm101ReachGraspEnvCfg / _PLAY + position_success_bonus
│   ├── __init__.py            # registers the two Grasp tasks
│   └── reach_env_cfg.py       # changes only the recording camera (viewer.eye / lookat)
├── scripts/
│   ├── train_grasp.sh         # PPO training
│   └── play_grasp.sh          # playback / recording
├── LICENSE                    # BSD-3-Clause (from the base repository)
└── README.md / README.ja.md
```

`joint_pos_env_cfg.py` / `__init__.py` are **additions only**; no existing lines of the original Reach task were changed (to revert, use the original task `Isaac-SO-ARM101-Reach-v0` or remove the `[GRASP追加]` blocks). `reach_env_cfg.py` only changes the **recording camera (viewer) position** and has no effect on physics, training, or rewards (it switches the view from rear-overhead to a front angle).

## 2 Setup

### (1) Clone the base repository and install dependencies

```bash
mkdir -p ~/work && cd ~/work
git clone https://github.com/MuammerBay/isaac_so_arm101.git
cd isaac_so_arm101

# Workaround for the flatdict build (provide setuptools<81)
cat >> pyproject.toml <<'EOF'

[tool.uv.extra-build-dependencies]
flatdict = ["setuptools<81"]
EOF

uv sync   # installs Isaac Lab 2.3.0 + Isaac Sim 5.1.0 + torch into .venv
```

### (2) Apply the changes from this repository

Copy the files under `src/` over the same paths in the base repository. `reach_env_cfg.py` is only needed if you want the front-angle recording camera (not required for training).

```bash
git clone https://github.com/furuya02/isaac-lab-so-arm101-reach-grasp.git ~/work/reach-grasp
cp ~/work/reach-grasp/src/isaac_so_arm101/tasks/reach/joint_pos_env_cfg.py \
   ~/work/isaac_so_arm101/src/isaac_so_arm101/tasks/reach/joint_pos_env_cfg.py
cp ~/work/reach-grasp/src/isaac_so_arm101/tasks/reach/__init__.py \
   ~/work/isaac_so_arm101/src/isaac_so_arm101/tasks/reach/__init__.py
# Only if you want the front-angle recording camera (optional)
cp ~/work/reach-grasp/src/isaac_so_arm101/tasks/reach/reach_env_cfg.py \
   ~/work/isaac_so_arm101/src/isaac_so_arm101/tasks/reach/reach_env_cfg.py
```

### (3) Verify task registration

```bash
cd ~/work/isaac_so_arm101
uv run list_envs 2>&1 | grep -i grasp
# OK if Isaac-SO-ARM101-Reach-Grasp-v0 / -Grasp-Play-v0 appear
```

## 3 Run

### (1) Training

```bash
cp ~/work/reach-grasp/scripts/*.sh ~/work/isaac_so_arm101/scripts/  # optional
bash scripts/train_grasp.sh
# = uv run train --task Isaac-SO-ARM101-Reach-Grasp-v0 --headless --num_envs 64 --max_iterations 1000
```

If `mean_reward` keeps rising, training is going well. Checkpoints are saved to `logs/rsl_rl/reach/<timestamp>/model_*.pt`.

### (2) Playback / recording

```bash
bash scripts/play_grasp.sh logs/rsl_rl/reach/<timestamp>/model_999.pt
```

Recording requires the trio `--headless` + `--video` + `--enable_cameras`. Videos are written to `logs/rsl_rl/reach/<timestamp>/videos/play/`.

> A GPU instance (e.g. AWS EC2 g5) keeps billing while running. Stop it once training/playback is done.

## 4 What was changed

| Change | Description |
|---|---|
| (A) Reference body | Reward/command basis from `gripper_link` (root) to `gripper_frame_link` (fingertip / TCP) |
| (B) Orientation | Orientation-tracking weight 0.0 → -0.4, target orientation fixed to top-down (`pitch=π`) |
| (C) Target range | Restricted to a small box reachable while keeping top-down (`pos_x/y/z`) |
| (D) Position accuracy | Multi-stage tanh (std=0.02 / 0.005) + a 1cm success bonus (`position_success_bonus`) |

## 5 Result (adopted: Exp2c)

| Metric | Value |
|---|---|
| Position error (tip → target) | mean ~1.8cm (6–9mm for good targets) |
| Orientation error | mean ~7.85° (0.137rad) |
| Time within 1cm | ~6% (max 17%) |

## 6 License / Attribution

- This repository is a derivative of [MuammerBay/isaac_so_arm101](https://github.com/MuammerBay/isaac_so_arm101) (BSD-3-Clause, Copyright (c) 2025, Muammer Bay (LycheeAI), Louis Le Lay).
- The bundled `LICENSE` and the copyright headers in each source file are retained.
- The additions/modifications in this repository are distributed under the same BSD-3-Clause license.

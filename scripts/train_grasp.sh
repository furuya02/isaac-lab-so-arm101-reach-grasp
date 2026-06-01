#!/usr/bin/env bash
# 把持向け Reach タスク（指先 TCP + 上から掴む向き）の PPO 学習（rsl_rl）。
# 前提: ベースリポジトリ MuammerBay/isaac_so_arm101 を uv sync 済みで、
#       本リポジトリの src/ 配下 2 ファイルを上書き反映してあること（README 参照）。
# 使い方: bash scripts/train_grasp.sh
set -euo pipefail

uv run train \
  --task Isaac-SO-ARM101-Reach-Grasp-v0 \
  --headless \
  --num_envs 64 \
  --max_iterations 1000

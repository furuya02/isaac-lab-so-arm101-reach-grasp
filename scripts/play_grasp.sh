#!/usr/bin/env bash
# 学習済みポリシーを再生して mp4 録画する。
# 録画は --headless + --video + --enable_cameras の3点セットが必須（どれか欠けると録画されない）。
# 使い方: bash scripts/play_grasp.sh logs/rsl_rl/reach/<日時>/model_999.pt
set -euo pipefail

CKPT="${1:?再生するチェックポイント(.pt)のパスを引数で指定してください}"

uv run play \
  --task Isaac-SO-ARM101-Reach-Grasp-Play-v0 \
  --num_envs 4 \
  --headless \
  --video \
  --video_length 200 \
  --enable_cameras \
  --checkpoint "$CKPT"

# isaac-lab-so-arm101-reach-grasp

SO-ARM101 の Reach タスクを改造し、**グリッパーの指先（TCP = `gripper_frame_link`）を目標点へ、しかも「掴める向き」で到達させる** PPO 学習（Isaac Lab + rsl_rl）のための差分です。

本リポジトリは、ベースリポジトリ [MuammerBay/isaac_so_arm101](https://github.com/MuammerBay/isaac_so_arm101) に対する**改修した 2 ファイルのみ**を公開するものです。従来の Reach タスクは一切変更せず、把持向けクラスを新規追加しています。

- 環境: Isaac Lab 2.3.0 + Isaac Sim 5.1.0 / PPO（rsl_rl）/ Python 3.11 + NVIDIA GPU（CUDA 12.8）
- 追加タスク:
  - 学習: `Isaac-SO-ARM101-Reach-Grasp-v0`
  - 再生: `Isaac-SO-ARM101-Reach-Grasp-Play-v0`

> 解説記事: （公開後にリンクを追記）

## 1 含まれるファイル

```
isaac-lab-so-arm101-reach-grasp/
├── src/isaac_so_arm101/tasks/reach/
│   ├── joint_pos_env_cfg.py   # SoArm101ReachGraspEnvCfg / _PLAY + position_success_bonus を追記
│   ├── __init__.py            # Grasp タスク2件を登録
│   └── reach_env_cfg.py       # 録画カメラ（viewer.eye / lookat）位置のみ変更（映像用）
├── scripts/
│   ├── train_grasp.sh         # PPO 学習
│   └── play_grasp.sh          # 再生・録画
├── LICENSE                    # BSD-3-Clause（ベースリポジトリ由来）
└── README.md / README.ja.md
```

`joint_pos_env_cfg.py` / `__init__.py` は既存ファイルへの**追記のみ**で、従来 Reach の既存行は変更していません（元に戻すには従来タスク `Isaac-SO-ARM101-Reach-v0` を使うか `[GRASP追加]` ブロックを削除）。`reach_env_cfg.py` は**録画カメラ（viewer）の位置のみ**を変更したもので、物理・学習・報酬には影響しません（後ろ斜め上 → 前方からの見えにするための映像用の変更）。

## 2 構築手順

### (1) ベースリポジトリの clone と依存インストール

```bash
mkdir -p ~/work && cd ~/work
git clone https://github.com/MuammerBay/isaac_so_arm101.git
cd isaac_so_arm101

# flatdict のビルド対策（setuptools<81 を補う）
cat >> pyproject.toml <<'EOF'

[tool.uv.extra-build-dependencies]
flatdict = ["setuptools<81"]
EOF

uv sync   # Isaac Lab 2.3.0 + Isaac Sim 5.1.0 + torch を .venv に
```

### (2) 本リポジトリの差分を反映

本リポジトリの `src/` 配下のファイルを、ベースリポジトリの同じパスへ上書きコピーします。`reach_env_cfg.py` は録画カメラを前方からの見えにしたい場合のみコピーすれば十分です（学習だけなら不要）。

```bash
git clone https://github.com/furuya02/isaac-lab-so-arm101-reach-grasp.git ~/work/reach-grasp
cp ~/work/reach-grasp/src/isaac_so_arm101/tasks/reach/joint_pos_env_cfg.py \
   ~/work/isaac_so_arm101/src/isaac_so_arm101/tasks/reach/joint_pos_env_cfg.py
cp ~/work/reach-grasp/src/isaac_so_arm101/tasks/reach/__init__.py \
   ~/work/isaac_so_arm101/src/isaac_so_arm101/tasks/reach/__init__.py
# 録画カメラを前方アングルにする場合のみ（任意）
cp ~/work/reach-grasp/src/isaac_so_arm101/tasks/reach/reach_env_cfg.py \
   ~/work/isaac_so_arm101/src/isaac_so_arm101/tasks/reach/reach_env_cfg.py
```

### (3) タスク登録の確認

```bash
cd ~/work/isaac_so_arm101
uv run list_envs 2>&1 | grep -i grasp
# Isaac-SO-ARM101-Reach-Grasp-v0 / -Grasp-Play-v0 が見えれば OK
```

## 3 動作確認手順

### (1) 学習

```bash
cp ~/work/reach-grasp/scripts/*.sh ~/work/isaac_so_arm101/scripts/  # 任意
bash scripts/train_grasp.sh
# 実体: uv run train --task Isaac-SO-ARM101-Reach-Grasp-v0 --headless --num_envs 64 --max_iterations 1000
```

`mean_reward` が右肩上がりであれば学習は順調です。チェックポイントは `logs/rsl_rl/reach/<日時>/model_*.pt` に保存されます。

### (2) 再生・録画

```bash
bash scripts/play_grasp.sh logs/rsl_rl/reach/<日時>/model_999.pt
```

録画は `--headless` + `--video` + `--enable_cameras` の 3 点セットが必須です。動画は `logs/rsl_rl/reach/<日時>/videos/play/` に出力されます。

> GPU インスタンス（例: AWS EC2 g5）は起動しっぱなしにすると課金が積み上がります。学習・再生が終わったら停止してください。

## 4 改造の要点

| 変更 | 内容 |
|---|---|
| (A) 基準 body | 報酬・コマンドの基準を `gripper_link`（根元）→ `gripper_frame_link`（指先 / TCP）へ |
| (B) 姿勢 | 姿勢追従 weight を 0.0 → -0.4、目標姿勢を top-down（`pitch=π`）に固定 |
| (C) 目標範囲 | top-down で確実に届く小箱に限定（`pos_x/y/z`） |
| (D) 位置精度 | 多段 tanh（std=0.02 / 0.005）＋ 1cm 成功ボーナス（`position_success_bonus`） |

## 5 結果（採用 Exp2c）

| 指標 | 値 |
|---|---|
| 位置誤差（先端 → 目標） | 平均 約 1.8cm（良い目標で 6〜9mm） |
| 姿勢誤差 | 平均 約 7.85°（0.137rad） |
| 1cm 圏内の滞在割合 | 約 6%（最大 17%） |

## 6 ライセンス・出典

- 本リポジトリは [MuammerBay/isaac_so_arm101](https://github.com/MuammerBay/isaac_so_arm101)（BSD-3-Clause, Copyright (c) 2025, Muammer Bay (LycheeAI), Louis Le Lay）の派生物です。
- 同梱の `LICENSE` および各ソース冒頭の著作権表示を保持しています。
- 本リポジトリの追加・改変分も同じ BSD-3-Clause で配布します。

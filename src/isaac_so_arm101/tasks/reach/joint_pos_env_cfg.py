# Copyright (c) 2024-2025, Muammer Bay (LycheeAI), Louis Le Lay
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


import math  # [GRASP追加] 目標姿勢(pitch=π)の指定に使用

# import mdp
import isaaclab_tasks.manager_based.manipulation.reach.mdp as mdp
from isaaclab.managers import RewardTermCfg as RewTerm  # [GRASP/Exp1] 精度報酬の追加用
from isaaclab.managers import SceneEntityCfg  # [GRASP/Exp1] 精度報酬の基準body指定用
from isaaclab.utils import configclass
from isaac_so_arm101.robots import SO_ARM100_CFG, SO_ARM101_CFG  # noqa: F401
from isaac_so_arm101.tasks.reach.reach_env_cfg import ReachEnvCfg


# [GRASP/Exp2c] 成功ボーナス用: 先端(TCP)が目標位置から threshold 以内なら 1.0、外なら 0.0 を返す。
#   実績ある mdp.position_command_error(距離を返す) を流用してしきい値判定するだけ
#   (フレーム計算は mdp 側に任せるのでミスらない)。weight 正で「近いとき加点」。
def position_success_bonus(env, asset_cfg, command_name, threshold):
    dist = mdp.position_command_error(env, asset_cfg=asset_cfg, command_name=command_name)
    return (dist < threshold).float()

##
# Scene definition
##


@configclass
class SoArm100ReachEnvCfg(ReachEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # switch robot to franka
        self.scene.robot = SO_ARM100_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        # override rewards
        self.rewards.end_effector_position_tracking.params["asset_cfg"].body_names = ["gripper"]
        self.rewards.end_effector_position_tracking_fine_grained.params["asset_cfg"].body_names = ["gripper"]
        self.rewards.end_effector_orientation_tracking.params["asset_cfg"].body_names = ["gripper"]

        # TODO: reorient command target

        # override actions
        self.actions.arm_action = mdp.JointPositionActionCfg(
            asset_name="robot",
            joint_names=["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"],
            scale=0.5,
            use_default_offset=True,
        )
        # override command generator body
        # end-effector is along z-direction
        self.commands.ee_pose.body_name = ["gripper"]
        # self.commands.ee_pose.ranges.pitch = (math.pi, math.pi)


@configclass
class SoArm100ReachEnvCfg_PLAY(SoArm100ReachEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()
        # make a smaller scene for play
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        # disable randomization for play
        self.observations.policy.enable_corruption = False


@configclass
class SoArm101ReachEnvCfg(ReachEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # switch robot to franka
        self.scene.robot = SO_ARM101_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        # override rewards
        self.rewards.end_effector_position_tracking.params["asset_cfg"].body_names = ["gripper_link"]
        self.rewards.end_effector_position_tracking_fine_grained.params["asset_cfg"].body_names = ["gripper_link"]
        self.rewards.end_effector_orientation_tracking.params["asset_cfg"].body_names = ["gripper_link"]

        self.rewards.end_effector_orientation_tracking.weight = 0.0

        # override actions
        self.actions.arm_action = mdp.JointPositionActionCfg(
            asset_name="robot",
            joint_names=[".*"],
            scale=0.5,
            use_default_offset=True,
        )
        # override command generator body
        # end-effector is along z-direction
        self.commands.ee_pose.body_name = ["gripper_link"]
        # self.commands.ee_pose.ranges.pitch = (math.pi, math.pi)


@configclass
class SoArm101ReachEnvCfg_PLAY(SoArm101ReachEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()
        # make a smaller scene for play
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        # disable randomization for play
        self.observations.policy.enable_corruption = False


# ============================================================================
# [GRASP追加] ここから ―― 把持向け Reach (変更 A / A' + B)
#   ・親 SoArm101ReachEnvCfg を継承し「差分だけ」を上書き(従来 Reach は無改変)
#   ・元に戻す: タスク Isaac-SO-ARM101-Reach-v0 (= SoArm101ReachEnvCfg) を使う
#              / もしくはこのブロックを削除すれば完全に元の状態へ
# ----------------------------------------------------------------------------
#   (A) 報酬・コマンドの基準 body を gripper_link(根元) -> gripper_frame_link(指先/TCP)
#   (B) 姿勢追従報酬を有効化 (weight 0.0 -> -0.1) + 目標姿勢 pitch を下向き(π)に固定
#       ※ pitch=π は「上から掴む」想定の初期値。初回学習の様子を見て要調整。
# ============================================================================


@configclass
class SoArm101ReachGraspEnvCfg(SoArm101ReachEnvCfg):
    """把持向け Reach。親(従来 Reach)との差分のみをここで上書きする。"""

    # 指先側ダミーフレーム(把持点 / TCP)。根元の "gripper_link" との違いが要点。
    TCP_BODY = "gripper_frame_link"

    def __post_init__(self):
        # まず親(=従来 SO-ARM101 Reach)の設定を丸ごと継承
        super().__post_init__()

        # ---- (A) 報酬の距離・姿勢を測る基準を「指先(TCP)」へ ----
        #   親では body_names = ["gripper_link"] (グリッパー根元)
        self.rewards.end_effector_position_tracking.params["asset_cfg"].body_names = [self.TCP_BODY]
        self.rewards.end_effector_position_tracking_fine_grained.params["asset_cfg"].body_names = [self.TCP_BODY]
        self.rewards.end_effector_orientation_tracking.params["asset_cfg"].body_names = [self.TCP_BODY]

        # ---- (A) コマンド(目標ポーズ)の基準 body も指先に揃える ----
        #   親では body_name = ["gripper_link"]
        self.commands.ee_pose.body_name = [self.TCP_BODY]

        # ---- (B) 姿勢(向き)追従を有効化 ----
        #   親では weight = 0.0 (無効)。掴むには向きの制御が必要。
        #   検証履歴: -0.1→向き出るが位置0.16m / 0.0→位置0.09mだが向き× / -0.05→位置○向き×(弱すぎ)
        #   検証: Exp2a(小箱・weight-0.1)で位置は~1.5cmに到達したが、位置精度報酬(合計~0.19)が
        #         姿勢(-0.1で~-0.02)を約7倍上回り、姿勢が捨てられ orientation_error ~13-16°で収束せず。
        #   [Exp2b 2026-06-01] 小箱で位置に余裕ができたので姿勢 weight を -0.4 に引き上げ再バランス。
        # self.rewards.end_effector_orientation_tracking.weight = -0.05   # 弱め(向き出ず)
        # self.rewards.end_effector_orientation_tracking.weight = -0.1    # Exp1/2a: 位置報酬に負ける
        self.rewards.end_effector_orientation_tracking.weight = -0.4      # ← Exp2b: 姿勢を効かせる

        # ---- (B) 目標姿勢 = 実際に物を掴める向き(把持姿勢) ----
        #   用途: この後オブジェクトを上から掴む(top-down grasp)。
        #   グリッパーを真下に向け、降下して閉じれば把持できる姿勢を目標にする。
        #   親(reach_env_cfg.py)では roll/pitch/yaw=(0,0)。pitch=π で先端を下へ。
        #   ※ gripper_frame_link はフレーム反転(rpy 0,π,0)があるため、pitch=π が
        #     実際に「ジョー開口が水平・先端が真下」になっているかは play 動画で要確認。
        #     掴める向きになっていなければ roll/pitch/yaw を調整する。
        self.commands.ee_pose.ranges.roll = (0.0, 0.0)
        self.commands.ee_pose.ranges.pitch = (math.pi, math.pi)
        self.commands.ee_pose.ranges.yaw = (0.0, 0.0)

        # ---- [Exp2a 案Y 2026-06-01] 目標位置を「top-down で確実に届く小さい箱」に限定 ----
        #   背景: 姿勢ON(-0.1)だと top-down を保ったまま届かない目標が多く position_error が
        #         0.1〜0.2m で収束しない & 精度報酬(2cm/5mm)が発火しない。
        #   まず小箱で「届く目標なら 1cm + 把持姿勢を両立できる」ことを実証 → 段階的に拡張する。
        #   親(reach_env_cfg.py)の既定: pos_x(-0.1,0.1) pos_y(-0.25,-0.1) pos_z(0.1,0.3)
        self.commands.ee_pose.ranges.pos_x = (-0.03, 0.03)
        self.commands.ee_pose.ranges.pos_y = (-0.18, -0.14)
        self.commands.ee_pose.ranges.pos_z = (0.10, 0.14)

        # ---- (A') [Exp1 2026-06-01] 位置精度を 1cm 級まで詰めるための多段 tanh 報酬 ----
        #   親の fine_grained は std=0.1(10cm) のみ → 10cm 圏内は報酬が平坦で
        #   8cm→1cm に詰める勾配が無い。近距離ほど効く tanh を追加して勾配を作る。
        #   (tanh 報酬は「近いほど +、最大1」。weight 正。std が小さいほど近距離特化)
        _TCP = SceneEntityCfg("robot", body_names=[self.TCP_BODY])
        self.rewards.position_tracking_2cm = RewTerm(
            func=mdp.position_command_error_tanh,
            weight=0.3,
            params={"asset_cfg": _TCP, "std": 0.02, "command_name": "ee_pose"},
        )
        self.rewards.position_tracking_5mm = RewTerm(
            func=mdp.position_command_error_tanh,
            weight=0.3,
            params={"asset_cfg": _TCP, "std": 0.005, "command_name": "ee_pose"},
        )

        # ---- [Exp2c 2026-06-01] D: 成功ボーナス ----
        #   先端が目標から 1cm 以内のステップに +0.5。前線の妥協でなく「1cm 圏内」を
        #   直接・強く報酬し、位置を 1cm 切りへ引き込む(緩和目標=位置優先)。姿勢は -0.4 を維持。
        #   ※ 位置が過剰に支配して姿勢が崩れるようなら weight を下げる/しきい値を緩める。
        self.rewards.position_success_1cm = RewTerm(
            func=position_success_bonus,
            weight=0.5,
            params={"asset_cfg": _TCP, "command_name": "ee_pose", "threshold": 0.01},
        )


@configclass
class SoArm101ReachGraspEnvCfg_PLAY(SoArm101ReachGraspEnvCfg):
    def __post_init__(self):
        # post init of parent (= 把持向け設定を継承)
        super().__post_init__()
        # make a smaller scene for play
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        # disable randomization for play
        self.observations.policy.enable_corruption = False


# [GRASP追加] ここまで
# ============================================================================

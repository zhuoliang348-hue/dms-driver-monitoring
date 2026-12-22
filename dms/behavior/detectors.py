"""四类行为的判定逻辑。

每个行为都遵循同样的模式：
1. 从当前帧的感知结果计算一个**几何/语义得分**(0~1)；
2. 用 :class:`ThresholdFSM` 做**持续时间**门限；
3. 输出离散状态 + 得分，交给 :class:`BehaviorEngine` 汇总成事件。

坐标统一使用**归一化坐标**(0~1)，与人脸/手部关键点一致，
因此与分辨率、是否镜像无关。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..core.types import (
    Box,
    EyeState,
    FaceInfo,
    HeadPose,
    HeadState,
    PhoneState,
    SmokingState,
)
from ..perception.face import EAR_LEFT, EAR_RIGHT, LIP_LOWER, LIP_UPPER, MOUTH_LEFT, MOUTH_RIGHT
from ..perception.headpose import head_state_from_angles
from .fsm import ThresholdFSM

# --------------------------------------------------------------------------
# 工具
# --------------------------------------------------------------------------
def _norm_pt(p, w: int, h: int) -> np.ndarray:
    """关键点(归一化) -> 归一化坐标(直接用)。"""
    return np.asarray(p, np.float64)


def _box_norm(box: Box, w: int, h: int) -> tuple[float, float, float, float]:
    """像素包围盒 -> 归一化 (cx, cy, bw, bh)。"""
    cx = (box.x1 + box.x2) * 0.5 / max(w, 1)
    cy = (box.y1 + box.y2) * 0.5 / max(h, 1)
    bw = box.w / max(w, 1)
    bh = box.h / max(h, 1)
    return cx, cy, bw, bh


def _dist_norm(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a, np.float64) - np.asarray(b, np.float64)))


def _closeness(dist: float, near: float, far: float) -> float:
    """距离 -> 得分：<=near 得 1，>=far 得 0，中间线性。"""
    if dist <= near:
        return 1.0
    if dist >= far:
        return 0.0
    return float((far - dist) / max(far - near, 1e-6))


# --------------------------------------------------------------------------
# 1. 头部姿态
# --------------------------------------------------------------------------
@dataclass
class HeadConfig:
    yaw_limit: float = 25.0
    pitch_up_limit: float = 18.0
    pitch_down_limit: float = 22.0
    roll_limit: float = 20.0
    duration_s: float = 1.2
    release_s: float = 0.4
    ema_alpha: float = 0.35


class HeadBehavior:
    def __init__(self, cfg: HeadConfig | None = None):
        self.cfg = cfg or HeadConfig()
        self.fsm = ThresholdFSM(self.cfg.duration_s, self.cfg.release_s, score_smooth=0.4)
        self.state = HeadState.UNKNOWN

    def reset(self) -> None:
        self.fsm.reset()
        self.state = HeadState.UNKNOWN

    def update(self, ts: float, pose: HeadPose | None) -> tuple[HeadState, float, bool]:
        """返回 (离散状态, 异常得分, 是否异常)。"""
        if pose is None or not pose.valid:
            self.state = HeadState.UNKNOWN
            self.fsm.update(ts, False, 0.0)
            return self.state, 0.0, False

        c = self.cfg
        state = head_state_from_angles(
            pose.yaw, pose.pitch, pose.roll, c.yaw_limit, c.pitch_up_limit, c.pitch_down_limit, c.roll_limit
        )
        self.state = state

        # 异常得分: 各角度超出阈值的相对量取最大
        s_yaw = max(0.0, (abs(pose.yaw) - c.yaw_limit) / max(c.yaw_limit, 1e-6))
        s_up = max(0.0, (pose.pitch - c.pitch_up_limit) / max(c.pitch_up_limit, 1e-6))
        s_down = max(0.0, (-pose.pitch - c.pitch_down_limit) / max(c.pitch_down_limit, 1e-6))
        s_roll = max(0.0, (abs(pose.roll) - c.roll_limit) / max(c.roll_limit, 1e-6))
        raw = min(1.0, max(s_yaw, s_up, s_down, s_roll))

        abnormal = state in (HeadState.LEFT, HeadState.RIGHT, HeadState.UP, HeadState.DOWN, HeadState.TILT)
        st = self.fsm.update(ts, abnormal, raw)
        return state, st.score, st.on


# --------------------------------------------------------------------------
# 2. 疲劳(基于眼部指标，不重复维护状态)
# --------------------------------------------------------------------------
@dataclass
class FatigueConfig:
    closed_alarm_s: float = 1.5
    perclos_alarm: float = 0.30
    duration_s: float = 0.5
    release_s: float = 1.0


class FatigueBehavior:
    """疲劳判定由 :class:`EyeAnalyzer` 的指标驱动。

    这里只负责把"是否疲劳"变成带持续时间的状态，避免与眼部统计重复。
    """

    def __init__(self, cfg: FatigueConfig | None = None):
        self.cfg = cfg or FatigueConfig()
        self.fsm = ThresholdFSM(self.cfg.duration_s, self.cfg.release_s, score_smooth=0.3)
        self.reason = ""

    def reset(self) -> None:
        self.fsm.reset()
        self.reason = ""

    def update(
        self,
        ts: float,
        eye_state: EyeState,
        closed_duration: float,
        perclos: float,
        valid_ratio: float,
    ) -> tuple[bool, float, str]:
        """返回 (是否疲劳, 得分, 原因说明)。"""
        # 眼睛不可见时不判定(不能把 unknown 当闭眼)
        if eye_state is EyeState.UNKNOWN or valid_ratio <= 0.0:
            self.fsm.update(ts, False, 0.0)
            self.reason = ""
            return False, self.fsm.state.score, ""

        long_closed = closed_duration >= self.cfg.closed_alarm_s
        high_perclos = perclos >= self.cfg.perclos_alarm
        cond = long_closed or high_perclos

        score = 0.0
        if long_closed:
            score = max(score, min(1.0, closed_duration / max(self.cfg.closed_alarm_s, 1e-6) * 0.6 + 0.4))
        if high_perclos:
            score = max(score, min(1.0, perclos / max(self.cfg.perclos_alarm, 1e-6) * 0.6))

        st = self.fsm.update(ts, cond, score)
        if long_closed:
            self.reason = f"持续闭眼 {closed_duration:.1f}s"
        elif high_perclos:
            self.reason = f"PERCLOS {perclos * 100:.0f}%"
        elif not st.on:
            self.reason = ""
        return st.on, st.score, self.reason


# --------------------------------------------------------------------------
# 3. 吸烟
# --------------------------------------------------------------------------
@dataclass
class SmokingConfig:
    conf: float = 0.35
    hand_mouth_dist: float = 0.12     # 手(指尖)到嘴的归一化距离
    cig_mouth_dist: float = 0.16      # 香烟到嘴的距离
    duration_s: float = 1.0
    release_s: float = 0.8
    score_smooth: float = 0.4
    max_cig_w: float = 0.12           # 香烟宽度上限(归一化)，过大视为瓶子/杯子
    min_cig_aspect: float = 1.6       # 长宽比下限(香烟是细长的)


class SmokingBehavior:
    """香烟检测 + 手/嘴空间关系 + 持续时间。

    防误报(喝水/拿笔/吃东西/摸脸)：
    - 只认 **cigarette 类别**的检测框(自定义模型)，不靠几何形状硬猜；
    - 香烟必须是细长物体(长宽比 >= min_cig_aspect)，且不能太大(排除瓶子/杯子)；
    - 必须**同时**满足"手在嘴边"与"香烟在嘴边"，仅手碰脸不触发；
    - 条件需持续 duration_s 秒。
    """

    def __init__(self, cfg: SmokingConfig | None = None):
        self.cfg = cfg or SmokingConfig()
        self.fsm = ThresholdFSM(self.cfg.duration_s, self.cfg.release_s, self.cfg.score_smooth)
        self.state = SmokingState.ABSENT
        self.last_score = 0.0

    def reset(self) -> None:
        self.fsm.reset()
        self.state = SmokingState.ABSENT
        self.last_score = 0.0

    def update(
        self,
        ts: float,
        face: FaceInfo | None,
        hands: list,
        cig_boxes: list[Box],
        w: int,
        h: int,
        ready: bool = True,
    ) -> tuple[SmokingState, float, bool]:
        """返回 (状态, 得分, 是否判定为疑似吸烟)。"""
        if not ready:
            # 权重缺失：模块根本没运行。绝不能返回 ABSENT，
            # 那等于断言"没有吸烟"，属于伪造结论。
            self.state = SmokingState.NOT_READY
            self.last_score = 0.0
            self.fsm.update(ts, False, 0.0)
            return self.state, 0.0, False

        if not cig_boxes:
            self.state = SmokingState.ABSENT
            self.last_score = 0.0
            self.fsm.update(ts, False, 0.0)
            return self.state, 0.0, False

        # 选出最像香烟的一个框
        best: Box | None = None
        best_score = 0.0
        for b in cig_boxes:
            cx, cy, bw, bh = _box_norm(b, w, h)
            if bw > self.cfg.max_cig_w and bh > self.cfg.max_cig_w:
                continue  # 太大，可能是瓶子/杯子
            aspect = max(bw, bh) / max(min(bw, bh), 1e-6)
            if aspect < self.cfg.min_cig_aspect:
                continue  # 不够细长
            if b.score > best_score:
                best, best_score = b, b.score

        if best is None:
            self.state = SmokingState.PRESENT
            self.last_score = 0.0
            self.fsm.update(ts, False, 0.0)
            return self.state, 0.0, False

        cx, cy, bw, bh = _box_norm(best, w, h)
        cig_pt = np.array([cx, cy])

        mouth = None
        if face is not None:
            mouth = (face.landmarks[LIP_UPPER] + face.landmarks[LIP_LOWER]) * 0.5
        hand_near_mouth = 0.0
        hand_pts = []
        if face is not None:
            for hd in hands:
                # 用指尖(食指/拇指)判断，避免手掌大范围覆盖造成误判
                for tip in (hd.index_tip, hd.thumb_tip):
                    d = _dist_norm(tip, mouth)
                    hand_pts.append(d)
                    hand_near_mouth = max(hand_near_mouth, _closeness(d, self.cfg.hand_mouth_dist * 0.6,
                                                                     self.cfg.hand_mouth_dist))

        cig_near_mouth = 0.0
        if mouth is not None:
            d = _dist_norm(cig_pt, mouth)
            cig_near_mouth = _closeness(d, self.cfg.cig_mouth_dist * 0.5, self.cfg.cig_mouth_dist)

        # 综合得分: 检测置信度 + 香烟靠近嘴 + 手靠近嘴
        score = 0.45 * best.score + 0.35 * cig_near_mouth + 0.20 * hand_near_mouth
        cond = cig_near_mouth > 0.5 and (hand_near_mouth > 0.3 or not hands)

        if cond:
            self.state = SmokingState.HAND_TO_MOUTH
        elif cig_near_mouth > 0.2:
            self.state = SmokingState.PRESENT
        else:
            self.state = SmokingState.PRESENT

        st = self.fsm.update(ts, cond, score)
        self.last_score = st.score
        if st.on:
            self.state = SmokingState.SUSPECTED
        return self.state, st.score, st.on


# --------------------------------------------------------------------------
# 4. 打电话
# --------------------------------------------------------------------------
@dataclass
class PhoneConfig:
    conf: float = 0.35
    hand_phone_dist: float = 0.15
    ear_phone_dist: float = 0.18
    duration_s: float = 1.0
    release_s: float = 0.8
    score_smooth: float = 0.4
    view_pitch: float = 15.0          # 低头超过此角度视为"看手机"


class PhoneBehavior:
    """区分 手机存在 / 手持 / 查看 / 疑似通话。

    - **PRESENT**: 检测到手机，但没有手拿着它
    - **HOLDING**: 手机与手重叠/相邻(手持)
    - **VIEWING**: 手持 + 明显低头(看屏幕)
    - **CALLING** : 手机贴近耳朵 + 手持，且持续 duration_s 秒
    """

    def __init__(self, cfg: PhoneConfig | None = None):
        self.cfg = cfg or PhoneConfig()
        self.fsm = ThresholdFSM(self.cfg.duration_s, self.cfg.release_s, self.cfg.score_smooth)
        self.state = PhoneState.ABSENT
        self.last_score = 0.0

    def reset(self) -> None:
        self.fsm.reset()
        self.state = PhoneState.ABSENT
        self.last_score = 0.0

    def update(
        self,
        ts: float,
        face: FaceInfo | None,
        hands: list,
        phone_boxes: list[Box],
        pose: HeadPose | None,
        w: int,
        h: int,
        ready: bool = True,
    ) -> tuple[PhoneState, float, bool]:
        if not ready or not phone_boxes:
            self.state = PhoneState.ABSENT
            self.last_score = 0.0
            self.fsm.update(ts, False, 0.0)
            return self.state, 0.0, False

        phone = max(phone_boxes, key=lambda b: b.score)
        pcx, pcy, pbw, pbh = _box_norm(phone, w, h)
        phone_pt = np.array([pcx, pcy])

        # --- 是否手持 ---
        hand_near = 0.0
        if hands:
            for hd in hands:
                hx1, hy1, hx2, hy2 = hd.bbox
                # 手框中心与手机中心的归一化距离
                hc = np.array([(hx1 + hx2) * 0.5, (hy1 + hy2) * 0.5])
                d = _dist_norm(hc, phone_pt)
                hand_near = max(hand_near, _closeness(d, self.cfg.hand_phone_dist * 0.5,
                                                      self.cfg.hand_phone_dist))
                # 指尖是否碰到手机
                for tip in (hd.index_tip, hd.thumb_tip):
                    d2 = _dist_norm(tip, phone_pt)
                    hand_near = max(hand_near, _closeness(d2, self.cfg.hand_phone_dist * 0.4,
                                                          self.cfg.hand_phone_dist))
        holding = hand_near > 0.35

        # --- 是否贴近耳朵 ---
        ear_near = 0.0
        if face is not None:
            for idx in (EAR_LEFT, EAR_RIGHT):
                d = _dist_norm(face.landmarks[idx], phone_pt)
                ear_near = max(ear_near, _closeness(d, self.cfg.ear_phone_dist * 0.5,
                                                    self.cfg.ear_phone_dist))

        # --- 是否低头看屏幕 ---
        looking_down = pose is not None and pose.valid and pose.pitch <= -self.cfg.view_pitch

        if not holding:
            self.state = PhoneState.PRESENT
            score = 0.3 * phone.score
            cond = False
        else:
            score = 0.35 * phone.score + 0.35 * ear_near + 0.30 * hand_near
            cond = ear_near > 0.45 and holding
            if cond:
                self.state = PhoneState.HOLDING  # 待持续时间满足再升级
            elif looking_down:
                self.state = PhoneState.VIEWING
            else:
                self.state = PhoneState.HOLDING

        st = self.fsm.update(ts, cond, score)
        self.last_score = st.score
        if st.on:
            self.state = PhoneState.CALLING
        return self.state, st.score, st.on


__all__ = [
    "HeadBehavior",
    "HeadConfig",
    "FatigueBehavior",
    "FatigueConfig",
    "SmokingBehavior",
    "SmokingConfig",
    "PhoneBehavior",
    "PhoneConfig",
]

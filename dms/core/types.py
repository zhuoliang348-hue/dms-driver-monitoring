"""核心数据类型。

设计要点
--------
所有跨线程传递的数据都带 **统一的单调时间戳** (``ts``)，它是
"从本次监测会话开始计算的秒数"，视频、曲线、事件都用它对齐，
避免不同线程各自取 ``time.time()`` 造成错位。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum

import numpy as np


# --------------------------------------------------------------------------
# 枚举
# --------------------------------------------------------------------------
class EyeState(str, Enum):
    OPEN = "open"
    CLOSED = "closed"
    UNKNOWN = "unknown"      # 人脸/眼睛不可见时必须是 unknown，不能当成闭眼


class HeadState(str, Enum):
    NORMAL = "normal"
    LEFT = "left"            # 左转头
    RIGHT = "right"
    UP = "up"
    DOWN = "down"
    TILT = "tilt"            # 侧倾
    UNKNOWN = "unknown"


class PhoneState(str, Enum):
    UNKNOWN = "unknown"      # 检测结果过期，不能判为“无”
    ABSENT = "absent"        # 画面里没有手机
    PRESENT = "present"      # 有手机但没拿
    HOLDING = "holding"      # 手拿着手机
    VIEWING = "viewing"      # 低头看手机
    CALLING = "calling"      # 疑似手持通话


class SmokingState(str, Enum):
    UNKNOWN = "unknown"
    NOT_READY = "not_ready"  # 无香烟权重，模块未运行(不可断言"没吸烟")
    ABSENT = "absent"
    PRESENT = "present"      # 检测到香烟
    HAND_TO_MOUTH = "hand_to_mouth"
    SUSPECTED = "suspected"  # 疑似吸烟


class ModuleStatus(str, Enum):
    OK = "ok"
    NOT_READY = "not_ready"  # 模型/权重缺失，模块未就绪
    ERROR = "error"


class EventType(str, Enum):
    HEAD_ABNORMAL = "head_abnormal"
    FATIGUE = "fatigue"
    SMOKING = "smoking"
    PHONE_CALL = "phone_call"


EVENT_LABELS = {
    EventType.HEAD_ABNORMAL: "头部姿态异常",
    EventType.FATIGUE: "疲劳驾驶",
    EventType.SMOKING: "疑似吸烟",
    EventType.PHONE_CALL: "疑似打电话",
}


# --------------------------------------------------------------------------
# 帧与检测
# --------------------------------------------------------------------------
@dataclass(slots=True)
class Frame:
    """一帧图像。``ts`` 为会话内单调时间戳(秒)。"""

    index: int
    ts: float
    image: np.ndarray
    monotonic: float = field(default_factory=time.monotonic)

    @property
    def shape(self) -> tuple[int, int]:
        return int(self.image.shape[1]), int(self.image.shape[0])


@dataclass(slots=True)
class Box:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    cls_id: int
    label: str

    @property
    def w(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def h(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)

    def iou(self, other: "Box") -> float:
        ix1, iy1 = max(self.x1, other.x1), max(self.y1, other.y1)
        ix2, iy2 = min(self.x2, other.x2), min(self.y2, other.y2)
        iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
        inter = iw * ih
        union = self.w * self.h + other.w * other.h - inter
        return float(inter / union) if union > 0 else 0.0


@dataclass(slots=True)
class FaceInfo:
    """人脸关键点与派生几何量，坐标均为原图像素坐标。"""

    bbox: tuple[float, float, float, float]
    landmarks: np.ndarray              # (N,2) 归一化 0~1
    ear_left: float
    ear_right: float
    ear: float
    eye_state: EyeState
    mouth_open: float = 0.0
    quality: float = 1.0
    # MediaPipe 面部变换矩阵(4x4, 列主序)，来自其内部稳健三维人脸模型。
    # 有它时头部姿态改用矩阵分解，比 6 点 solvePnP 稳定得多。
    transform: np.ndarray | None = None

    @property
    def has_eyes(self) -> bool:
        return self.eye_state is not EyeState.UNKNOWN


@dataclass(slots=True)
class HeadPose:
    yaw: float
    pitch: float
    roll: float
    rvec: np.ndarray | None = None
    tvec: np.ndarray | None = None
    reproj_error: float = 0.0
    valid: bool = True
    method: str = ""  # mediapipe_transform / solvepnp

    def as_tuple(self) -> tuple[float, float, float]:
        return (self.yaw, self.pitch, self.roll)


@dataclass(slots=True)
class ObjectDetections:
    """一次 YOLO 推理的结果。"""

    boxes: list[Box] = field(default_factory=list)
    latency_ms: float = 0.0
    ts: float = 0.0
    # 每个模型独立记录执行状态；空 boxes 只有在状态 OK 时才表示未检出。
    statuses: dict[str, ModuleStatus] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)

    def valid_for(self, module: str) -> bool:
        return self.statuses.get(module, ModuleStatus.OK) is ModuleStatus.OK

    def by_label(self, label: str) -> list[Box]:
        return [b for b in self.boxes if b.label == label]

    @property
    def best_phone(self) -> Box | None:
        cands = self.by_label("cell phone") + self.by_label("phone")
        return max(cands, key=lambda b: b.score) if cands else None

    @property
    def best_cigarette(self) -> Box | None:
        cands = self.by_label("cigarette") + self.by_label("smoke")
        return max(cands, key=lambda b: b.score) if cands else None


# --------------------------------------------------------------------------
# 每帧的完整分析结果(传给 GUI / 行为引擎 / 数据库)
# --------------------------------------------------------------------------
@dataclass(slots=True)
class FrameAnalysis:
    ts: float
    frame_index: int
    face: FaceInfo | None = None
    pose: HeadPose | None = None
    objects: ObjectDetections | None = None
    hands: list = field(default_factory=list)     # list[HandInfo]，用于叠加绘制
    # 行为判定结果(由 behavior 层填充)
    head_state: HeadState = HeadState.UNKNOWN
    smoking_state: SmokingState = SmokingState.ABSENT
    smoking_score: float = 0.0
    phone_state: PhoneState = PhoneState.ABSENT
    phone_score: float = 0.0
    fatigue_score: float = 0.0
    perclos: float = 0.0
    ear: float = 0.0
    eye_state: EyeState = EyeState.UNKNOWN
    closed_duration: float = 0.0
    alerts: list[str] = field(default_factory=list)
    infer_ms: dict[str, float] = field(default_factory=dict)
    # 478 关键点行为分类器输出：(类别名, 置信度)。
    # None 表示模型未就绪——此时界面必须显示"未就绪"，不得用规则结果冒充。
    behavior: tuple[str, float] | None = None
    # 最近一次实际执行人脸推理的帧，以及尚未减去零位的姿态。
    face_frame_index: int | None = None
    raw_pose: HeadPose | None = None
    # Bound to the image actually analyzed; never pair with a newer capture.
    frame: Frame | None = None
    hand_frame_index: int | None = None
    object_frame_index: int | None = None
    validity: dict[str, bool] = field(default_factory=dict)


@dataclass(slots=True)
class AlertEvent:
    """一次异常行为事件。"""

    event_type: EventType
    start_ts: float
    end_ts: float
    score: float
    detail: str = ""

    @property
    def duration(self) -> float:
        return max(0.0, self.end_ts - self.start_ts)

    @property
    def label(self) -> str:
        return EVENT_LABELS.get(self.event_type, self.event_type.value)


def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def now_iso() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


__all__ = [
    "EyeState",
    "HeadState",
    "PhoneState",
    "SmokingState",
    "ModuleStatus",
    "EventType",
    "EVENT_LABELS",
    "Frame",
    "Box",
    "FaceInfo",
    "HeadPose",
    "ObjectDetections",
    "FrameAnalysis",
    "AlertEvent",
    "clamp",
    "now_iso",
]

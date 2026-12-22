"""人脸与手部关键点检测(MediaPipe Tasks API)。

MediaPipe 1.2.x 只提供 Tasks API，这里封装成同步的、可复用的分析器：
- :class:`FaceAnalyzer`  -> 478 点人脸网格 + EAR + 嘴部开合
- :class:`HandAnalyzer`  -> 21 点手部关键点 + 包围盒

两者都用 VIDEO 模式(带帧间跟踪，比 IMAGE 模式更稳、更快)。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..core.io_utils import read_bytes
from ..core.logging_setup import get_logger
from ..core.types import EyeState, FaceInfo

log = get_logger("perception.face")


def _model_buffer(path: Path) -> bytes:
    """把 .task 模型读成字节。

    MediaPipe 的 C++ 层无法打开含中文的路径，而本项目位于中文目录，
    因此统一用 ``model_asset_buffer`` 传字节，绕开路径问题。
    """
    return read_bytes(path)

# --------------------------------------------------------------------------
# 关键点索引(MediaPipe FaceMesh 标准拓扑)
# --------------------------------------------------------------------------
# 每只眼 6 点: 外角, 上1, 上2, 内角, 下2, 下1 —— 标准 EAR 公式用
RIGHT_EYE = (33, 160, 158, 133, 153, 144)
LEFT_EYE = (362, 385, 387, 263, 373, 380)
# 嘴部
MOUTH_LEFT, MOUTH_RIGHT = 61, 291
LIP_UPPER, LIP_LOWER = 13, 14
# 头部姿态 6 点模型
NOSE_TIP = 1
CHIN = 152
# 耳部(用于手机贴近耳朵的判断)
EAR_LEFT, EAR_RIGHT = 234, 454
# 额头/眉心中点(用于估计人脸尺寸)
GLABELLA = 9
# 左右眼中心(用于计算眼睛中点)
EYE_CENTER_LEFT = 468 if False else 33   # 33/133 中点近似
EYE_CENTER_RIGHT = 362


@dataclass
class HandInfo:
    landmarks: np.ndarray          # (21,2) 归一化
    handedness: str = ""           # Left / Right
    score: float = 0.0

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        x1, y1 = self.landmarks.min(axis=0)
        x2, y2 = self.landmarks.max(axis=0)
        return float(x1), float(y1), float(x2), float(y2)

    @property
    def center(self) -> tuple[float, float]:
        return tuple(self.landmarks.mean(axis=0).tolist())  # type: ignore[return-value]

    @property
    def index_tip(self) -> np.ndarray:
        return self.landmarks[8]

    @property
    def thumb_tip(self) -> np.ndarray:
        return self.landmarks[4]

    @property
    def wrist(self) -> np.ndarray:
        return self.landmarks[0]


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(a, np.float64) - np.asarray(b, np.float64)))


def compute_ear(lm: np.ndarray, idx: tuple[int, int, int, int, int, int]) -> float:
    """标准 6 点 EAR = (|p2-p6| + |p3-p5|) / (2|p1-p4|)。

    睁眼约 0.25~0.35，闭眼接近 0。
    """
    p1, p2, p3, p4, p5, p6 = (lm[i] for i in idx)
    v1 = _dist(p2, p6)
    v2 = _dist(p3, p5)
    h = _dist(p1, p4)
    if h < 1e-6:
        return 0.0
    return float((v1 + v2) / (2.0 * h))


class FaceAnalyzer:
    """人脸关键点分析器。线程不安全——每个推理线程各建一个实例。"""

    def __init__(
        self,
        model_path: str | Path = "models/face_landmarker.task",
        num_faces: int = 1,
        min_face_detection_confidence: float = 0.5,
        min_face_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ):
        self.model_path = Path(model_path)
        self._ts_ms = 0
        self._lm = None
        if not self.model_path.exists():
            log.error("人脸模型不存在: %s", self.model_path)
            return
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mpp
            from mediapipe.tasks.python import vision

            self._mp = mp
            opts = vision.FaceLandmarkerOptions(
                base_options=mpp.BaseOptions(model_asset_buffer=_model_buffer(self.model_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=num_faces,
                min_face_detection_confidence=min_face_detection_confidence,
                min_face_presence_confidence=min_face_presence_confidence,
                min_tracking_confidence=min_tracking_confidence,
                output_face_blendshapes=True,
                # 输出面部变换矩阵(4x4)。它由 MediaPipe 内部的三维人脸模型求解，
                # 比"6 个关键点 + 手写 3D 模型 + solvePnP"稳定得多，
                # 是头部姿态精度的主要来源。
                output_facial_transformation_matrixes=True,
            )
            self._lm = vision.FaceLandmarker.create_from_options(opts)
            log.info("人脸关键点模型已加载: %s", self.model_path.name)
        except Exception as exc:  # noqa: BLE001
            log.error("人脸模型加载失败: %s", exc)
            self._lm = None

    @property
    def ready(self) -> bool:
        return self._lm is not None

    def analyze(self, bgr: np.ndarray, ts: float, ear_closed: float = 0.16) -> tuple[FaceInfo | None, float]:
        """返回 (人脸信息, 耗时ms)。未检测到人脸时返回 (None, ms)。"""
        if self._lm is None:
            return None, 0.0
        import cv2

        t0 = time.perf_counter()
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        self._ts_ms = max(self._ts_ms + 1, int(ts * 1000))
        res = self._lm.detect_for_video(img, self._ts_ms)
        dt = (time.perf_counter() - t0) * 1000.0

        if not res.face_landmarks:
            return None, dt

        lm = np.array([[p.x, p.y] for p in res.face_landmarks[0]], np.float64)
        h, w = bgr.shape[:2]

        ear_l = compute_ear(lm, LEFT_EYE)
        ear_r = compute_ear(lm, RIGHT_EYE)
        ear = (ear_l + ear_r) * 0.5

        # 融合 blendshape 的眼部闭合信号，提升对低头/眼镜的鲁棒性
        blink = self._blink_from_blendshapes(res)
        if blink is not None:
            # blendshape 是 0~1 的闭眼程度，转成"是否闭眼"的强信号
            closed_by_blend = blink > 0.55
            closed_by_ear = ear < ear_closed
            if closed_by_blend and not closed_by_ear and ear < ear_closed * 1.35:
                closed_by_ear = True
            state = EyeState.CLOSED if (closed_by_ear or closed_by_blend) else EyeState.OPEN
        else:
            state = EyeState.CLOSED if ear < ear_closed else EyeState.OPEN

        x1, y1 = lm.min(axis=0)
        x2, y2 = lm.max(axis=0)
        mouth_open = _dist(lm[LIP_UPPER], lm[LIP_LOWER]) / max(_dist(lm[MOUTH_LEFT], lm[MOUTH_RIGHT]), 1e-6)

        # 面部变换矩阵(4x4)：供头部姿态估计使用
        transform = None
        try:
            mats = getattr(res, "facial_transformation_matrixes", None)
            if mats:
                transform = np.asarray(mats[0], np.float64).reshape(4, 4)
        except Exception:  # noqa: BLE001
            transform = None

        return (
            FaceInfo(
                bbox=(float(x1 * w), float(y1 * h), float(x2 * w), float(y2 * h)),
                landmarks=lm,
                ear_left=ear_l,
                ear_right=ear_r,
                ear=ear,
                eye_state=state,
                mouth_open=float(mouth_open),
                transform=transform,
            ),
            dt,
        )

    @staticmethod
    def _blink_from_blendshapes(res) -> float | None:
        try:
            if not res.face_blendshapes:
                return None
            cats = {c.category_name: c.score for c in res.face_blendshapes[0]}
            l = cats.get("eyeBlinkLeft", 0.0)
            r = cats.get("eyeBlinkRight", 0.0)
            return float((l + r) * 0.5)
        except Exception:  # noqa: BLE001
            return None

    def close(self) -> None:
        if self._lm is not None:
            try:
                self._lm.close()
            except Exception:  # noqa: BLE001
                pass
            self._lm = None


class HandAnalyzer:
    """手部关键点(21 点)。用于吸烟/打电话的手-嘴、手-耳空间关系判断。"""

    def __init__(
        self,
        model_path: str | Path = "models/hand_landmarker.task",
        max_hands: int = 2,
        min_hand_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ):
        self.model_path = Path(model_path)
        self._ts_ms = 0
        self._lm = None
        if not self.model_path.exists():
            log.error("手部模型不存在: %s", self.model_path)
            return
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mpp
            from mediapipe.tasks.python import vision

            self._mp = mp
            opts = vision.HandLandmarkerOptions(
                base_options=mpp.BaseOptions(model_asset_buffer=_model_buffer(self.model_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=max_hands,
                min_hand_detection_confidence=min_hand_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self._lm = vision.HandLandmarker.create_from_options(opts)
            log.info("手部关键点模型已加载: %s", self.model_path.name)
        except Exception as exc:  # noqa: BLE001
            log.error("手部模型加载失败: %s", exc)
            self._lm = None

    @property
    def ready(self) -> bool:
        return self._lm is not None

    def analyze(self, bgr: np.ndarray, ts: float) -> tuple[list[HandInfo], float]:
        if self._lm is None:
            return [], 0.0
        import cv2

        t0 = time.perf_counter()
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        self._ts_ms = max(self._ts_ms + 1, int(ts * 1000))
        res = self._lm.detect_for_video(img, self._ts_ms)
        dt = (time.perf_counter() - t0) * 1000.0

        hands: list[HandInfo] = []
        for i, hl in enumerate(res.hand_landmarks or []):
            pts = np.array([[p.x, p.y] for p in hl], np.float64)
            name, score = "", 0.0
            if res.handedness and i < len(res.handedness):
                cat = res.handedness[i][0]
                name = cat.category_name
                score = float(cat.score)
            hands.append(HandInfo(landmarks=pts, handedness=name, score=score))
        return hands, dt

    def close(self) -> None:
        if self._lm is not None:
            try:
                self._lm.close()
            except Exception:  # noqa: BLE001
                pass
            self._lm = None


__all__ = [
    "FaceAnalyzer",
    "HandAnalyzer",
    "HandInfo",
    "compute_ear",
    "RIGHT_EYE",
    "LEFT_EYE",
    "MOUTH_LEFT",
    "MOUTH_RIGHT",
    "LIP_UPPER",
    "LIP_LOWER",
    "NOSE_TIP",
    "CHIN",
    "EAR_LEFT",
    "EAR_RIGHT",
]

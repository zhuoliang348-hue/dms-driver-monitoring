"""478 人脸关键点 -> 归一化特征向量。

为什么不是「把关键点喂给 YOLO」
------------------------------
YOLO 是在图像网格上做检测的模型，输入必须是**有空间邻域结构的图像**。
478 个关键点是一组无序(有语义但无网格)的坐标，直接喂给 YOLO 既没有卷积意义，
也无法定义 anchor/stride。可行的做法是**关键点序列分类器**：
把归一化后的坐标拼成特征向量，输入 MLP / GRU 做行为分类。
本模块就是这条流水线的特征前端。

归一化要解决什么
----------------
原始像素坐标里，人的远近、站位、头的倾斜都会让同一表情的坐标差异巨大。
因此依次消除：
1. **平移**：以双眼中点为原点；
2. **尺度**：以双眼外角距离为单位长度；
3. **滚转**（可选）：把双眼连线旋转到水平，使特征不受头部侧倾影响。

这样同一行为在不同距离/位置下得到相近特征，模型才学得动。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# MediaPipe FaceMesh 关键索引
RIGHT_EYE_OUTER = 33
LEFT_EYE_OUTER = 263

N_LANDMARKS = 478
DEFAULT_DIM = N_LANDMARKS * 2          # x, y


@dataclass
class FeatureConfig:
    """特征提取配置。"""

    align_roll: bool = True            # 旋转对齐双眼连线
    use_z: bool = False                # 是否使用 MediaPipe 的 z(相对深度)
    window: int = 1                    # 时序窗口帧数(>1 时按帧拼接)
    extra: bool = True                 # 追加 EAR/MAR/姿态等低维特征


class LandmarkFeatureExtractor:
    """把单帧/多帧关键点转成定长特征向量。"""

    def __init__(self, cfg: FeatureConfig | None = None):
        self.cfg = cfg or FeatureConfig()
        self.per_frame_dim = N_LANDMARKS * (3 if self.cfg.use_z else 2)
        self.dim = self.per_frame_dim * max(1, self.cfg.window) + (5 if self.cfg.extra else 0)

    # ------------------------------------------------------------------
    def _normalize_one(self, landmarks: np.ndarray) -> np.ndarray | None:
        """单帧归一化，返回 (per_frame_dim,) 或 None。"""
        if landmarks is None:
            return None
        pts = np.asarray(landmarks, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[0] < N_LANDMARKS:
            return None
        use_z = self.cfg.use_z and pts.shape[1] >= 3
        xy = pts[:N_LANDMARKS, :2]
        if not np.all(np.isfinite(xy)):
            return None

        right = xy[RIGHT_EYE_OUTER]
        left = xy[LEFT_EYE_OUTER]
        center = (right + left) / 2.0
        vec = left - right
        scale = float(np.hypot(vec[0], vec[1]))
        if not np.isfinite(scale) or scale < 1e-6:
            return None

        out = (xy - center) / scale

        if self.cfg.align_roll:
            ang = float(np.arctan2(vec[1], vec[0]))
            c, s = np.cos(-ang), np.sin(-ang)
            rot = np.array([[c, -s], [s, c]], dtype=np.float64)
            out = out @ rot.T

        if use_z:
            z = pts[:N_LANDMARKS, 2]
            z = (z - np.nanmean(z)) / scale
            out = np.concatenate([out, z[:, None]], axis=1)

        return out.reshape(-1).astype(np.float32)

    # ------------------------------------------------------------------
    def _extra(self, ear, mar, yaw, pitch, roll) -> np.ndarray:
        """追加的低维特征（只追加一次，不随窗口重复）。"""
        return np.array([
            float(ear if ear is not None else 0.0),
            float(mar if mar is not None else 0.0),
            float(yaw) / 90.0,
            float(pitch) / 90.0,
            float(roll) / 90.0,
        ], dtype=np.float32)

    def extract(
        self,
        landmarks: np.ndarray,
        ear: float | None = None,
        mar: float | None = None,
        yaw: float = 0.0,
        pitch: float = 0.0,
        roll: float = 0.0,
    ) -> np.ndarray | None:
        """单帧特征向量，形状 ``(dim,)``；无效输入返回 None。"""
        f = self._normalize_one(landmarks)
        if f is None:
            return None
        if self.cfg.extra:
            f = np.concatenate([f, self._extra(ear, mar, yaw, pitch, roll)])
        return f

    def extract_window(self, frames: list[np.ndarray], **kw) -> np.ndarray | None:
        """多帧特征拼接，形状 ``(dim,)``；任一帧无效返回 None。

        注意：额外特征（EAR/MAR/姿态）只在**末尾追加一次**，
        不能每帧都追加，否则维度与 ``self.dim`` 不一致。
        """
        w = max(1, self.cfg.window)
        if not frames or len(frames) < w:
            return None
        parts = []
        for lm in frames[-w:]:
            f = self._normalize_one(lm)
            if f is None:
                return None
            parts.append(f)
        out = np.concatenate(parts)
        if self.cfg.extra:
            out = np.concatenate([
                out,
                self._extra(
                    kw.get("ear"), kw.get("mar"),
                    kw.get("yaw", 0.0), kw.get("pitch", 0.0), kw.get("roll", 0.0),
                ),
            ])
        return out.astype(np.float32)


__all__ = [
    "DEFAULT_DIM",
    "N_LANDMARKS",
    "FeatureConfig",
    "LandmarkFeatureExtractor",
]

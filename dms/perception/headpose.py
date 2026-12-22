"""头部姿态估计：solvePnP + Rodrigues，输出 Yaw / Pitch / Roll。

坐标约定(OpenCV 相机坐标系)：X 向右、Y 向下、Z 向前(指向人脸)。
角度定义：
- **Yaw**   绕 Y 轴，正值 = 驾驶员向**左**转头(画面里脸转向其右侧)
- **Pitch** 绕 X 轴，正值 = **抬头**，负值 = 低头
- **Roll**  绕 Z 轴，正值 = 头部向其**左**侧倾

没有任何标定文件时，用图像尺寸估计一个近似内参(f≈w)，此时精度下降但仍可用，
并在结果里标记 ``approx_intrinsics=True`` 供界面提示。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from ..core.buffers import Ema
from ..core.types import HeadPose
from .face import CHIN, MOUTH_LEFT, MOUTH_RIGHT, NOSE_TIP, RIGHT_EYE, LEFT_EYE

# 通用人脸 3D 模型点(毫米)，**直接定义在相机坐标系下**：
# X 向右(画面右)、Y 向下、Z 远离相机。鼻尖在原点(人脸最凸出处)。
# 用这种约定，正视前方时 R ≈ I，三个角度都接近 0，不会出现 180° 镜像解。
# 比例取自成人平均人脸(外眼角间距约 90mm，鼻尖到下巴约 95mm)。
MODEL_POINTS = np.array(
    [
        (0.0, 0.0, 0.0),        # 鼻尖 1
        (0.0, 95.0, 15.0),      # 下巴 152 (下方、稍远)
        (-45.0, -33.0, 8.0),    # 眼外角 33 (画面左 = 驾驶员右眼)
        (45.0, -33.0, 8.0),     # 眼外角 362(画面右 = 驾驶员左眼)
        (-32.0, 45.0, 10.0),    # 嘴角 61
        (32.0, 45.0, 10.0),     # 嘴角 291
    ],
    np.float64,
)

# 对应关键点索引
LANDMARK_IDS = (NOSE_TIP, CHIN, RIGHT_EYE[0], LEFT_EYE[0], MOUTH_LEFT, MOUTH_RIGHT)


def default_intrinsics(image_size: tuple[int, int]) -> np.ndarray:
    """无标定文件时的近似内参。"""
    w, h = image_size
    f = float(max(w, h))
    return np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1]], np.float64)


def rotation_to_euler(R: np.ndarray) -> tuple[float, float, float]:
    """旋转矩阵 -> (yaw, pitch, roll)，单位为度。"""
    sy = math.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
    if sy > 1e-6:
        pitch = math.atan2(R[2, 1], R[2, 2])
        yaw = math.atan2(-R[2, 0], sy)
        roll = math.atan2(R[1, 0], R[0, 0])
    else:  # 万向锁
        pitch = math.atan2(-R[1, 2], R[1, 1])
        yaw = math.atan2(-R[2, 0], sy)
        roll = 0.0
    return math.degrees(yaw), math.degrees(pitch), math.degrees(roll)


# ----------------------------------------------------------------------
# MediaPipe 面部变换矩阵 -> 姿态角
# ----------------------------------------------------------------------
# MediaPipe 的 facial_transformation_matrixes 把其内部"标准人脸模型"变换到
# **它自己的相机坐标系**：X 向右、Y 向上、Z 指向观察者（OpenGL 风格）。
#
# 本项目的相机系约定是：X 向右、Y 向下、Z 指向场景深处（OpenCV 风格）。
# 两者相差一个 diag(1, -1, -1) 的基变换。
#
# 该约定曾通过真实摄像头对照采样确认：同时比较 solvePnP 结果
# 与矩阵的 3 个轴向量，由 R 的列向量（脸的右/上/前方向）
# 在相机系中的朝向反推得出——y 轴基本沿 +Y、z 轴基本沿 +Z 指向观察者，
# 因此判定为 Y 向上 / Z 指向观察者。
_MP_TO_CAM = np.diag([1.0, -1.0, -1.0])


def euler_from_transform(transform: np.ndarray) -> tuple[float, float, float]:
    """由 MediaPipe 4x4 面部变换矩阵求 (yaw, pitch, roll)，单位为度。

    角度定义与 solvePnP 路径一致：
    - **Yaw**   正值 = 驾驶员向**左**转头
    - **Pitch** 正值 = **抬头**，负值 = 低头
    - **Roll**  正值 = 头部向其**左**侧倾
    """
    M = np.asarray(transform, np.float64)
    if M.shape not in ((4, 4), (3, 3)):
        raise ValueError(f"变换矩阵形状不支持: {M.shape}")
    R = M[:3, :3]
    # 数值正交化，抑制矩阵里的浮点误差累积到角度上
    u, _, vt = np.linalg.svd(R)
    R = u @ vt
    Rc = _MP_TO_CAM @ R          # 转到本项目的相机系

    right = Rc[:, 0]             # 脸的右方向
    up = Rc[:, 1]                # 脸的上方向
    fwd = Rc[:, 2]               # 脸的注视方向

    # 转头：注视方向在水平面(XZ)内的偏角
    yaw = math.degrees(math.atan2(fwd[0], -fwd[2]))
    # 俯仰：注视方向的竖直分量(Y 向下为正，故取负号使"抬头为正")
    pitch = -math.degrees(math.asin(max(-1.0, min(1.0, fwd[1]))))
    # 侧倾：脸的右方向在像平面内相对水平轴的偏角
    roll = math.degrees(math.atan2(right[1], right[0]))
    # 数值保护：roll 用 right/up 之一即可，越界视为无效
    if not all(math.isfinite(v) for v in (yaw, pitch, roll)):
        raise ValueError("姿态角出现非有限值")
    return yaw, pitch, roll


@dataclass
class PoseConfig:
    ema_alpha: float = 0.35
    use_ema: bool = True
    refine: bool = True


class HeadPoseEstimator:
    """把 2D 人脸关键点映射成头部姿态角。"""

    def __init__(
        self,
        intrinsics=None,
        image_size: tuple[int, int] = (1280, 720),
        cfg: PoseConfig | None = None,
    ):
        self.cfg = cfg or PoseConfig()
        self.set_intrinsics(intrinsics, image_size)
        self._ema = [Ema(self.cfg.ema_alpha) for _ in range(3)]

    def set_intrinsics(self, intrinsics, image_size: tuple[int, int]) -> None:
        """intrinsics: dms.calib.Intrinsics 或 None。"""
        self.image_size = (int(image_size[0]), int(image_size[1]))
        if intrinsics is not None and getattr(intrinsics, "is_valid", False):
            self.K = np.asarray(intrinsics.K, np.float64).copy()
            # Calibration belongs to its original image size; scale pixel intrinsics
            # when processing resized frames from the same camera/FOV.
            cw, ch = intrinsics.image_size
            if cw > 0 and ch > 0:
                self.K = np.diag([self.image_size[0] / cw, self.image_size[1] / ch, 1.0]) @ self.K
            self.dist = np.asarray(intrinsics.dist, np.float64).reshape(-1, 1).copy()
            self.approx_intrinsics = False
        else:
            self.K = default_intrinsics(self.image_size)
            self.dist = np.zeros((5, 1), np.float64)
            self.approx_intrinsics = True

    def estimate_from_face(self, face, image_size: tuple[int, int] | None = None) -> HeadPose | None:
        """优先用 MediaPipe 面部变换矩阵；不可用时退回关键点 solvePnP。

        矩阵路径由 MediaPipe 内部的三维人脸模型求解，对关键点抖动不敏感，
        实测 roll 稳定在个位数/十几度，而 6 点 solvePnP 会跳到 130° 以上
        （那是"脸几乎倒转"的错误解）。因此矩阵优先。
        """
        if face is None:
            return None
        transform = getattr(face, "transform", None)
        if transform is not None:
            try:
                yaw, pitch, roll = euler_from_transform(transform)
            except (ValueError, np.linalg.LinAlgError):
                yaw = pitch = roll = None  # type: ignore[assignment]
            if yaw is not None:
                if abs(yaw) > 95 or abs(pitch) > 95:
                    return HeadPose(yaw, pitch, roll, valid=False, method="mediapipe_transform")
                if self.cfg.use_ema:
                    yaw = self._ema[0].update(yaw)
                    pitch = self._ema[1].update(pitch)
                    roll = self._ema[2].update(roll)
                return HeadPose(
                    yaw=float(yaw),
                    pitch=float(pitch),
                    roll=float(roll),
                    reproj_error=0.0,
                    valid=True,
                    method="mediapipe_transform",
                )
        return self.estimate(getattr(face, "landmarks", None), image_size)

    def estimate(self, landmarks: np.ndarray, image_size: tuple[int, int] | None = None) -> HeadPose | None:
        """landmarks: (N,2) 归一化坐标。返回滤波后的姿态角。"""
        if landmarks is None or len(landmarks) <= max(LANDMARK_IDS):
            return None
        w, h = image_size or self.image_size
        pts2d = np.array([[landmarks[i][0] * w, landmarks[i][1] * h] for i in LANDMARK_IDS], np.float64)

        ok, rvec, tvec = cv2.solvePnP(
            MODEL_POINTS, pts2d, self.K, self.dist, flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not ok:
            return None
        if self.cfg.refine:
            try:
                rvec, tvec = cv2.solvePnPRefineLM(MODEL_POINTS, pts2d, self.K, self.dist, rvec, tvec)
            except cv2.error:
                pass

        R, _ = cv2.Rodrigues(rvec)
        yaw, pitch, roll = rotation_to_euler(R)
        # MODEL_POINTS face toward -Z. Positive OpenCV Y rotation turns that
        # forward vector toward -X (driver's RIGHT), and positive X looks down.
        # Convert to driver-relative yaw-left / pitch-up, matching MediaPipe.
        yaw, pitch = -yaw, -pitch

        # 合理性检查：真实驾驶场景下角度不会超过 ±90°；
        # roll 超过 ±60° 基本是"脸几乎倒转"的退化解（6 点 PnP 的典型失败模式），
        # 实测会给出 130°+ 的荒谬值，此时应判为无效而不是当真。
        if abs(yaw) > 95 or abs(pitch) > 95 or abs(roll) > 60:
            return HeadPose(yaw, pitch, roll, rvec, tvec, valid=False, method="solvepnp")

        proj, _ = cv2.projectPoints(MODEL_POINTS, rvec, tvec, self.K, self.dist)
        err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - pts2d) ** 2, axis=1))))

        if self.cfg.use_ema:
            yaw = self._ema[0].update(yaw)
            pitch = self._ema[1].update(pitch)
            roll = self._ema[2].update(roll)

        return HeadPose(
            yaw=float(yaw),
            pitch=float(pitch),
            roll=float(roll),
            rvec=rvec.reshape(3),
            tvec=tvec.reshape(3),
            reproj_error=err,
            valid=True,
            method="solvepnp",
        )

    def reset(self) -> None:
        for e in self._ema:
            e.reset()

    def draw_axis(self, img: np.ndarray, pose: HeadPose, length: float = 60.0, thickness: int = 2) -> None:
        """在图像上画头部坐标系(红X/绿Y/蓝Z)。"""
        if pose is None or pose.rvec is None or pose.tvec is None:
            return
        try:
            cv2.drawFrameAxes(img, self.K, self.dist, pose.rvec, pose.tvec, length, thickness)
        except cv2.error:
            pass


def head_state_from_angles(
    yaw: float,
    pitch: float,
    roll: float,
    yaw_limit: float = 25.0,
    up_limit: float = 18.0,
    down_limit: float = 22.0,
    roll_limit: float = 20.0,
):
    """把角度映射成离散状态(优先级: 转头 > 俯仰 > 侧倾)。"""
    from ..core.types import HeadState

    if abs(yaw) >= yaw_limit:
        return HeadState.LEFT if yaw > 0 else HeadState.RIGHT
    if pitch >= up_limit:
        return HeadState.UP
    if pitch <= -down_limit:
        return HeadState.DOWN
    if abs(roll) >= roll_limit:
        return HeadState.TILT
    return HeadState.NORMAL


__all__ = [
    "HeadPoseEstimator",
    "PoseConfig",
    "MODEL_POINTS",
    "LANDMARK_IDS",
    "default_intrinsics",
    "rotation_to_euler",
    "head_state_from_angles",
]

"""相机内参标定。

与父项目 ``calibdemo`` 中的实现思路一致(已用合成数据验证过精度)：
棋盘格 -> findChessboardCornersSB -> calibrateCamera -> 重投影误差。

同时提供**头部姿态零位校正**的存储(驾驶员正视前方时的 yaw/pitch/roll 偏移)。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from ..core.logging_setup import get_logger

log = get_logger("calib")

_SUBPIX = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-4)


# --------------------------------------------------------------------------
# 棋盘格
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class BoardSpec:
    cols: int = 9
    rows: int = 6
    square_mm: float = 25.0

    @property
    def pattern_size(self) -> tuple[int, int]:
        return (self.cols, self.rows)

    @property
    def n_corners(self) -> int:
        return self.cols * self.rows

    def object_points(self) -> np.ndarray:
        grid = np.mgrid[0 : self.cols, 0 : self.rows].T.reshape(-1, 2).astype(np.float32)
        pts = np.zeros((self.n_corners, 3), np.float32)
        pts[:, :2] = grid * self.square_mm
        return pts

    def __str__(self) -> str:
        return f"{self.cols}x{self.rows} 内角点 / {self.square_mm:g}mm"


def detect_corners(gray: np.ndarray, spec: BoardSpec) -> tuple[np.ndarray | None, str]:
    """检测棋盘格内角点，返回 (N,1,2) 与所用方法。"""
    flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
    ok, corners = cv2.findChessboardCornersSB(gray, spec.pattern_size, flags)
    if ok and corners is not None:
        return corners.reshape(-1, 1, 2).astype(np.float32), "SB"

    ok, corners = cv2.findChessboardCorners(
        gray, spec.pattern_size, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    )
    if ok and corners is not None:
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), _SUBPIX)
        return corners.astype(np.float32), "classic"
    return None, ""


# --------------------------------------------------------------------------
# 标定结果
# --------------------------------------------------------------------------
@dataclass
class Intrinsics:
    image_size: tuple[int, int]
    K: np.ndarray
    dist: np.ndarray
    rms: float = 0.0
    per_view_rms: list[float] = field(default_factory=list)
    n_views: int = 0
    board: BoardSpec = field(default_factory=BoardSpec)
    created_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    source: str = ""
    _maps: dict = field(default_factory=dict, repr=False, compare=False)

    # ---- 便捷属性 ----
    @property
    def fx(self) -> float:
        return float(self.K[0, 0])

    @property
    def fy(self) -> float:
        return float(self.K[1, 1])

    @property
    def cx(self) -> float:
        return float(self.K[0, 2])

    @property
    def cy(self) -> float:
        return float(self.K[1, 2])

    @property
    def is_valid(self) -> bool:
        return self.K.shape == (3, 3) and self.rms >= 0

    # ---- 去畸变 ----
    def maps(self, alpha: float = 0.0):
        key = round(float(alpha), 3)
        if key not in self._maps:
            new_K = cv2.getOptimalNewCameraMatrix(self.K, self.dist, self.image_size, alpha, self.image_size)[0]
            self._maps[key] = cv2.initUndistortRectifyMap(
                self.K, self.dist, None, new_K, self.image_size, cv2.CV_32FC1
            )
        return self._maps[key]

    def undistort(self, img: np.ndarray, alpha: float = 0.0) -> np.ndarray:
        if img.shape[1::-1] != self.image_size:
            return img  # 尺寸不匹配时不做处理，避免错误拉伸
        m1, m2 = self.maps(alpha)
        return cv2.remap(img, m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    def undistort_points(self, pts: np.ndarray) -> np.ndarray:
        """把畸变图像上的像素点映射到去畸变图像坐标(用于画关键点)。"""
        p = np.asarray(pts, np.float32).reshape(-1, 1, 2)
        out = cv2.undistortPoints(p, self.K, self.dist, P=self.K)
        return out.reshape(-1, 2)

    # ---- 序列化 ----
    def to_dict(self) -> dict:
        return {
            "created_at": self.created_at,
            "source": self.source,
            "image_size": [int(v) for v in self.image_size],
            "camera_matrix": [[float(v) for v in row] for row in self.K],
            "dist_coeffs": [float(v) for v in self.dist.ravel()],
            "rms_reprojection_px": float(self.rms),
            "per_view_rms_px": [float(v) for v in self.per_view_rms],
            "n_views": int(self.n_views),
            "board": {"cols": self.board.cols, "rows": self.board.rows, "square_mm": self.board.square_mm},
        }

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    @classmethod
    def from_dict(cls, d: dict) -> "Intrinsics":
        b = d.get("board", {})
        return cls(
            image_size=tuple(int(v) for v in d["image_size"]),  # type: ignore[arg-type]
            K=np.array(d["camera_matrix"], np.float64),
            dist=np.array(d["dist_coeffs"], np.float64).reshape(-1, 1),
            rms=float(d.get("rms_reprojection_px", 0.0)),
            per_view_rms=[float(v) for v in d.get("per_view_rms_px", [])],
            n_views=int(d.get("n_views", 0)),
            board=BoardSpec(int(b.get("cols", 9)), int(b.get("rows", 6)), float(b.get("square_mm", 25.0))),
            created_at=d.get("created_at", ""),
            source=d.get("source", ""),
        )

    @classmethod
    def load(cls, path: str | Path) -> "Intrinsics":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def calibrate_intrinsics(
    views: list[np.ndarray],
    spec: BoardSpec,
    image_size: tuple[int, int],
    source: str = "",
) -> Intrinsics:
    """用一组角点样本执行内参标定。"""
    if len(views) < 3:
        raise ValueError(f"至少需要 3 张样本，当前 {len(views)} 张")
    objp = spec.object_points()
    objpoints = [objp.copy() for _ in views]
    imgpoints = [np.asarray(c, np.float32).reshape(-1, 1, 2) for c in views]

    flags = 0
    if len(views) < 5:
        flags |= cv2.CALIB_FIX_K3

    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, image_size, None, None, flags=flags)

    per_view: list[float] = []
    for i, (rv, tv) in enumerate(zip(rvecs, tvecs)):
        proj, _ = cv2.projectPoints(objpoints[i], rv, tv, K, dist)
        diff = proj.reshape(-1, 2) - imgpoints[i].reshape(-1, 2)
        per_view.append(float(np.sqrt(np.mean(np.sum(diff**2, axis=1)))))

    log.info("内参标定完成: RMS=%.4fpx, %d 视图", rms, len(views))
    return Intrinsics(
        image_size=(int(image_size[0]), int(image_size[1])),
        K=K,
        dist=dist.reshape(-1, 1),
        rms=float(rms),
        per_view_rms=per_view,
        n_views=len(views),
        board=spec,
        source=source,
    )


# --------------------------------------------------------------------------
# 头部姿态零位校正
# --------------------------------------------------------------------------
@dataclass
class ZeroPose:
    """驾驶员正视前方时的姿态基准(角度偏移)。"""

    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    created_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    samples: int = 0
    coordinate_space: str = "camera"  # 原始相机坐标；旧文件可能来自镜像采集

    def apply(self, yaw: float, pitch: float, roll: float) -> tuple[float, float, float]:
        return (yaw - self.yaw, pitch - self.pitch, roll - self.roll)

    def to_dict(self) -> dict:
        return {
            "yaw": self.yaw,
            "pitch": self.pitch,
            "roll": self.roll,
            "created_at": self.created_at,
            "samples": self.samples,
            "coordinate_space": self.coordinate_space,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ZeroPose":
        return cls(
            yaw=float(d.get("yaw", 0.0)),
            pitch=float(d.get("pitch", 0.0)),
            roll=float(d.get("roll", 0.0)),
            created_at=d.get("created_at", ""),
            samples=int(d.get("samples", 0)),
            coordinate_space=d.get("coordinate_space", "legacy" if d.get("samples", 0) else "camera"),
        )

    def save(self, path: str | Path, *, ear_open: float | None = None) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = self.to_dict()
        if ear_open is not None:
            data["ear_open"] = ear_open
        temporary = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as out:
                temporary = Path(out.name)
                json.dump(data, out, ensure_ascii=False, indent=2)
            temporary.replace(path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "ZeroPose":
        p = Path(path)
        if not p.exists():
            return cls()
        return cls.from_dict(json.loads(p.read_text(encoding="utf-8")))

    @classmethod
    def average(cls, samples: list[tuple[float, float, float]]) -> "ZeroPose":
        if not samples:
            return cls()
        arr = np.asarray(samples, np.float64)
        # 用中位数更稳健，避免个别抖动样本影响基准
        med = np.median(arr, axis=0)
        return cls(yaw=float(med[0]), pitch=float(med[1]), roll=float(med[2]), samples=len(samples))


__all__ = ["BoardSpec", "detect_corners", "Intrinsics", "calibrate_intrinsics", "ZeroPose"]

"""配置管理：YAML 读写 + 强类型 dataclass。

所有可调参数集中在这里，GUI 设置页直接编辑这些对象并保存为 YAML。
"""

from __future__ import annotations

import copy
import dataclasses
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, get_type_hints

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "default.yaml"


# --------------------------------------------------------------------------
# 配置节点
# --------------------------------------------------------------------------
@dataclass
class CameraConfig:
    index: int = 0
    width: int = 1280
    height: int = 720
    fps: int = 30
    backend: str = "auto"            # auto / dshow / msmf
    mirror: bool = True              # 镜像显示更符合直觉


@dataclass
class BoardConfig:
    cols: int = 9                    # 内角点列数
    rows: int = 6                    # 内角点行数
    square_mm: float = 25.0


@dataclass
class CalibConfig:
    file: str = "data/calibration.json"
    board: BoardConfig = field(default_factory=BoardConfig)
    min_views: int = 8
    zero_pose_file: str = "data/zero_pose.json"


@dataclass
class ModelConfig:
    face_landmarker: str = "models/face_landmarker.task"
    hand_landmarker: str = "models/hand_landmarker.task"
    pose_landmarker: str = "models/pose_landmarker_lite.task"
    yolo_weights: str = "models/yolo26n.pt"
    cigarette_weights: str = ""      # 为空表示香烟模型未就绪
    behavior_weights: str = ""       # 478 关键点行为分类模型，为空表示未就绪
    use_behavior: bool = False       # 是否启用关键点行为分类器
    device: str = "auto"             # auto / cpu / cuda
    imgsz: int = 640
    conf: float = 0.35
    iou: float = 0.45
    half: bool = False


@dataclass
class InferenceConfig:
    """各算法独立推理频率(Hz)，避免 YOLO 阻塞采集与界面。"""

    face_hz: float = 30.0
    hand_hz: float = 12.0
    yolo_hz: float = 10.0
    max_queue: int = 4               # 有界队列，满了丢最旧帧


@dataclass
class HeadThresholds:
    yaw_limit: float = 25.0          # 超过视为转头
    pitch_up_limit: float = 18.0
    pitch_down_limit: float = 22.0
    roll_limit: float = 20.0
    duration_s: float = 1.2          # 持续多久算异常
    ema_alpha: float = 0.35          # 时序滤波


@dataclass
class FatigueThresholds:
    ear_closed: float = 0.16         # EAR 低于此值判为闭眼
    ear_open: float = 0.22           # 迟滞上阈值
    blink_max_s: float = 0.4         # 短于此为正常眨眼
    closed_alarm_s: float = 1.5      # 持续闭眼告警
    perclos_window_s: float = 30.0
    perclos_alarm: float = 0.30      # PERCLOS 超过则疲劳
    perclos_min_window_s: float = 10.0
    blink_rate_window_s: float = 60.0


@dataclass
class SmokingThresholds:
    conf: float = 0.35
    hand_mouth_dist: float = 0.12    # 归一化距离(手-嘴)
    duration_s: float = 1.0
    score_smooth: float = 0.4


@dataclass
class PhoneThresholds:
    conf: float = 0.35
    hand_phone_dist: float = 0.15
    ear_phone_dist: float = 0.18
    duration_s: float = 1.0
    view_angle_pitch: float = 15.0   # 低头看手机


@dataclass
class ThresholdConfig:
    head: HeadThresholds = field(default_factory=HeadThresholds)
    fatigue: FatigueThresholds = field(default_factory=FatigueThresholds)
    smoking: SmokingThresholds = field(default_factory=SmokingThresholds)
    phone: PhoneThresholds = field(default_factory=PhoneThresholds)


@dataclass
class RecordingConfig:
    dir: str = "data/recordings"
    fps: float = 20.0
    fourcc: str = "mp4v"
    segment_minutes: int = 10        # 分段录像
    max_days: int = 14               # 保留期限
    max_total_gb: float = 8.0
    enabled: bool = True


@dataclass
class StorageConfig:
    db: str = "data/dms.sqlite3"
    sample_hz: float = 2.0           # 状态采样写库频率
    export_dir: str = "data/exports"


@dataclass
class UIConfig:
    curve_window_s: int = 60         # 默认曲线窗口
    curve_refresh_hz: float = 10.0
    theme: str = "dark"
    show_landmarks: bool = True
    show_boxes: bool = True
    show_axis: bool = True
    show_all_landmarks: bool = True    # 默认画全部 478 个独立小点
    show_decision_points: bool = True  # EAR 点、编号与姿态来源
    show_fps: bool = True              # 画面内显示采集/分析帧率


@dataclass
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    calib: CalibConfig = field(default_factory=CalibConfig)
    models: ModelConfig = field(default_factory=ModelConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    thresholds: ThresholdConfig = field(default_factory=ThresholdConfig)
    recording: RecordingConfig = field(default_factory=RecordingConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    ui: UIConfig = field(default_factory=UIConfig)
    log_dir: str = "data/logs"
    log_level: str = "INFO"


# --------------------------------------------------------------------------
# dict <-> dataclass
# --------------------------------------------------------------------------
def _from_dict(cls, data: dict):
    """按类型注解递归构造 dataclass，未出现的字段保持默认值。"""
    hints = get_type_hints(cls)
    kwargs = {}
    for f in fields(cls):
        if f.name not in data:
            continue
        val = data[f.name]
        t = hints.get(f.name)
        if is_dataclass(t) and isinstance(val, dict):
            kwargs[f.name] = _from_dict(t, val)
        else:
            kwargs[f.name] = val
    return cls(**kwargs)


def to_dict(obj) -> dict:
    if is_dataclass(obj):
        return {f.name: to_dict(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, Path):
        return str(obj)
    return copy.deepcopy(obj)


def load_config(path: str | Path | None = None) -> AppConfig:
    """读取 YAML 配置；缺失字段用默认值补齐。"""
    path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not path.exists():
        return AppConfig()
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return _from_dict(AppConfig, raw)


def save_config(cfg: AppConfig, path: str | Path | None = None) -> Path:
    path = Path(path) if path else DEFAULT_CONFIG_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(to_dict(cfg), allow_unicode=True, sort_keys=False, default_flow_style=False),
        encoding="utf-8",
    )
    return path


def resolve_path(p: str | Path) -> Path:
    """相对路径按项目根目录解析。"""
    p = Path(p)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def ensure_dirs(cfg: AppConfig) -> None:
    for d in (
        cfg.recording.dir,
        cfg.storage.export_dir,
        cfg.log_dir,
        Path(cfg.storage.db).parent,
        Path(cfg.calib.file).parent,
    ):
        resolve_path(d).mkdir(parents=True, exist_ok=True)


__all__ = [
    "AppConfig",
    "CameraConfig",
    "CalibConfig",
    "BoardConfig",
    "ModelConfig",
    "InferenceConfig",
    "ThresholdConfig",
    "RecordingConfig",
    "StorageConfig",
    "UIConfig",
    "load_config",
    "save_config",
    "to_dict",
    "resolve_path",
    "ensure_dirs",
    "PROJECT_ROOT",
    "DEFAULT_CONFIG_PATH",
]

"""目标检测(YOLO)：手机(COCO 预训练)与香烟(自定义权重)。

设计要点
--------
- 手机：COCO 的 ``cell phone`` 类别，直接用预训练权重，无需训练。
- 香烟：COCO **没有**香烟类别，必须用自定义权重。权重缺失时模块状态为
  ``NOT_READY``，**绝不返回伪造检测结果**，GUI 会明确提示"未就绪"。
- 设备：auto / cpu / cuda，auto 时优先 CUDA，不可用则回落 CPU 并记录日志。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from ..core.logging_setup import get_logger
from ..core.types import Box, ModuleStatus, ObjectDetections

log = get_logger("perception.objects")

PHONE_LABELS = {"cell phone", "phone"}
CIGARETTE_LABELS = {"cigarette", "cig", "smoke", "smoking"}


def resolve_device(device: str = "auto") -> str:
    """把 auto 解析成实际设备。"""
    d = (device or "auto").lower()
    if d in ("cpu", "cuda", "cuda:0"):
        if d.startswith("cuda"):
            try:
                import torch

                if not torch.cuda.is_available():
                    log.warning("请求 CUDA 但当前 PyTorch 不支持，回落到 CPU")
                    return "cpu"
            except Exception:  # noqa: BLE001
                return "cpu"
        return d
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda:0"
    except Exception:  # noqa: BLE001
        pass
    return "cpu"


def gpu_info() -> dict:
    """返回 GPU 可用性信息，供界面显示。"""
    info = {"cuda_available": False, "device_name": "", "torch": "", "cuda_version": ""}
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_version"] = str(torch.version.cuda or "")
        info["cuda_available"] = bool(torch.cuda.is_available())
        if info["cuda_available"]:
            info["device_name"] = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        pass
    return info


@dataclass
class DetectorSpec:
    """一个检测器的配置。"""

    name: str
    weights: str
    labels: set[str]
    imgsz: int = 640
    conf: float = 0.35
    iou: float = 0.45
    required: bool = True  # 权重缺失时是否视为"未就绪"
    half: bool = False  # 仅 CUDA 生效：FP16 推理，约快 1.5~2x


class YoloDetector:
    """单个 YOLO 检测器封装。"""

    def __init__(self, spec: DetectorSpec, device: str = "auto", warmup: bool = True):
        self.spec = spec
        self.device = resolve_device(device)
        # FP16 只在 CUDA 上有意义，CPU 上会直接报错或极慢
        self.half = bool(spec.half) and self.device.startswith("cuda")
        self.status = ModuleStatus.NOT_READY
        self.status_text = "未加载"
        self._model = None
        self._names: dict[int, str] = {}
        self._load()
        if warmup and self.ready:
            self._warmup()

    def _warmup(self) -> None:
        """预热：YOLO 首次推理会做算子选择/编译，CPU 上可能耗时数秒。

        在加载阶段用一张空白图跑一次，避免监测开始时第一帧卡住界面。
        """
        try:
            t0 = time.perf_counter()
            dummy = np.zeros((480, 640, 3), np.uint8)
            self._model.predict(
                dummy,
                imgsz=self.spec.imgsz,
                conf=self.spec.conf,
                device=self.device,
                verbose=False,
                half=self.half,
            )
            log.info("[%s] 预热完成 (%.1fs)", self.spec.name, time.perf_counter() - t0)
        except Exception as exc:  # noqa: BLE001
            self.status = ModuleStatus.ERROR
            self.status_text = f"预热失败: {exc}"
            log.warning("[%s] 预热失败: %s", self.spec.name, exc)

    def _load(self) -> None:
        path = Path(self.spec.weights) if self.spec.weights else None
        if path is None or not path.exists():
            self.status = ModuleStatus.NOT_READY
            self.status_text = "权重文件缺失" if self.spec.required else "未配置"
            log.warning("[%s] 权重不存在: %s", self.spec.name, self.spec.weights)
            return
        try:
            from ultralytics import YOLO

            t0 = time.perf_counter()
            self._model = YOLO(str(path))
            self._names = dict(getattr(self._model, "names", {}) or {})
            self.status = ModuleStatus.OK
            self.status_text = f"已加载 ({time.perf_counter() - t0:.1f}s)"
            log.info(
                "[%s] 模型已加载: %s (device=%s)",
                self.spec.name,
                path.name,
                self.device,
            )
        except Exception as exc:  # noqa: BLE001
            self._model = None
            self.status = ModuleStatus.ERROR
            self.status_text = f"加载失败: {exc}"
            log.error("[%s] 加载失败: %s", self.spec.name, exc)

    @property
    def ready(self) -> bool:
        # 模型仍在时允许下一次重试；最近一次推理的健康状态由 status 表达。
        return self._model is not None

    @property
    def class_names(self) -> list[str]:
        return [str(v) for v in self._names.values()]

    def detect(self, bgr: np.ndarray, ts: float = 0.0) -> ObjectDetections:
        if not self.ready:
            return ObjectDetections(
                ts=ts,
                statuses={self.spec.name: self.status},
                errors={self.spec.name: self.status_text},
            )
        t0 = time.perf_counter()
        try:
            res = self._model.predict(
                bgr,
                imgsz=self.spec.imgsz,
                conf=self.spec.conf,
                iou=self.spec.iou,
                device=self.device,
                verbose=False,
                half=self.half,
            )
            boxes: list[Box] = []
            if res:
                r = res[0]
                names = getattr(r, "names", None) or self._names
                for b in r.boxes:
                    cls_id = int(b.cls.item()) if hasattr(b.cls, "item") else int(b.cls)
                    label = str(names.get(cls_id, cls_id))
                    if label not in self.spec.labels:
                        continue
                    xy = b.xyxy[0].tolist()
                    boxes.append(
                        Box(
                            x1=float(xy[0]),
                            y1=float(xy[1]),
                            x2=float(xy[2]),
                            y2=float(xy[3]),
                            score=float(b.conf.item()),
                            cls_id=cls_id,
                            label=label,
                        )
                    )
        except Exception as exc:  # noqa: BLE001
            message = f"推理失败: {exc}"
            if self.status is not ModuleStatus.ERROR or self.status_text != message:
                log.error("[%s] %s", self.spec.name, message)
            self.status, self.status_text = ModuleStatus.ERROR, message
            return ObjectDetections(
                latency_ms=(time.perf_counter() - t0) * 1000,
                ts=ts,
                statuses={self.spec.name: ModuleStatus.ERROR},
                errors={self.spec.name: message},
            )
        self.status, self.status_text = ModuleStatus.OK, "运行正常"
        return ObjectDetections(
            boxes=boxes,
            latency_ms=(time.perf_counter() - t0) * 1000,
            ts=ts,
            statuses={self.spec.name: ModuleStatus.OK},
        )


class ObjectAnalyzer:
    """手机 + 香烟两个检测器的组合。

    香烟检测器权重缺失时 ``cigarette_ready=False``，行为层会据此把吸烟状态
    固定为"未就绪"，不产生任何虚假判定。
    """

    def __init__(
        self,
        yolo_weights: str = "models/yolo26n.pt",
        cigarette_weights: str = "",
        device: str = "auto",
        imgsz: int = 640,
        conf: float = 0.35,
        iou: float = 0.45,
        lazy_cigarette: bool = True,
        half: bool = False,
    ):
        self.phone = YoloDetector(
            DetectorSpec(
                "phone", yolo_weights, PHONE_LABELS, imgsz, conf, iou, half=half
            ),
            device,
        )
        self._cig_weights = cigarette_weights
        self._cig_spec = DetectorSpec(
            "cigarette",
            cigarette_weights,
            CIGARETTE_LABELS,
            imgsz,
            conf,
            iou,
            half=half,
        )
        self._device = device
        self._cig: YoloDetector | None = None
        if cigarette_weights and not lazy_cigarette:
            self._cig = YoloDetector(self._cig_spec, device)

    @property
    def active_device(self) -> str:
        """实际生效的设备(不是请求值)，用于界面如实显示。"""
        return self.phone.device

    @property
    def half_active(self) -> bool:
        return self.phone.half

    # ---- 状态 ----
    @property
    def phone_ready(self) -> bool:
        return self.phone.ready

    @property
    def cigarette_ready(self) -> bool:
        if not self._cig_weights:
            return False
        if self._cig is None:
            self._cig = YoloDetector(self._cig_spec, self._device)
        return self._cig.ready

    @property
    def cigarette_status(self) -> tuple[ModuleStatus, str]:
        if not self._cig_weights:
            return ModuleStatus.NOT_READY, "未配置香烟模型权重"
        if self._cig is None:
            self._cig = YoloDetector(self._cig_spec, self._device)
        return self._cig.status, self._cig.status_text

    def reload_cigarette(self, weights: str) -> None:
        self._cig_weights = weights
        self._cig_spec = replace(self._cig_spec, weights=weights)
        self._cig = YoloDetector(self._cig_spec, self._device)

    # ---- 推理 ----
    def detect_phone(self, bgr: np.ndarray, ts: float = 0.0) -> ObjectDetections:
        return self.phone.detect(bgr, ts)

    def detect_cigarette(self, bgr: np.ndarray, ts: float = 0.0) -> ObjectDetections:
        if not self.cigarette_ready:
            status, message = self.cigarette_status
            return ObjectDetections(
                ts=ts, statuses={"cigarette": status}, errors={"cigarette": message}
            )
        assert self._cig is not None
        return self._cig.detect(bgr, ts)

    def detect_all(self, bgr: np.ndarray, ts: float = 0.0) -> ObjectDetections:
        """手机 + 香烟合并(香烟未就绪时只返回手机结果)。"""
        out = self.detect_phone(bgr, ts)
        cig = self.detect_cigarette(bgr, ts)
        out.boxes.extend(cig.boxes)
        out.latency_ms += cig.latency_ms
        out.statuses.update(cig.statuses)
        out.errors.update(cig.errors)
        return out

    def device_summary(self) -> str:
        return f"手机:{self.phone.status_text} / 香烟:{self.cigarette_status[1]}"


__all__ = [
    "YoloDetector",
    "ObjectAnalyzer",
    "DetectorSpec",
    "resolve_device",
    "gpu_info",
    "PHONE_LABELS",
    "CIGARETTE_LABELS",
]

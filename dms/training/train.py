"""香烟检测模型训练：基于预训练权重做迁移学习。

设备策略
--------
``device="auto"`` 时优先用 CUDA；不可用则回落 CPU 并**明确提示**，
不会假装在用 GPU。训练结束会打印实际使用的设备与显存峰值。

4GB 显存(如 RTX 3050 Ti Laptop)的推荐参数：``--batch 8 --imgsz 640 --amp``，
若 OOM 就降到 ``--batch 4``。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

from ..core.logging_setup import get_logger
from .env import prepare_ultralytics_env

log = get_logger("training.train")

ROOT = Path(__file__).resolve().parent.parent.parent


@dataclass
class TrainConfig:
    data: str = "data/dataset/data.yaml"
    model: str = "models/yolo26n.pt"   # 预训练权重(迁移学习起点)
    epochs: int = 80
    imgsz: int = 640
    batch: int = 8
    device: str = "auto"
    workers: int = 4
    patience: int = 20                 # 早停
    lr0: float = 0.01
    amp: bool = True
    project: str = "data/runs"
    name: str = "cigarette"
    seed: int = 42
    resume: bool = False
    cache: bool = False


def resolve_train_device(device: str = "auto") -> tuple[str, str]:
    """返回 (torch 设备字符串, 人类可读说明)。"""
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        return "cpu", f"torch 不可用({exc})，使用 CPU"
    if device in ("cpu",):
        return "cpu", "按配置使用 CPU"
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        return "0", f"CUDA 可用: {name} ({mem:.1f}GB), torch {torch.__version__}"
    if device.startswith("cuda"):
        return "cpu", f"配置要求 {device}，但当前 torch({torch.__version__}) 不支持 CUDA，回落 CPU"
    return "cpu", f"未检测到可用 CUDA(torch {torch.__version__} 为 CPU 版)，使用 CPU"


def train(cfg: TrainConfig | None = None, on_epoch=None) -> dict:
    """执行训练，返回结果摘要。"""
    cfg = cfg or TrainConfig()
    dev, dev_note = resolve_train_device(cfg.device)
    log.info("训练设备: %s — %s", dev, dev_note)

    # 必须在 import ultralytics 之前设置配置目录与字体：
    # 否则它会尝试写入 %APPDATA%\Ultralytics（Low 完整性下无权限）而直接失败。
    prepare_ultralytics_env()

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("未安装 ultralytics，无法训练。请先 pip install ultralytics") from exc

    data_path = Path(cfg.data)
    if not data_path.exists():
        raise FileNotFoundError(f"数据集配置不存在: {data_path}")

    model = YOLO(cfg.model)
    t0 = time.time()

    # 用 add_callback() 而不是把 dict 传给 model.train()：
    # 后者在部分版本不会真正注册，导致进度永远停在 0。
    if on_epoch is not None:
        def _cb(trainer):
            try:
                on_epoch(int(getattr(trainer, "epoch", 0)) + 1, int(getattr(trainer, "epochs", cfg.epochs)))
            except Exception:  # noqa: BLE001
                pass

        model.add_callback("on_train_epoch_end", _cb)

    # project 用绝对路径：相对路径会被 ultralytics 改写成 runs/detect/<相对路径>，
    # 导致权重落在意想不到的位置。
    project_dir = Path(cfg.project)
    if not project_dir.is_absolute():
        project_dir = (ROOT / project_dir).resolve()

    results = model.train(
        data=str(data_path),
        epochs=cfg.epochs,
        imgsz=cfg.imgsz,
        batch=cfg.batch,
        device=dev,
        workers=cfg.workers,
        patience=cfg.patience,
        lr0=cfg.lr0,
        amp=bool(cfg.amp) and dev != "cpu",
        project=str(project_dir),
        name=cfg.name,
        seed=cfg.seed,
        resume=cfg.resume,
        cache=cfg.cache,
        exist_ok=True,
        verbose=True,
    )

    elapsed = time.time() - t0
    save_dir = Path(getattr(model.trainer, "save_dir", Path(cfg.project) / cfg.name))
    best = save_dir / "weights" / "best.pt"
    last = save_dir / "weights" / "last.pt"

    summary = {
        "device": dev,
        "device_note": dev_note,
        "elapsed_s": round(elapsed, 1),
        "save_dir": str(save_dir),
        "best_weights": str(best) if best.exists() else "",
        "last_weights": str(last) if last.exists() else "",
        "epochs": cfg.epochs,
        "imgsz": cfg.imgsz,
        "batch": cfg.batch,
    }
    try:
        import torch

        if torch.cuda.is_available():
            summary["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    except Exception:  # noqa: BLE001
        pass

    # 保存训练摘要，便于之后写报告
    try:
        (save_dir / "dms_train_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except OSError:
        pass

    log.info("训练完成，用时 %.0fs，最佳权重: %s", elapsed, best)
    return summary


__all__ = ["TrainConfig", "train", "resolve_train_device"]

"""模型验证与评估：Precision / Recall / F1 / mAP、逐类指标、混淆矩阵、速度。

评估结果写入 JSON，供 README 的测试报告引用；**所有数字都来自真实推理**，
没有数据集时明确报错，不会编造指标。
"""

from __future__ import annotations

import json
from pathlib import Path

from ..core.logging_setup import get_logger

log = get_logger("training.evaluate")


def evaluate(weights: str, data: str, split: str = "val", imgsz: int = 640,
             conf: float = 0.001, iou: float = 0.6, device: str = "auto",
             out_json: str | None = None) -> dict:
    """在指定 split 上评估，返回指标字典。"""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("未安装 ultralytics") from exc

    from .train import resolve_train_device

    dev, note = resolve_train_device(device)
    w = Path(weights)
    if not w.exists():
        raise FileNotFoundError(f"权重不存在: {w}")
    if not Path(data).exists():
        raise FileNotFoundError(f"数据集配置不存在: {data}")

    model = YOLO(str(w))
    metrics = model.val(data=data, split=split, imgsz=imgsz, conf=conf, iou=iou, device=dev, verbose=False)

    box = getattr(metrics, "box", None)
    out: dict = {
        "weights": str(w),
        "data": str(data),
        "split": split,
        "device": dev,
        "device_note": note,
        "imgsz": imgsz,
    }
    if box is not None:
        p = float(getattr(box, "mp", 0.0))
        r = float(getattr(box, "mr", 0.0))
        out.update({
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(2 * p * r / (p + r), 4) if (p + r) > 0 else 0.0,
            "map50": round(float(getattr(box, "map50", 0.0)), 4),
            "map50_95": round(float(getattr(box, "map", 0.0)), 4),
        })
        # 逐类
        try:
            names = getattr(metrics, "names", {}) or {}
            per_class = {}
            ap = getattr(metrics, "box", None)
            maps = getattr(metrics, "maps", None)
            if maps is not None:
                arr = maps.tolist() if hasattr(maps, "tolist") else list(maps)
                for i, m in enumerate(arr):
                    per_class[str(names.get(i, i))] = round(float(m), 4)
            out["per_class_map50_95"] = per_class
        except Exception:  # noqa: BLE001
            pass
    # 速度
    try:
        speed = getattr(metrics, "speed", {}) or {}
        out["speed_ms"] = {k: round(float(v), 2) for k, v in speed.items()}
    except Exception:  # noqa: BLE001
        pass

    log.info("评估结果: P=%.4f R=%.4f F1=%.4f mAP50=%.4f mAP50-95=%.4f",
             out.get("precision", 0), out.get("recall", 0), out.get("f1", 0),
             out.get("map50", 0), out.get("map50_95", 0))

    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        log.info("评估结果已写入 %s", out_json)
    return out


def compare_weights(candidates: list[tuple[str, str]], data: str, out_json: str | None = None) -> list[dict]:
    """对比多个权重的指标(例如训练前后、不同 epoch)。"""
    rows = []
    for name, w in candidates:
        try:
            r = evaluate(w, data, out_json=None)
            r["name"] = name
            rows.append(r)
        except Exception as exc:  # noqa: BLE001
            rows.append({"name": name, "weights": w, "error": str(exc)})
    if out_json:
        Path(out_json).write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return rows


__all__ = ["evaluate", "compare_weights"]

"""训练数据采集：用摄像头录制用于训练香烟检测的视频。

采集建议(写在文档里也写在这里，因为直接影响模型质量)：
- 每个视频只做一个动作(吸烟 / 喝水 / 拿笔 / 吃东西 / 摸脸 / 空手)
- 每个动作 20~40 秒，改变距离、角度、光照
- **负样本同样重要**：喝水、拿笔、吃东西、摸脸必须各录几段，
  否则模型会把"手靠近嘴"直接学成香烟
- 背景要多样(不同衣服、车内/室内)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from ..core.logging_setup import get_logger
from ..capture.source import CameraSource

log = get_logger("training.collect")

NEGATIVE_ACTIONS = ["喝水", "拿笔", "吃东西", "摸脸", "打电话", "空手"]
POSITIVE_ACTIONS = ["吸烟"]


@dataclass
class CollectConfig:
    out_dir: str = "data/train_videos"
    duration_s: float = 30.0
    fps: float = 25.0
    width: int = 1280
    height: int = 720
    fourcc: str = "mp4v"


def collect_video(
    action: str,
    cfg: CollectConfig | None = None,
    camera_index: int = 0,
    show_preview: bool = True,
) -> Path:
    """录制一段训练视频。按 q/ESC 提前结束，否则录满 duration_s。"""
    cfg = cfg or CollectConfig()
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    safe_action = "".join(c if c.isalnum() else "_" for c in action) or "clip"
    name = f"{safe_action}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
    path = out / name

    cam = CameraSource(camera_index, cfg.width, cfg.height, int(cfg.fps), "auto")
    if getattr(cam, "_cap", None) is None:
        raise RuntimeError("无法打开摄像头，请检查是否被占用")

    w, h = cam.size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*cfg.fourcc), cfg.fps, (w, h))
    if not writer.isOpened():
        cam.close()
        raise RuntimeError(f"无法创建视频文件: {path}")

    log.info("开始录制 '%s' -> %s (最多 %.0fs)", action, path.name, cfg.duration_s)
    t0 = time.time()
    frames = 0
    try:
        while time.time() - t0 < cfg.duration_s:
            f = cam.read()
            if f is None:
                continue
            writer.write(f.image)
            frames += 1
            if show_preview:
                disp = f.image.copy()
                left = cfg.duration_s - (time.time() - t0)
                cv2.putText(disp, f"{action}  {left:4.1f}s  frames {frames}",
                            (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.putText(disp, "q/ESC 结束", (16, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
                cv2.imshow("collect", disp)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
    finally:
        writer.release()
        cam.close()
        if show_preview:
            cv2.destroyWindow("collect")
    log.info("录制完成: %s (%d 帧, %.1fs)", path.name, frames, time.time() - t0)
    return path


def collect_guided(cfg: CollectConfig | None = None, camera_index: int = 0) -> list[Path]:
    """交互式引导采集：依次录正样本与各类负样本。"""
    cfg = cfg or CollectConfig()
    paths: list[Path] = []
    print("\n=== 训练视频采集 ===")
    print("先录正样本(吸烟)，再录负样本(喝水/拿笔/吃东西/摸脸)，负样本同样重要。\n")
    for action in POSITIVE_ACTIONS + NEGATIVE_ACTIONS:
        input(f"按回车开始录制「{action}」({cfg.duration_s:.0f}s)，可直接关闭窗口跳过…")
        try:
            paths.append(collect_video(action, cfg, camera_index))
        except Exception as exc:  # noqa: BLE001
            print(f"  跳过 {action}: {exc}")
    print(f"\n共录制 {len(paths)} 段视频，保存在 {cfg.out_dir}")
    return paths


__all__ = ["CollectConfig", "collect_video", "collect_guided", "POSITIVE_ACTIONS", "NEGATIVE_ACTIONS"]

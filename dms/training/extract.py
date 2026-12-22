"""视频自动抽帧：按间隔/目标数量抽帧，带清晰度过滤与相似帧去重。

抽帧质量直接决定训练效果，因此：
- **模糊过滤**：Laplacian 方差过低(运动模糊/失焦)的帧直接丢弃
- **相似去重**：与上一张保留帧的直方图相似度过高则跳过，避免大量重复样本
- **命名规范**：``<source>_f000123_t12.345.jpg``，时间戳写进文件名，
  供划分模块做防泄漏分组
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..core.io_utils import imwrite
from ..core.logging_setup import get_logger

log = get_logger("training.extract")


@dataclass
class ExtractConfig:
    every_n: int = 10              # 每 N 帧取一张
    max_frames: int = 600          # 最多保留多少张
    blur_threshold: float = 60.0   # Laplacian 方差下限，低于则丢弃
    dedup_bits: int = 3            # dHash 汉明距离 <= 此值视为重复帧
    max_side: int = 1280           # 长边超过则缩放(减小数据集体积)
    jpeg_quality: int = 92


@dataclass
class ExtractResult:
    saved: int = 0
    skipped_blur: int = 0
    skipped_dup: int = 0
    total_frames: int = 0
    out_dir: str = ""


def dhash(gray: np.ndarray, size: int = 8) -> int:
    """差值感知哈希(64bit)。对亮度整体变化不敏感，对结构变化敏感。

    相比全局直方图，它能区分"人动了一点"和"完全没动"，
    这对固定机位拍摄的吸烟动作很关键。
    """
    small = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    bits = 0
    for v in diff.flatten():
        bits = (bits << 1) | int(v)
    return bits


def hamming(a: int, b: int) -> int:
    return int(bin(a ^ b).count("1"))


def extract_frames(
    video: str | Path,
    out_dir: str | Path,
    cfg: ExtractConfig | None = None,
    source_name: str | None = None,
) -> ExtractResult:
    """从视频抽帧，写入 ``out_dir``(平铺，供 dataset.split_dataset 划分)。"""
    cfg = cfg or ExtractConfig()
    video = Path(video)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    src = source_name or video.stem

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"无法打开视频: {video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    res = ExtractResult(out_dir=str(out))
    prev_hash: int | None = None
    idx = 0
    kept = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res.total_frames += 1
        if idx % max(1, cfg.every_n) != 0:
            idx += 1
            continue
        idx += 1
        if kept >= cfg.max_frames:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # 模糊过滤
        if cv2.Laplacian(gray, cv2.CV_64F).var() < cfg.blur_threshold:
            res.skipped_blur += 1
            continue
        # 感知哈希去重
        h = dhash(gray)
        if prev_hash is not None and hamming(prev_hash, h) <= cfg.dedup_bits:
            res.skipped_dup += 1
            continue

        # 缩放
        h, w = frame.shape[:2]
        if max(h, w) > cfg.max_side:
            s = cfg.max_side / max(h, w)
            frame = cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)

        ts = idx / fps
        name = f"{src}_f{idx:06d}_t{ts:08.3f}.jpg"
        path = out / name
        # 用 Unicode 安全的写入(项目路径含中文，cv2.imwrite 会失败)
        imwrite(path, frame, [int(cv2.IMWRITE_JPEG_QUALITY), cfg.jpeg_quality])
        prev_gray = frame
        kept += 1
        res.saved += 1

    cap.release()
    log.info(
        "抽帧完成 %s: 保存 %d 张 (模糊跳过 %d, 重复跳过 %d, 总帧 %d)",
        src, res.saved, res.skipped_blur, res.skipped_dup, res.total_frames,
    )
    return res


def extract_many(
    videos: list[str | Path],
    out_dir: str | Path,
    cfg: ExtractConfig | None = None,
) -> dict:
    """批量抽帧并写 manifest(记录每张图来自哪个视频)。"""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, str] = {}
    results = []
    for v in videos:
        r = extract_frames(v, out, cfg, source_name=Path(v).stem)
        results.append({"video": str(v), "saved": r.saved,
                        "skipped_blur": r.skipped_blur, "skipped_dup": r.skipped_dup})
        for f in out.glob(f"{Path(v).stem}_f*.jpg"):
            manifest[f.name] = Path(v).stem
    (out / "manifest.json").write_text(
        json.dumps({"sources": manifest, "runs": results}, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return {"results": results, "saved": sum(r["saved"] for r in results)}


__all__ = ["ExtractConfig", "ExtractResult", "extract_frames", "extract_many"]

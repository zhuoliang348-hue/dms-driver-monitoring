"""YOLO 数据集构建、格式校验与防泄漏划分。

核心问题：从视频抽出的相邻帧几乎一样。若随机划分，训练集和验证集里会
出现"同一时刻的近乎相同画面"，验证指标虚高(数据泄漏)。

因此划分策略：
1. **优先按源视频分组**：同一段视频的所有帧只进同一个 split。
2. 只有一个源视频时，按**时间顺序分块**划分，并在分块边界留出
   ``guard_gap`` 秒的隔离带(直接丢弃)，确保训练/验证之间没有相邻帧。
"""

from __future__ import annotations

import hashlib
import json
import random
import shutil
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from ..core.logging_setup import get_logger

log = get_logger("training.dataset")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class Sample:
    image: Path
    label: Path
    source: str
    ts: float = 0.0
    n_boxes: int = 0
    classes: set[int] = field(default_factory=set)


@dataclass
class ValidationIssue:
    level: str        # error / warn
    message: str
    path: str = ""


@dataclass
class DatasetStats:
    images: int = 0
    labels: int = 0
    boxes: int = 0
    per_class: dict[int, int] = field(default_factory=dict)
    sources: int = 0
    train: int = 0
    val: int = 0
    test: int = 0
    dropped: int = 0


# --------------------------------------------------------------------------
# 1. 构建数据集目录
# --------------------------------------------------------------------------
def init_dataset(root: str | Path, classes: list[str]) -> Path:
    """创建 YOLO 目录结构 + data.yaml。"""
    root = Path(root)
    for sub in ("images/train", "images/val", "images/test", "labels/train", "labels/val", "labels/test"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    data = {
        "path": str(root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {i: n for i, n in enumerate(classes)},
        "nc": len(classes),
    }
    (root / "data.yaml").write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    log.info("数据集目录已创建: %s (类别: %s)", root, classes)
    return root / "data.yaml"


def load_classes(root: str | Path) -> list[str]:
    p = Path(root) / "data.yaml"
    if not p.exists():
        return []
    d = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    names = d.get("names") or {}
    if isinstance(names, dict):
        return [names[k] for k in sorted(names, key=lambda x: int(x))]
    return list(names)


# --------------------------------------------------------------------------
# 2. 扫描与校验
# --------------------------------------------------------------------------
def scan_dataset(root: str | Path, source_map: dict[str, str] | None = None) -> tuple[list[Sample], list[ValidationIssue]]:
    """扫描所有 split 的图片/标签对，返回样本与问题列表。

    ``source_map``: 图片名 -> 源视频标识(由抽帧模块生成的 manifest 提供)。
    """
    root = Path(root)
    samples: list[Sample] = []
    issues: list[ValidationIssue] = []
    manifest = _load_manifest(root)
    if source_map:
        manifest.update(source_map)

    for split in ("train", "val", "test"):
        img_dir = root / "images" / split
        lbl_dir = root / "labels" / split
        if not img_dir.exists():
            continue
        for img in sorted(img_dir.iterdir()):
            if img.suffix.lower() not in IMAGE_EXTS:
                continue
            lbl = lbl_dir / f"{img.stem}.txt"
            src = manifest.get(img.name, img.stem.split("_f")[0] or "unknown")
            ts = _ts_from_name(img.stem)
            if not lbl.exists():
                issues.append(ValidationIssue("error", "缺少标签文件", str(img)))
                samples.append(Sample(img, lbl, src, ts, 0))
                continue
            boxes, cls, errs = _parse_label(lbl)
            for e in errs:
                issues.append(ValidationIssue("error", e, str(lbl)))
            if boxes == 0:
                issues.append(ValidationIssue("warn", "标签为空(负样本)", str(lbl)))
            samples.append(Sample(img, lbl, src, ts, boxes, set(cls)))
    return samples, issues


def _load_manifest(root: Path) -> dict[str, str]:
    p = root / "manifest.json"
    if p.exists():
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(d, dict):
                return {str(k): str(v) for k, v in d.get("sources", d).items()}
        except Exception:  # noqa: BLE001
            pass
    return {}


def _ts_from_name(stem: str) -> float:
    """从文件名 ..._t000012.345 里解析时间戳。"""
    if "_t" in stem:
        try:
            return float(stem.rsplit("_t", 1)[1])
        except ValueError:
            return 0.0
    return 0.0


def _parse_label(path: Path) -> tuple[int, list[int], list[str]]:
    """解析 YOLO 标签，返回 (框数, 类别列表, 错误列表)。"""
    errs: list[str] = []
    cls: list[int] = []
    n = 0
    try:
        text = path.read_text(encoding="utf-8").strip()
    except Exception as exc:  # noqa: BLE001
        return 0, [], [f"读取失败: {exc}"]
    if not text:
        return 0, [], []
    for i, line in enumerate(text.splitlines(), 1):
        parts = line.split()
        if len(parts) != 5:
            errs.append(f"第 {i} 行字段数应为 5，实际 {len(parts)}")
            continue
        try:
            c = int(float(parts[0]))
            cx, cy, w, h = (float(v) for v in parts[1:])
        except ValueError:
            errs.append(f"第 {i} 行不是数字")
            continue
        if c < 0:
            errs.append(f"第 {i} 行类别为负")
            continue
        if not all(0.0 <= v <= 1.0 for v in (cx, cy, w, h)):
            errs.append(f"第 {i} 行坐标越界(应在 0~1)")
            continue
        if w <= 0 or h <= 0:
            errs.append(f"第 {i} 行宽/高必须为正")
            continue
        n += 1
        cls.append(c)
    return n, cls, errs


def validate_dataset(root: str | Path, nc: int | None = None) -> tuple[bool, list[ValidationIssue], DatasetStats]:
    """完整校验：目录、标签格式、类别范围、重复图片。"""
    root = Path(root)
    issues: list[ValidationIssue] = []
    classes = load_classes(root)
    if not classes:
        issues.append(ValidationIssue("error", "缺少 data.yaml 或 names 为空"))
    nc = nc or len(classes)

    samples, scan_issues = scan_dataset(root)
    issues.extend(scan_issues)

    stats = DatasetStats(images=len(samples))
    hashes: dict[str, str] = {}
    for s in samples:
        stats.labels += 1 if s.label.exists() else 0
        stats.boxes += s.n_boxes
        for c in s.classes:
            if c >= nc:
                issues.append(ValidationIssue("error", f"类别 id {c} 超出范围 (nc={nc})", str(s.label)))
            stats.per_class[c] = stats.per_class.get(c, 0) + 1
        # 重复图片检测
        try:
            h = hashlib.md5(s.image.read_bytes()).hexdigest()
            if h in hashes:
                issues.append(ValidationIssue("warn", f"重复图片(与 {Path(hashes[h]).name} 相同)", str(s.image)))
            else:
                hashes[h] = str(s.image)
        except OSError:
            issues.append(ValidationIssue("error", "图片无法读取", str(s.image)))

    stats.sources = len({s.source for s in samples})
    for split in ("train", "val", "test"):
        cnt = len(list((root / "images" / split).glob("*"))) if (root / "images" / split).exists() else 0
        setattr(stats, split, cnt)

    if stats.train == 0:
        issues.append(ValidationIssue("error", "训练集为空"))
    if stats.val == 0:
        issues.append(ValidationIssue("error", "验证集为空"))
    if stats.images and stats.boxes == 0:
        issues.append(ValidationIssue("error", "数据集中没有任何标注框"))

    ok = not any(i.level == "error" for i in issues)
    return ok, issues, stats


# --------------------------------------------------------------------------
# 3. 防泄漏划分
# --------------------------------------------------------------------------
def split_dataset(
    src_images: str | Path,
    src_labels: str | Path,
    out_root: str | Path,
    classes: list[str],
    ratios: tuple[float, float, float] = (0.7, 0.2, 0.1),
    guard_gap_s: float = 1.0,
    seed: int = 42,
    copy_files: bool = True,
) -> DatasetStats:
    """把平铺的图片/标签划分到 train/val/test，避免相邻帧泄漏。

    - 有多个源视频：整段视频分配到同一 split
    - 只有一个源视频：按时间分块 + guard_gap_s 隔离带
    """
    src_images, src_labels, out_root = Path(src_images), Path(src_labels), Path(out_root)
    init_dataset(out_root, classes)

    files = sorted(f for f in src_images.iterdir() if f.suffix.lower() in IMAGE_EXTS)
    if not files:
        raise ValueError(f"{src_images} 中没有图片")

    # 按源视频分组(文件名约定: <source>_f000123_t12.345.jpg)
    groups: dict[str, list[tuple[float, Path]]] = defaultdict(list)
    for f in files:
        src = f.stem.split("_f")[0] or "src"
        groups[src].append((_ts_from_name(f.stem), f))

    rnd = random.Random(seed)
    assign: dict[Path, str] = {}
    stats = DatasetStats()

    if len(groups) >= 2:
        # 按整组分配：同一段视频只进一个 split，杜绝相邻帧泄漏
        keys = sorted(groups.keys())
        rnd.shuffle(keys)
        n = len(keys)
        if n >= 3:
            n_train = max(1, int(round(n * ratios[0])))
            n_val = max(1, int(round(n * ratios[1])))
            # 保证至少留 1 组给 test
            while n_train + n_val >= n:
                if n_train > n_val:
                    n_train -= 1
                else:
                    n_val -= 1
            n_test = n - n_train - n_val
        else:
            # 只有 2 组时：1 训练 + 1 验证，不设测试集
            n_train, n_val, n_test = 1, 1, 0
        for i, k in enumerate(keys):
            split = "train" if i < n_train else ("val" if i < n_train + n_val else "test")
            for _ts, f in groups[k]:
                assign[f] = split
        log.info(
            "按源视频分组划分: %d 个源 -> train %d 组 / val %d 组 / test %d 组",
            n, n_train, n_val, n_test,
        )
        if n_test == 0:
            log.warning("源视频不足 3 段，未生成测试集(建议至少录 3 段不同视频)")
    else:
        # 单源：按时间排序后分块，边界丢弃 guard_gap_s 内的帧
        only = next(iter(groups.values())) if groups else [(_ts_from_name(f.stem), f) for f in files]
        items = sorted(only, key=lambda x: x[0])
        n = len(items)
        n_train = int(n * ratios[0])
        n_val = int(n * ratios[1])
        if n >= 3:
            n_train = max(1, min(n_train, n - 2))
            n_val = max(1, min(n_val, n - n_train - 1))
        b1 = items[n_train][0] if n_train < n else None
        b2 = items[n_train + n_val][0] if n_train + n_val < n else None
        bounds = [b for b in (b1, b2) if b is not None]
        for i, (ts, f) in enumerate(items):
            if any(abs(ts - b) < guard_gap_s for b in bounds):
                stats.dropped += 1
                continue
            if i < n_train:
                assign[f] = "train"
            elif i < n_train + n_val:
                assign[f] = "val"
            else:
                assign[f] = "test"
        log.info("按时间分块划分: %d 帧 -> 丢弃隔离带 %d 帧", n, stats.dropped)

    manifest: dict[str, str] = {}
    for f, split in assign.items():
        lbl = src_labels / f"{f.stem}.txt"
        dst_img = out_root / "images" / split / f.name
        dst_lbl = out_root / "labels" / split / f"{f.stem}.txt"
        try:
            if copy_files:
                shutil.copy2(f, dst_img)
            else:
                dst_img.symlink_to(f.resolve())
            if lbl.exists():
                shutil.copy2(lbl, dst_lbl)
            else:
                dst_lbl.write_text("", encoding="utf-8")
        except OSError as exc:
            log.error("复制失败 %s: %s", f.name, exc)
            continue
        manifest[f.name] = f.stem.split("_f")[0] or "src"
        stats.images += 1
        setattr(stats, split, getattr(stats, split) + 1)

    (out_root / "manifest.json").write_text(
        json.dumps({"sources": manifest}, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    log.info("划分完成: train %d / val %d / test %d (丢弃 %d)", stats.train, stats.val, stats.test, stats.dropped)
    return stats


def leakage_report(root: str | Path, max_gap_s: float = 0.5) -> list[ValidationIssue]:
    """检查不同 split 之间是否存在时间上过近的帧(泄漏)。"""
    root = Path(root)
    issues: list[ValidationIssue] = []
    per_split: dict[str, list[tuple[float, str]]] = {}
    for split in ("train", "val", "test"):
        d = root / "images" / split
        if not d.exists():
            continue
        per_split[split] = [(_ts_from_name(f.stem), f.stem.split("_f")[0]) for f in d.iterdir()
                            if f.suffix.lower() in IMAGE_EXTS]
    names = list(per_split)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            setb = {(src, round(ts, 1)) for ts, src in per_split[b]}
            for ts, src in per_split[a]:
                if (src, round(ts, 1)) in setb:
                    issues.append(ValidationIssue("error", f"{a}/{b} 存在同一时刻的帧", f"{src}@{ts:.2f}"))
                    break
    return issues


__all__ = [
    "init_dataset",
    "load_classes",
    "scan_dataset",
    "validate_dataset",
    "split_dataset",
    "leakage_report",
    "DatasetStats",
    "ValidationIssue",
    "Sample",
]

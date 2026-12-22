"""香烟检测训练工具链命令行入口。

典型流程::

    # 0) 检查环境(GPU / 依赖 / 现有权重)
    python train_cigarette.py doctor

    # 1) 采集训练视频(每个动作单独一段，负样本同样重要)
    python train_cigarette.py collect --duration 30

    # 2) 抽帧
    python train_cigarette.py extract --videos data/train_videos/*.mp4

    # 3) 划分数据集(防泄漏) + 校验
    python train_cigarette.py split --classes cigarette

    # 4) 训练(GPU 优先)
    python train_cigarette.py train --epochs 80 --batch 8 --imgsz 640

    # 5) 评估
    python train_cigarette.py eval --weights data/runs/cigarette/weights/best.pt

    # 6) 把权重路径写进 config/default.yaml 的 models.cigarette_weights
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dms.core.logging_setup import setup_logging
from dms.training.collect import CollectConfig, collect_guided
from dms.training.dataset import (
    init_dataset,
    leakage_report,
    load_classes,
    split_dataset,
    validate_dataset,
)
from dms.training.evaluate import evaluate
from dms.training.extract import ExtractConfig, extract_many
from dms.training.train import TrainConfig, resolve_train_device, train

RAW_IMAGES = "data/raw/images"
RAW_LABELS = "data/raw/labels"
DATASET = "data/dataset"


def cmd_doctor(args) -> int:
    print("=== 环境检查 ===")
    try:
        import torch

        print(f"torch          : {torch.__version__}")
        print(f"CUDA 编译版本  : {torch.version.cuda}")
        print(f"CUDA 可用      : {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"GPU            : {torch.cuda.get_device_name(0)}")
            p = torch.cuda.get_device_properties(0)
            print(f"显存           : {p.total_memory / 1024**3:.1f} GB  (capability {p.major}.{p.minor})")
    except Exception as exc:  # noqa: BLE001
        print(f"torch 不可用   : {exc}")
    try:
        import ultralytics

        print(f"ultralytics    : {ultralytics.__version__}")
    except Exception as exc:  # noqa: BLE001
        print(f"ultralytics 缺失: {exc}")
    try:
        import cv2

        print(f"opencv         : {cv2.__version__}")
    except Exception as exc:  # noqa: BLE001
        print(f"opencv 缺失    : {exc}")

    dev, note = resolve_train_device("auto")
    print(f"\n训练设备       : {dev} — {note}")

    root = Path(DATASET)
    if (root / "data.yaml").exists():
        print(f"数据集         : {root} 类别={load_classes(root)}")
        ok, issues, stats = validate_dataset(root)
        print(f"  校验: {'通过' if ok else '失败'}  图片 {stats.images} 框 {stats.boxes} "
              f"train/val/test={stats.train}/{stats.val}/{stats.test}")
        for i in issues[:10]:
            print(f"  [{i.level}] {i.message} {i.path}")
    else:
        print(f"数据集         : 未创建({root})")
    return 0


def cmd_collect(args) -> int:
    cfg = CollectConfig(out_dir=args.out, duration_s=args.duration, fps=args.fps,
                        width=args.width, height=args.height)
    collect_guided(cfg, camera_index=args.camera)
    return 0


def cmd_extract(args) -> int:
    videos = []
    for pattern in args.videos:
        videos.extend(glob.glob(pattern))
    videos = sorted(set(videos))
    if not videos:
        print("没有找到视频文件")
        return 1
    print(f"待抽帧视频 {len(videos)} 个")
    cfg = ExtractConfig(every_n=args.every, max_frames=args.max_frames,
                        blur_threshold=args.blur, dedup_threshold=args.dedup)
    res = extract_many(videos, args.out, cfg)
    print(f"共保存 {res['saved']} 张图片 -> {args.out}")
    for r in res["results"]:
        print(f"  {Path(r['video']).name}: {r['saved']} (模糊 {r['skipped_blur']}, 重复 {r['skipped_dup']})")
    print("\n下一步: 用标注工具(如 labelImg / X-AnyLabeling)标注为 YOLO 格式，")
    print(f"      标签放在 {RAW_LABELS}/，文件名与图片同名 .txt")
    return 0


def cmd_split(args) -> int:
    classes = [c.strip() for c in args.classes.split(",") if c.strip()]
    if not Path(RAW_IMAGES).exists():
        print(f"找不到 {RAW_IMAGES}，请先抽帧或放置图片")
        return 1
    if not Path(RAW_LABELS).exists():
        print(f"警告: 找不到 {RAW_LABELS}，将生成空标签(仅用于测试流程)")
        Path(RAW_LABELS).mkdir(parents=True, exist_ok=True)
    init_dataset(args.out, classes)
    stats = split_dataset(RAW_IMAGES, RAW_LABELS, args.out, classes,
                          ratios=(args.train, args.val, args.test),
                          guard_gap_s=args.guard, seed=args.seed)
    print(f"划分完成: train {stats.train} / val {stats.val} / test {stats.test} (丢弃 {stats.dropped})")
    ok, issues, vstats = validate_dataset(args.out)
    print(f"校验: {'通过' if ok else '失败'}")
    for i in issues[:15]:
        print(f"  [{i.level}] {i.message} {i.path}")
    leaks = leakage_report(args.out)
    if leaks:
        print(f"泄漏检查: 发现 {len(leaks)} 处可疑")
        for l in leaks[:5]:
            print(f"  {l.message} {l.path}")
    else:
        print("泄漏检查: 未发现同一时刻跨 split 的帧")
    return 0 if ok else 1


def cmd_train(args) -> int:
    cfg = TrainConfig(data=args.data, model=args.model, epochs=args.epochs, imgsz=args.imgsz,
                      batch=args.batch, device=args.device, workers=args.workers,
                      patience=args.patience, lr0=args.lr0, amp=not args.no_amp,
                      project=args.project, name=args.name, seed=args.seed, resume=args.resume)
    dev, note = resolve_train_device(cfg.device)
    print(f"训练设备: {dev} — {note}")
    if dev == "cpu":
        print("提示: 当前为 CPU 训练，速度会慢很多。若要使用 GPU，请安装 CUDA 版 PyTorch:")
        print("      pip install --index-url https://download.pytorch.org/whl/cu121 torch torchvision")

    def on_epoch(ep, total):
        print(f"  epoch {ep}/{total}", flush=True)

    summary = train(cfg, on_epoch=on_epoch)
    print("\n=== 训练完成 ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if summary.get("best_weights"):
        print(f"\n把下面这行写进 config/default.yaml 即可启用香烟检测:")
        print(f"  models.cigarette_weights: \"{summary['best_weights']}\"")
    return 0


def cmd_eval(args) -> int:
    out = evaluate(args.weights, args.data, split=args.split, imgsz=args.imgsz,
                   device=args.device, out_json=args.out)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


def cmd_validate(args) -> int:
    ok, issues, stats = validate_dataset(args.out)
    print(f"校验: {'通过' if ok else '失败'}")
    print(f"图片 {stats.images} / 标签 {stats.labels} / 框 {stats.boxes} / 源 {stats.sources}")
    print(f"train/val/test = {stats.train}/{stats.val}/{stats.test}")
    print(f"每类框数: {stats.per_class}")
    for i in issues[:30]:
        print(f"  [{i.level}] {i.message} {i.path}")
    return 0 if ok else 1


def main(argv=None) -> int:
    setup_logging("data/logs", "INFO")
    ap = argparse.ArgumentParser(description="香烟检测模型训练工具链")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("doctor", help="检查环境与数据集")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("collect", help="摄像头采集训练视频")
    p.add_argument("--out", default="data/train_videos")
    p.add_argument("--duration", type=float, default=30.0)
    p.add_argument("--fps", type=float, default=25.0)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--camera", type=int, default=0)
    p.set_defaults(func=cmd_collect)

    p = sub.add_parser("extract", help="视频抽帧")
    p.add_argument("--videos", nargs="+", required=True, help="视频路径(支持通配符)")
    p.add_argument("--out", default=RAW_IMAGES)
    p.add_argument("--every", type=int, default=10, help="每 N 帧取一张")
    p.add_argument("--max-frames", type=int, default=600)
    p.add_argument("--blur", type=float, default=60.0)
    p.add_argument("--dedup", type=float, default=0.985)
    p.set_defaults(func=cmd_extract)

    p = sub.add_parser("split", help="划分数据集(防泄漏)")
    p.add_argument("--classes", default="cigarette")
    p.add_argument("--out", default=DATASET)
    p.add_argument("--train", type=float, default=0.7)
    p.add_argument("--val", type=float, default=0.2)
    p.add_argument("--test", type=float, default=0.1)
    p.add_argument("--guard", type=float, default=1.0, help="单源划分时的时间隔离带(秒)")
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=cmd_split)

    p = sub.add_parser("train", help="训练")
    p.add_argument("--data", default=f"{DATASET}/data.yaml")
    p.add_argument("--model", default="models/yolo26n.pt")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default="auto", help="auto / cpu / 0")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--lr0", type=float, default=0.01)
    p.add_argument("--project", default="data/runs")
    p.add_argument("--name", default="cigarette")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--no-amp", action="store_true")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("eval", help="评估")
    p.add_argument("--weights", required=True)
    p.add_argument("--data", default=f"{DATASET}/data.yaml")
    p.add_argument("--split", default="val")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default="data/runs/eval.json")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("validate", help="校验数据集")
    p.add_argument("--out", default=DATASET)
    p.set_defaults(func=cmd_validate)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

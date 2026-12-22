"""行为分类器命令行工具：采集标注数据 / 训练 / 评估。

用法
----
采集（摄像头，按 1/2/3/4 标行为，空格暂停，q 退出）::

    .\\run.ps1 train_behavior.py collect --out data/behavior/labels.npz

训练（读标注数据，产出模型与真实指标）::

    .\\run.ps1 train_behavior.py train --data data/behavior/labels.npz \\
        --out models/behavior_mlp.pt --epochs 60

评估（在数据集上报告逐类 P/R/F1 与混淆矩阵）::

    .\\run.ps1 train_behavior.py eval --model models/behavior_mlp.pt \\
        --data data/behavior/labels.npz

诚实声明
--------
本工具不会伪造指标：准确率/P/R/F1 全部由真实预测计算得出。
样本量不足时会直接拒绝训练，而不是给出无意义的数字。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dms.behavior.classifier import (                      # noqa: E402
    CLASSES,
    CLASS_ZH,
    BehaviorClassifier,
    TrainArgs,
)
from dms.behavior.landmarks import FeatureConfig, LandmarkFeatureExtractor  # noqa: E402
from dms.training.landmark_data import LandmarkDataset     # noqa: E402


# ----------------------------------------------------------------------
def cmd_collect(args) -> int:
    import cv2

    from dms.perception.face import FaceAnalyzer

    face = FaceAnalyzer(args.face_model)
    if not face.ready:
        print(f"人脸模型加载失败: {args.face_model}")
        return 1

    ext = LandmarkFeatureExtractor(FeatureConfig())
    ds = LandmarkDataset()
    if Path(args.out).exists() and not args.fresh:
        ds = LandmarkDataset.load(args.out)
        print(f"已载入既有数据 {len(ds)} 条，将追加")

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print(f"无法打开摄像头 #{args.camera}")
        face.close()
        return 1
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    for _ in range(8):
        cap.read()

    print("=" * 62)
    print("行为数据采集")
    print("  1=正常  2=吸烟  3=打电话  4=疲劳   空格=暂停/继续   q=保存退出")
    print("  提示：每个行为请保持 2~3 秒，累计每类 30 条以上再训练")
    print("=" * 62)

    paused = False
    last_save = 0.0
    n_added = 0
    t0 = time.time()
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            time.sleep(0.05)
            continue
        info, _ = face.analyze(frame, time.time())
        label = args.label

        if info is not None and not paused:
            feat = ext.extract(info.landmarks, ear=info.ear, mar=info.mouth_open)
            if feat is not None:
                if ds.add(feat, label):
                    n_added += 1

        # 画面上提示当前标签与计数
        counts = ds.counts()
        hud = f"label={CLASS_ZH.get(label, label)}  total={len(ds)}  " + " ".join(
            f"{CLASS_ZH[c]}={n}" for c, n in counts.items()
        )
        cv2.putText(frame, hud, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 0), 2)
        if paused:
            cv2.putText(frame, "PAUSED", (12, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.imshow("collect behavior data", frame)

        if time.time() - last_save > 5.0 and n_added > 0:
            last_save = time.time()
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord(" "):
            paused = not paused
        elif key in (ord("1"), ord("2"), ord("3"), ord("4")):
            args.label = CLASSES[key - ord("1")]

    cap.release()
    cv2.destroyAllWindows()
    face.close()

    if len(ds) == 0:
        print("没有采集到任何样本")
        return 2
    p = ds.save(args.out)
    print(f"\n已保存 {len(ds)} 条到 {p}")
    print("类别分布:", ds.counts())
    print(f"耗时 {time.time() - t0:.1f}s")
    ok, why = ds.is_trainable()
    print(("可以训练: " if ok else "暂不可训练: ") + why)
    return 0


# ----------------------------------------------------------------------
def cmd_train(args) -> int:
    ds = LandmarkDataset.load(args.data)
    ok, why = ds.is_trainable(min_per_class=args.min_per_class, min_total=args.min_total)
    if not ok:
        print(f"拒绝训练：{why}")
        print("提示：用 `collect` 子命令补充样本，或降低 --min-per-class")
        return 2

    X, y = ds.arrays()
    print(f"数据集: {len(y)} 条, 特征维度 {X.shape[1]}, 类别分布 {ds.counts()}")

    clf = BehaviorClassifier()
    m = clf.fit(X, y, TrainArgs(
        epochs=args.epochs, batch=args.batch, lr=args.lr,
        device=args.device, seed=args.seed,
    ))
    print("\n=== 真实评估指标（验证集） ===")
    print(f"  accuracy = {m.accuracy:.4f}   (train {m.n_train} / val {m.n_val})")
    for name, d in m.per_class.items():
        print(f"  {name:<8} P={d['precision']:.3f} R={d['recall']:.3f} "
              f"F1={d['f1']:.3f} support={d['support']}")
    print(f"  混淆矩阵(行=真实, 列=预测) 类别顺序 {CLASSES}:")
    for row in m.confusion or []:
        print("   ", row)
    print(f"  训练耗时 {m.elapsed_s:.1f}s")

    p = clf.save(args.out)
    print(f"\n模型已保存: {p}")
    print(f"指标已保存: {p.with_suffix('.json')}")
    if m.accuracy < 0.6:
        print("\n警告：验证集准确率偏低，模型可能不可用。请增加样本量或检查标注质量。")
    return 0


# ----------------------------------------------------------------------
def cmd_eval(args) -> int:
    clf = BehaviorClassifier()
    if not clf.load(args.model):
        print(f"模型加载失败: {clf.last_error}")
        return 1
    ds = LandmarkDataset.load(args.data)
    X, y = ds.arrays()
    if clf.dim is not None and X.shape[1] != clf.dim:
        print(f"维度不匹配: 数据 {X.shape[1]} vs 模型 {clf.dim}")
        return 2

    preds = []
    for i in range(len(X)):
        r = clf.predict(X[i])
        preds.append(CLASSES.index(r[0]) if r else 0)
    from dms.behavior.classifier import compute_metrics

    acc, per, conf = compute_metrics(y, np.array(preds), CLASSES)
    print(f"数据集: {len(y)} 条")
    print(f"accuracy = {acc:.4f}")
    for name, d in per.items():
        print(f"  {name:<8} P={d['precision']:.3f} R={d['recall']:.3f} F1={d['f1']:.3f}")
    print("混淆矩阵(行=真实, 列=预测):")
    for row in conf:
        print("   ", row)
    out = Path(args.report)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"accuracy": acc, "per_class": per, "confusion": conf, "classes": list(CLASSES)},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"报告已写入: {out}")
    return 0


# ----------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="行为分类器：采集/训练/评估")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("collect", help="从摄像头采集标注数据")
    c.add_argument("--out", default="data/behavior/labels.npz")
    c.add_argument("--camera", type=int, default=0)
    c.add_argument("--label", default="normal", choices=list(CLASSES))
    c.add_argument("--face-model", default="models/face_landmarker.task")
    c.add_argument("--fresh", action="store_true", help="丢弃既有数据重新采集")
    c.set_defaults(func=cmd_collect)

    t = sub.add_parser("train", help="训练分类器")
    t.add_argument("--data", default="data/behavior/labels.npz")
    t.add_argument("--out", default="models/behavior_mlp.pt")
    t.add_argument("--epochs", type=int, default=60)
    t.add_argument("--batch", type=int, default=64)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--device", default="cpu", help="cpu 或 cuda:0")
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--min-per-class", type=int, default=5)
    t.add_argument("--min-total", type=int, default=40)
    t.set_defaults(func=cmd_train)

    e = sub.add_parser("eval", help="在数据集上评估模型")
    e.add_argument("--model", default="models/behavior_mlp.pt")
    e.add_argument("--data", default="data/behavior/labels.npz")
    e.add_argument("--report", default="data/behavior/eval_report.json")
    e.set_defaults(func=cmd_eval)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

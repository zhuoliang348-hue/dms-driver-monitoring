"""可训练行为分类器：478 关键点特征 -> 行为类别。

类别
----
``normal`` / ``smoking`` / ``phone`` / ``fatigue``

设计取舍
--------
- 用小型 MLP 而非 YOLO：输入是特征向量而非图像网格（原因见 ``landmarks.py``）。
- 刻意做小（~0.5M 参数）以便在 CPU 上也能实时推理，不与 GPU 训练抢资源。
- **没有模型文件时状态为「未就绪」**，绝不用规则伪装成模型输出。
- 训练/评估返回真实的 accuracy 与逐类 P/R/F1，不做任何修饰。

用法
----
    from dms.behavior.classifier import BehaviorClassifier, TrainArgs
    clf = BehaviorClassifier()
    clf.fit(X, y, TrainArgs(epochs=50))
    clf.save("models/behavior_mlp.pt")
    clf.predict_proba(x)
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..core.logging_setup import get_logger

log = get_logger("behavior.classifier")

CLASSES = ("normal", "smoking", "phone", "fatigue")
CLASS_ZH = {
    "normal": "正常",
    "smoking": "吸烟",
    "phone": "打电话",
    "fatigue": "疲劳",
}


@dataclass
class TrainArgs:
    epochs: int = 60
    batch: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    hidden: tuple[int, ...] = (256, 128)
    dropout: float = 0.3
    val_split: float = 0.2
    seed: int = 42
    device: str = "cpu"            # 默认 CPU：避免与 GPU 训练/推理抢显存
    class_weight: bool = True      # 类别不平衡时按频率反比加权


@dataclass
class Metrics:
    """分类指标（真实计算，未做任何美化）。"""

    accuracy: float = 0.0
    per_class: dict = field(default_factory=dict)   # 类名 -> {precision, recall, f1, support}
    confusion: list | None = None
    n_train: int = 0
    n_val: int = 0
    epochs: int = 0
    elapsed_s: float = 0.0

    def summary(self) -> str:
        parts = [f"acc={self.accuracy:.3f}"]
        for name, m in self.per_class.items():
            parts.append(f"{name}: P={m['precision']:.2f} R={m['recall']:.2f} F1={m['f1']:.2f}")
        return " | ".join(parts)

    def as_dict(self) -> dict:
        return {
            "accuracy": self.accuracy,
            "per_class": self.per_class,
            "confusion": self.confusion,
            "n_train": self.n_train,
            "n_val": self.n_val,
            "epochs": self.epochs,
            "elapsed_s": self.elapsed_s,
        }


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, classes=CLASSES) -> tuple[float, dict, list]:
    """计算 accuracy、逐类 P/R/F1 与混淆矩阵（纯 numpy，无 sklearn 依赖）。"""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    k = len(classes)
    conf = np.zeros((k, k), dtype=int)
    for t, p in zip(y_true, y_pred):
        if 0 <= t < k and 0 <= p < k:
            conf[t, p] += 1

    total = int(conf.sum())
    acc = float(np.trace(conf) / total) if total else 0.0

    per: dict = {}
    for i, name in enumerate(classes):
        tp = int(conf[i, i])
        fp = int(conf[:, i].sum() - tp)
        fn = int(conf[i, :].sum() - tp)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        per[name] = {
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1),
            "support": int(conf[i, :].sum()),
        }
    return acc, per, conf.tolist()


class BehaviorClassifier:
    """关键点特征 -> 行为类别的可训练分类器。"""

    def __init__(self, dim: int | None = None, classes=CLASSES):
        self.classes = tuple(classes)
        self.dim = dim
        self._net = None
        self.metrics: Metrics | None = None
        self.trained = False
        self.last_error = ""

    # ------------------------------------------------------------------
    @property
    def ready(self) -> bool:
        """是否已加载/训练出可用模型。未就绪时不得给出预测。"""
        return self._net is not None and self.trained

    def state_text(self) -> str:
        if self.ready:
            return "行为分类模型已就绪"
        return "行为分类模型未就绪：需先采集标注数据并训练（train_behavior.py）"

    # ------------------------------------------------------------------
    def _build(self, dim: int, args: TrainArgs):
        import torch.nn as nn

        layers: list = []
        prev = dim
        for h in args.hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(args.dropout)]
            prev = h
        layers.append(nn.Linear(prev, len(self.classes)))
        return nn.Sequential(*layers)

    def fit(self, X: np.ndarray, y: np.ndarray, args: TrainArgs | None = None) -> Metrics:
        """训练并返回真实评估指标。"""
        import torch
        import torch.nn as nn

        args = args or TrainArgs()
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int64)
        if X.ndim != 2:
            raise ValueError(f"X 应为二维特征矩阵，实际 {X.shape}")
        if len(X) != len(y):
            raise ValueError(f"X/y 样本数不一致: {len(X)} vs {len(y)}")
        if len(X) < 10:
            raise ValueError(f"样本太少({len(X)})，至少需要 10 条才能训练")

        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        dev = torch.device("cuda" if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu")

        # 分层划分，避免某类在验证集里完全缺席
        rng = np.random.default_rng(args.seed)
        idx = np.arange(len(X))
        val_idx: list[int] = []
        for c in np.unique(y):
            ci = idx[y == c]
            rng.shuffle(ci)
            n_val = max(1, int(round(len(ci) * args.val_split))) if len(ci) > 1 else 0
            val_idx.extend(ci[:n_val].tolist())
        val_mask = np.zeros(len(X), dtype=bool)
        val_mask[val_idx] = True
        if val_mask.all() or not val_mask.any():      # 退化情形：随机 20%
            val_mask = rng.random(len(X)) < args.val_split
        tr_mask = ~val_mask

        Xtr = torch.from_numpy(X[tr_mask]).to(dev)
        ytr = torch.from_numpy(y[tr_mask]).to(dev)
        Xva = torch.from_numpy(X[val_mask]).to(dev)
        yva = torch.from_numpy(y[val_mask]).to(dev)

        self.dim = int(X.shape[1])
        net = self._build(self.dim, args).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        if args.class_weight:
            counts = np.bincount(y[tr_mask], minlength=len(self.classes)).astype(np.float64)
            counts[counts == 0] = 1.0
            w = counts.sum() / (len(counts) * counts)
            lossf = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=dev))
        else:
            lossf = nn.CrossEntropyLoss()

        t0 = time.time()
        n = len(Xtr)
        for ep in range(args.epochs):
            net.train()
            perm = torch.randperm(n, device=dev)
            for i in range(0, n, args.batch):
                b = perm[i:i + args.batch]
                opt.zero_grad()
                out = net(Xtr[b])
                loss = lossf(out, ytr[b])
                loss.backward()
                opt.step()

        net.eval()
        with torch.no_grad():
            pred = net(Xva).argmax(dim=1).cpu().numpy() if len(Xva) else np.array([], dtype=int)
        acc, per, conf = compute_metrics(yva.cpu().numpy(), pred, self.classes)

        self._net = net
        self.trained = True
        self.metrics = Metrics(
            accuracy=acc, per_class=per, confusion=conf,
            n_train=int(tr_mask.sum()), n_val=int(val_mask.sum()),
            epochs=args.epochs, elapsed_s=time.time() - t0,
        )
        log.info("训练完成: %s", self.metrics.summary())
        return self.metrics

    # ------------------------------------------------------------------
    def predict_proba(self, x: np.ndarray) -> np.ndarray | None:
        """单条特征的概率分布；未就绪返回 None（调用方应据此显示「未就绪」）。"""
        if not self.ready:
            return None
        import torch

        a = np.asarray(x, dtype=np.float32).reshape(1, -1)
        if self.dim is not None and a.shape[1] != self.dim:
            self.last_error = f"特征维度不匹配: {a.shape[1]} != {self.dim}"
            return None
        with torch.no_grad():
            logits = self._net(torch.from_numpy(a))
            p = torch.softmax(logits, dim=1).numpy()[0]
        return p

    def predict(self, x: np.ndarray) -> tuple[str, float] | None:
        """返回 (类别名, 置信度)；未就绪返回 None。"""
        p = self.predict_proba(x)
        if p is None:
            return None
        i = int(np.argmax(p))
        return self.classes[i], float(p[i])

    # ------------------------------------------------------------------
    def save(self, path: str | Path) -> Path:
        if not self.ready:
            raise RuntimeError("模型未训练，无法保存")
        import torch

        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "state_dict": self._net.state_dict(),
            "dim": self.dim,
            "classes": list(self.classes),
            "metrics": self.metrics.as_dict() if self.metrics else None,
        }, p)
        # 同时存一份人类可读的指标，便于核对（避免指标只藏在二进制里）
        meta = p.with_suffix(".json")
        meta.write_text(json.dumps({
            "classes": list(self.classes),
            "dim": self.dim,
            "metrics": self.metrics.as_dict() if self.metrics else None,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        log.info("模型已保存: %s", p)
        return p

    def load(self, path: str | Path) -> bool:
        """加载模型；失败返回 False 并记录原因（不抛异常，便于界面显示未就绪）。"""
        import torch

        p = Path(path)
        if not p.is_file():
            self.last_error = f"模型文件不存在: {p}"
            return False
        try:
            blob = torch.load(p, map_location="cpu", weights_only=False)
            self.dim = int(blob["dim"])
            self.classes = tuple(blob.get("classes", self.classes))
            args = TrainArgs()
            self._net = self._build(self.dim, args)
            self._net.load_state_dict(blob["state_dict"])
            self._net.eval()
            self.trained = True
            m = blob.get("metrics")
            if m:
                self.metrics = Metrics(
                    accuracy=float(m.get("accuracy", 0.0)),
                    per_class=m.get("per_class", {}),
                    confusion=m.get("confusion"),
                    n_train=int(m.get("n_train", 0)),
                    n_val=int(m.get("n_val", 0)),
                    epochs=int(m.get("epochs", 0)),
                    elapsed_s=float(m.get("elapsed_s", 0.0)),
                )
            log.info("已加载行为分类模型: %s", p)
            return True
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"加载失败: {type(exc).__name__}: {exc}"
            self._net = None
            self.trained = False
            log.error(self.last_error)
            return False


__all__ = [
    "CLASSES",
    "CLASS_ZH",
    "BehaviorClassifier",
    "Metrics",
    "TrainArgs",
    "compute_metrics",
]

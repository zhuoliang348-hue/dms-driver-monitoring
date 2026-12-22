"""标注数据集存取：把关键点特征与行为标签落盘为 ``.npz``。

为什么需要它
------------
行为分类器是**可训练**的，但没有标注数据就没有模型。本模块提供：
- 逐条追加样本（采集时用）；
- 去重/统计；
- 保存/加载 ``.npz``（``X`` 特征矩阵 + ``y`` 标签 + ``classes``）。

数据来自真实使用：在采集工具里按标签（正常/吸烟/打电话/疲劳）记录若干帧，
累计到一定数量后再训练。**没有数据就没有模型**，系统会明确显示「未就绪」，
不会用规则伪装成模型输出。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..behavior.classifier import CLASSES
from ..core.logging_setup import get_logger

log = get_logger("training.landmark_data")


class LandmarkDataset:
    """内存中的标注数据集，可增量追加。"""

    def __init__(self, dim: int | None = None):
        self.dim = dim
        self.X: list[np.ndarray] = []
        self.y: list[int] = []

    def __len__(self) -> int:
        return len(self.X)

    # ------------------------------------------------------------------
    def add(self, feature: np.ndarray, label: str | int) -> bool:
        """追加一条样本。返回是否成功（维度不一致或标签非法时拒绝）。"""
        if isinstance(label, str):
            if label not in CLASSES:
                log.warning("忽略未知标签: %s", label)
                return False
            label = CLASSES.index(label)
        label = int(label)
        if not 0 <= label < len(CLASSES):
            return False

        f = np.asarray(feature, dtype=np.float32).reshape(-1)
        if self.dim is None:
            self.dim = int(f.shape[0])
        elif f.shape[0] != self.dim:
            log.warning("特征维度不一致(%d != %d)，已跳过", f.shape[0], self.dim)
            return False
        self.X.append(f)
        self.y.append(label)
        return True

    def counts(self) -> dict[str, int]:
        """每个类别的样本数。"""
        out = {c: 0 for c in CLASSES}
        for v in self.y:
            out[CLASSES[v]] += 1
        return out

    def is_trainable(self, min_per_class: int = 5, min_total: int = 40) -> tuple[bool, str]:
        """是否足够训练。返回 (可否, 说明)。"""
        if len(self) < min_total:
            return False, f"样本总数 {len(self)} < {min_total}，请继续采集"
        cnt = self.counts()
        missing = [c for c, n in cnt.items() if n < min_per_class]
        if missing:
            return False, "以下类别样本不足 %d 条: %s" % (min_per_class, ", ".join(missing))
        return True, f"共 {len(self)} 条，可用于训练"

    # ------------------------------------------------------------------
    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        if not self.X:
            raise ValueError("数据集为空")
        return np.vstack(self.X).astype(np.float32), np.asarray(self.y, dtype=np.int64)

    def save(self, path: str | Path) -> Path:
        X, y = self.arrays()
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, X=X, y=y, classes=np.array(CLASSES))
        log.info("数据集已保存: %s (%d 条)", p, len(y))
        return p

    @classmethod
    def load(cls, path: str | Path) -> "LandmarkDataset":
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"数据集不存在: {p}")
        blob = np.load(p, allow_pickle=False)
        X, y = blob["X"], blob["y"]
        ds = cls(dim=int(X.shape[1]) if X.ndim == 2 else None)
        for i in range(len(y)):
            ds.add(X[i], int(y[i]))
        return ds


__all__ = ["LandmarkDataset"]

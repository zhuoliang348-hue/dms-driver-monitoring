"""实时滚动曲线控件(基于 pyqtgraph)。

- 支持多曲线、滚动时间窗口(30/60/120s 可切换)
- 数据以 (ts, value) 追加，x 轴始终是"最近 N 秒"
- 曲线数据同时保留在环形缓冲里，历史页可以复用同一套渲染逻辑
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

from ..theme import BAD, BORDER, OK, PANEL, TEXT, TEXT_DIM, WARN

pg.setConfigOptions(antialias=True, useOpenGL=False, background=None, foreground=TEXT_DIM)


@dataclass
class CurveSpec:
    key: str
    name: str
    color: str
    width: float = 1.6
    style: int = Qt.SolidLine
    y_range: tuple[float, float] | None = None


class RollingPlot(QWidget):
    """带标题的滚动曲线图。"""

    def __init__(
        self,
        title: str,
        specs: list[CurveSpec],
        window_s: float = 60.0,
        y_label: str = "",
        height: int = 132,
        show_legend: bool = True,
        parent=None,
    ):
        super().__init__(parent)
        self.specs = specs
        self.window_s = window_s
        self._capacity = 20000
        self._data: dict[str, deque[tuple[float, float]]] = {
            s.key: deque(maxlen=self._capacity) for s in specs
        }
        self._latest: dict[str, float] = {}

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)

        head = QHBoxLayout()
        head.setContentsMargins(2, 0, 2, 0)
        head.setSpacing(8)
        self._title = QLabel(title)
        self._title.setStyleSheet(f"color:{TEXT_DIM}; font-size:11.5px; font-weight:600;")
        head.addWidget(self._title)
        head.addStretch(1)

        # 图例 + 当前值
        self._value_labels: dict[str, QLabel] = {}
        for s in specs:
            lb = QLabel(f"{s.name} --")
            lb.setStyleSheet(f"color:{s.color}; font-size:11px;")
            head.addWidget(lb)
            self._value_labels[s.key] = lb
        lay.addLayout(head)

        self.plot = pg.PlotWidget()
        self.plot.setBackground(QColor(PANEL))
        self.plot.setMinimumHeight(height)
        self.plot.setMaximumHeight(height + 40)
        self.plot.showGrid(x=False, y=True, alpha=0.15)
        self.plot.setMouseEnabled(x=False, y=False)
        self.plot.hideButtons()
        self.plot.setMenuEnabled(False)
        pi = self.plot.getPlotItem()
        pi.layout.setContentsMargins(2, 2, 4, 2)
        for ax in ("left", "bottom"):
            axis = pi.getAxis(ax)
            axis.setPen(pg.mkPen(BORDER, width=1))
            axis.setTextPen(pg.mkPen(TEXT_DIM))
            f = QFont()
            f.setPointSize(7)
            axis.setStyle(tickFont=f, tickLength=-3)
        if y_label:
            pi.setLabel("left", y_label, color=TEXT_DIM, size="8pt")
        pi.getAxis("bottom").setStyle(showValues=False)

        self._curves: dict[str, pg.PlotDataItem] = {}
        for s in specs:
            pen = pg.mkPen(QColor(s.color), width=s.width, style=s.style)
            c = pi.plot([], [], pen=pen, name=s.name, connect="finite")
            self._curves[s.key] = c
        if len(specs) > 1:
            leg = pi.addLegend(offset=(4, 2), labelTextColor=TEXT_DIM, brush=pg.mkBrush(0, 0, 0, 0))
            leg.setLabelTextSize("7pt")

        self._pi = pi
        if specs and specs[0].y_range:
            pi.setYRange(*specs[0].y_range, padding=0.05)
        lay.addWidget(self.plot, 1)

    # ------------------------------------------------------------------
    def set_window(self, seconds: float) -> None:
        self.window_s = float(seconds)
        self._redraw()

    def append(self, ts: float, values: dict[str, float]) -> None:
        for k, v in values.items():
            if k in self._data and v is not None and np.isfinite(v):
                self._data[k].append((float(ts), float(v)))
                self._latest[k] = float(v)

    def extend(self, ts_list, series: dict[str, list[float]]) -> None:
        """批量填充(历史回放用)。"""
        for k, vals in series.items():
            if k not in self._data:
                continue
            dq = self._data[k]
            dq.clear()
            for t, v in zip(ts_list, vals):
                if v is not None and np.isfinite(v):
                    dq.append((float(t), float(v)))

    def refresh(self, now_ts: float | None = None) -> None:
        """由定时器调用，重绘最近窗口。"""
        self._redraw(now_ts)

    def _redraw(self, now_ts: float | None = None) -> None:
        if now_ts is None:
            all_ts = [d[-1][0] for d in self._data.values() if d]
            if not all_ts:
                return
            now_ts = max(all_ts)
        t0 = now_ts - self.window_s
        for k, dq in self._data.items():
            if not dq:
                continue
            # 只取窗口内的点
            arr = [p for p in dq if p[0] >= t0]
            if not arr:
                self._curves[k].setData([], [])
                continue
            xs = np.fromiter((p[0] for p in arr), np.float64, len(arr))
            ys = np.fromiter((p[1] for p in arr), np.float64, len(arr))
            self._curves[k].setData(xs, ys)
        self._pi.setXRange(t0, now_ts, padding=0)
        for k, lb in self._value_labels.items():
            spec = next((s for s in self.specs if s.key == k), None)
            if spec is None or k not in self._latest:
                continue
            v = self._latest[k]
            txt = f"{v:.2f}" if abs(v) < 100 else f"{v:.0f}"
            lb.setText(f"{spec.name} {txt}")

    def clear(self) -> None:
        for dq in self._data.values():
            dq.clear()
        self._latest.clear()
        for c in self._curves.values():
            c.setData([], [])
        for k, lb in self._value_labels.items():
            spec = next((s for s in self.specs if s.key == k), None)
            lb.setText(f"{spec.name if spec else k} --")

    def latest(self, key: str) -> float | None:
        return self._latest.get(key)

    def set_vline(self, ts: float | None) -> None:
        """在指定时间画一条竖线(历史联动用)。"""
        if not hasattr(self, "_vline"):
            self._vline = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen(QColor(WARN), width=1, style=Qt.DashLine))
            self._pi.addItem(self._vline)
        self._vline.setVisible(ts is not None)
        if ts is not None:
            self._vline.setValue(ts)


def head_curves(window_s: float = 60) -> RollingPlot:
    return RollingPlot(
        "头部姿态 (度)",
        [
            CurveSpec("yaw", "Yaw", "#58a6ff"),
            CurveSpec("pitch", "Pitch", "#3fb950"),
            CurveSpec("roll", "Roll", "#d29922"),
        ],
        window_s,
        "deg",
        height=140,
    )


def eye_curves(window_s: float = 60) -> RollingPlot:
    return RollingPlot(
        "眼部 / 疲劳",
        [
            CurveSpec("ear", "EAR", "#39d3d3"),
            CurveSpec("perclos", "PERCLOS", "#f85149"),
            CurveSpec("closed", "闭眼", "#bc8cff", 1.2, Qt.SolidLine),
        ],
        window_s,
        "",
        height=140,
    )


def smoking_curves(window_s: float = 60) -> RollingPlot:
    return RollingPlot(
        "吸烟检测",
        [
            CurveSpec("score", "得分", "#f778ba"),
            CurveSpec("state", "状态", "#3fb950", 1.2),
        ],
        window_s,
        "",
        height=120,
    )


def phone_curves(window_s: float = 60) -> RollingPlot:
    return RollingPlot(
        "打电话检测",
        [
            CurveSpec("score", "得分", "#d29922"),
            CurveSpec("state", "状态", "#58a6ff", 1.2),
        ],
        window_s,
        "",
        height=120,
    )


__all__ = [
    "RollingPlot",
    "CurveSpec",
    "head_curves",
    "eye_curves",
    "smoking_curves",
    "phone_curves",
]

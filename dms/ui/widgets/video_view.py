"""视频显示控件：等比缩放 + 无画面时显示占位提示。"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPixmap
from PySide6.QtWidgets import QSizePolicy, QWidget

from ..theme import BORDER, PANEL, TEXT_DIM


class VideoView(QWidget):
    """显示 BGR numpy 图像的控件，自动等比缩放并留黑边。"""

    def __init__(self, placeholder: str = "等待视频…", parent=None):
        super().__init__(parent)
        self._pixmap: QPixmap | None = None
        self._placeholder = placeholder
        self._hint = ""
        self.setMinimumSize(320, 180)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setAttribute(Qt.WA_OpaquePaintEvent, True)

    # ------------------------------------------------------------------
    def set_image(self, bgr: np.ndarray | None) -> None:
        if bgr is None:
            return
        if bgr.ndim == 2:
            import cv2

            bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
        h, w = bgr.shape[:2]
        if not bgr.flags["C_CONTIGUOUS"]:
            bgr = np.ascontiguousarray(bgr)
        img = QImage(bgr.data, w, h, 3 * w, QImage.Format_BGR888)
        self._pixmap = QPixmap.fromImage(img.copy())
        self.update()

    def set_placeholder(self, text: str) -> None:
        self._placeholder = text
        self.update()

    def set_hint(self, text: str) -> None:
        self._hint = text
        self.update()

    def clear(self) -> None:
        self._pixmap = None
        self.update()

    # ------------------------------------------------------------------
    def paintEvent(self, ev) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        rect = self.rect()
        p.fillRect(rect, QColor(PANEL))

        if self._pixmap is None or self._pixmap.isNull():
            p.setPen(QColor(TEXT_DIM))
            f = QFont()
            f.setPointSize(11)
            p.setFont(f)
            p.drawText(rect, Qt.AlignCenter, self._placeholder)
            p.setPen(QColor(BORDER))
            p.drawRect(rect.adjusted(0, 0, -1, -1))
            return

        # 等比缩放居中
        pw, ph = self._pixmap.width(), self._pixmap.height()
        scale = min(rect.width() / pw, rect.height() / ph)
        dw, dh = int(pw * scale), int(ph * scale)
        x = rect.x() + (rect.width() - dw) // 2
        y = rect.y() + (rect.height() - dh) // 2
        p.drawPixmap(QRect(x, y, dw, dh), self._pixmap)

        if self._hint:
            p.setPen(QColor(TEXT_DIM))
            f = QFont()
            f.setPointSize(9)
            p.setFont(f)
            p.drawText(
                QRect(x, y + dh - 22, dw, 20),
                Qt.AlignRight | Qt.AlignVCenter,
                self._hint + "  ",
            )

    def sizeHint(self):  # noqa: N802
        return self.sizeHint_default()

    def sizeHint_default(self):
        from PySide6.QtCore import QSize

        return QSize(960, 540)


class PlaybackView(VideoView):
    """回放专用(占位文字不同)。"""

    def __init__(self, parent=None):
        super().__init__("请选择一段录像进行回放", parent)

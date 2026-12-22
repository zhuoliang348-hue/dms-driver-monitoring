"""状态卡片与徽标控件。"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from ..theme import BAD, BORDER, OK, PANEL, TEXT, TEXT_DIM, WARN


class StatusCard(QFrame):
    """一张指标卡：标题 + 大数值 + 副标题 + 左侧色条。"""

    def __init__(self, title: str, value: str = "--", sub: str = "", accent: str = "", parent=None):
        super().__init__(parent)
        self.setObjectName("Card")
        self.setMinimumHeight(74)
        self._accent = accent or BORDER

        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self._bar = QFrame()
        self._bar.setFixedWidth(3)
        self._bar.setStyleSheet(f"background-color: {self._accent}; border-top-left-radius: 8px; border-bottom-left-radius: 8px;")
        outer.addWidget(self._bar)

        body = QVBoxLayout()
        body.setContentsMargins(12, 9, 12, 9)
        body.setSpacing(1)

        self._title = QLabel(title)
        self._title.setObjectName("CardTitle")
        self._value = QLabel(value)
        self._value.setObjectName("CardValue")
        self._sub = QLabel(sub)
        self._sub.setObjectName("CardSub")
        self._sub.setWordWrap(False)

        body.addWidget(self._title)
        body.addWidget(self._value)
        body.addWidget(self._sub)
        body.addStretch(1)
        outer.addLayout(body, 1)

    # ------------------------------------------------------------------
    def set_value(self, value: str, sub: str | None = None, color: str | None = None) -> None:
        self._value.setText(value)
        if sub is not None:
            self._sub.setText(sub)
        if color:
            self._value.setStyleSheet(f"color: {color};")
            self._bar.setStyleSheet(
                f"background-color: {color}; border-top-left-radius: 8px; border-bottom-left-radius: 8px;"
            )

    def set_sub(self, text: str, color: str | None = None) -> None:
        self._sub.setText(text)
        if color:
            self._sub.setStyleSheet(f"color: {color};")

    # ---- 读取(供测试与调试) ----
    def value_text(self) -> str:
        return self._value.text()

    def sub_text(self) -> str:
        return self._sub.text()


class Badge(QLabel):
    """小徽标(模块就绪状态等)。"""

    def __init__(self, text: str = "", level: str = "dim", parent=None):
        super().__init__(text, parent)
        self.setObjectName("Badge")
        self.set_level(level)

    def set_level(self, level: str) -> None:
        colors = {"ok": OK, "warn": WARN, "bad": BAD, "dim": TEXT_DIM, "info": "#58a6ff"}
        c = colors.get(level, TEXT_DIM)
        self.setStyleSheet(
            f"background-color: rgba(255,255,255,0.03); border: 1px solid {c}55;"
            f" border-radius: 9px; padding: 2px 9px; color: {c}; font-size: 11px;"
        )

    def set_state(self, text: str, level: str) -> None:
        self.setText(text)
        self.set_level(level)


class SectionTitle(QLabel):
    def __init__(self, text: str, parent=None):
        super().__init__(text, parent)
        self.setObjectName("SectionTitle")


class Divider(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFrameShape(QFrame.HLine)
        self.setStyleSheet(f"color: {BORDER}; background-color: {BORDER}; max-height: 1px;")


def hint_label(text: str) -> QLabel:
    lb = QLabel(text)
    lb.setObjectName("Hint")
    lb.setWordWrap(True)
    return lb


__all__ = ["StatusCard", "Badge", "SectionTitle", "Divider", "hint_label"]

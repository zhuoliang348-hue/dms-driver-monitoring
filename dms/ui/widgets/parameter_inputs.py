"""Parameter editors: wheel gestures scroll the page instead of changing values."""
from PySide6.QtCore import Qt, QEvent, QPointF
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import QApplication, QAbstractSpinBox, QComboBox, QDateEdit, QDoubleSpinBox, QScrollArea, QSpinBox


class _IgnoreWheel:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setFocusPolicy(Qt.StrongFocus)
        if isinstance(self, QAbstractSpinBox):
            self.lineEdit().installEventFilter(self)

    def wheelEvent(self, event):
        # Forward explicitly: simply ignoring a wheel event is not sufficient on
        # every platform to scroll the surrounding page. Preserve touchpad deltas.
        parent = self.parentWidget()
        while parent is not None:
            if isinstance(parent, QScrollArea):
                viewport = parent.viewport()
                forwarded = QWheelEvent(
                    QPointF(viewport.mapFromGlobal(event.globalPosition().toPoint())),
                    event.globalPosition(), event.pixelDelta(), event.angleDelta(),
                    event.buttons(), event.modifiers(), event.phase(), event.inverted(),
                )
                QApplication.sendEvent(viewport, forwarded)
                event.accept()
                return
            parent = parent.parentWidget()
        event.ignore()

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Wheel:
            self.wheelEvent(event)
            return True
        return super().eventFilter(watched, event)


class ParameterSpinBox(_IgnoreWheel, QSpinBox):
    pass


class ParameterDoubleSpinBox(_IgnoreWheel, QDoubleSpinBox):
    pass


class ParameterComboBox(_IgnoreWheel, QComboBox):
    pass


class ParameterDateEdit(_IgnoreWheel, QDateEdit):
    pass

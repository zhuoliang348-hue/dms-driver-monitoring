"""History page workers and a cached event timeline; no GUI work in workers."""

from __future__ import annotations

import threading
from pathlib import Path

import cv2
from PySide6.QtCore import QObject, QRunnable, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QWidget, QToolTip

from ..core.types import EVENT_LABELS, EventType
from ..storage.db import Database
from .theme import PANEL, BORDER, TEXT_DIM, WARN

COLORS = {
    "head_abnormal": "#d29922",
    "fatigue": "#f85149",
    "smoking": "#f778ba",
    "phone_call": "#58a6ff",
}


def label(kind):
    try:
        return EVENT_LABELS[EventType(kind)]
    except (ValueError, KeyError):
        return str(kind)


def clock(seconds):
    value = max(0, int(seconds or 0))
    hours, rest = divmod(value, 3600)
    minutes, secs = divmod(rest, 60)
    return (
        f"{hours:02d}:{minutes:02d}:{secs:02d}"
        if hours
        else f"{minutes:02d}:{secs:02d}"
    )


class JobSignals(QObject):
    done = Signal(str, int, object, str)


class ReadJob(QRunnable):
    def __init__(self, path, key, token, operation, signals, current=lambda: True):
        super().__init__()
        self.path, self.key, self.token = path, key, token
        self.operation, self.signals = operation, signals
        self.current = current

    def run(self):
        reader = None
        try:
            if not self.current():
                return
            reader = Database.open_reader(self.path)
            data = self.operation(reader)
            if self.current():
                self.signals.done.emit(self.key, self.token, data, "")
        except Exception as exc:
            if self.current():
                self.signals.done.emit(self.key, self.token, None, str(exc))
        finally:
            if reader is not None:
                reader.close()


class DecoderSignals(QObject):
    opened = Signal(object)
    frame = Signal(object)
    failed = Signal(object)


class VideoDecoder:
    """One owner for VideoCapture, with a latest-request mailbox for seeks.

    Playback uses elapsed wall time in the GUI, so a slow decoder drops display
    frames instead of turning 4x playback into slow motion. Generations reject
    frames from old files and epochs reject frames decoded before a seek.
    """

    def __init__(self, signals):
        self.signals = signals
        self._condition = threading.Condition()
        self._opening = None
        self._request = None
        self._stop = False
        self._thread = threading.Thread(
            target=self._loop, name="HistoryDecoder", daemon=True
        )
        self._thread.start()

    def open(self, path, generation):
        with self._condition:
            self._opening = (path, generation)
            self._request = None
            self._condition.notify()

    def request(self, generation, epoch, seconds):
        with self._condition:
            self._request = (generation, epoch, seconds)
            self._condition.notify()

    def shutdown(self):
        with self._condition:
            self._stop = True
            self._condition.notify()
        self._thread.join(timeout=3)

    def _loop(self):
        cap = None
        generation = -1
        fps, frames, next_index = 20.0, 0, 0
        try:
            while True:
                with self._condition:
                    self._condition.wait_for(
                        lambda: (
                            self._stop
                            or self._opening is not None
                            or self._request is not None
                        )
                    )
                    if self._stop:
                        return
                    opening, request = self._opening, None
                    if opening is not None:
                        self._opening = None
                    else:
                        request, self._request = self._request, None
                if opening is not None:
                    if cap is not None:
                        cap.release()
                        cap = None
                    path, generation = opening
                    if path is None:
                        continue
                    try:
                        if not Path(path).is_file():
                            raise FileNotFoundError(
                                "录像文件不存在，可使用「重新定位文件」关联原录像。"
                            )
                        cap = cv2.VideoCapture(str(path))
                        if not cap.isOpened():
                            raise OSError(
                                "录像无法解码或文件损坏，请检查文件或编码格式。"
                            )
                        fps = float(cap.get(cv2.CAP_PROP_FPS))
                        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                        if fps <= 0 or frames <= 0:
                            raise OSError(
                                "录像没有有效帧或帧率信息，无法进行时间定位。"
                            )
                        next_index = 0
                        self.signals.opened.emit(
                            {
                                "generation": generation,
                                "fps": fps,
                                "frames": frames,
                                "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                                "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                                "duration": frames / fps,
                            }
                        )
                    except Exception as exc:
                        if cap is not None:
                            cap.release()
                            cap = None
                        self.signals.failed.emit(
                            {"generation": generation, "message": str(exc)}
                        )
                    continue
                if cap is None or request is None or request[0] != generation:
                    continue
                _, epoch, seconds = request
                index = max(0, min(frames - 1, int(round(seconds * fps))))
                try:
                    if index != next_index:
                        if next_index < index <= next_index + 6:
                            for _ in range(index - next_index):
                                if not cap.grab():
                                    raise OSError("无法读取指定录像位置")
                        elif not cap.set(cv2.CAP_PROP_POS_FRAMES, index):
                            raise OSError("该录像不支持跳转到指定位置")
                    ok, image = cap.read()
                    next_index = index + 1
                    if not ok or image is None:
                        raise OSError("无法解码当前帧，录像可能不完整")
                    self.signals.frame.emit(
                        {
                            "generation": generation,
                            "epoch": epoch,
                            "index": index,
                            "position": index / fps,
                            "image": image,
                        }
                    )
                except Exception as exc:
                    self.signals.failed.emit(
                        {"generation": generation, "epoch": epoch, "message": str(exc)}
                    )
        finally:
            if cap is not None:
                cap.release()


class EventTimeline(QWidget):
    seek = Signal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(78)
        self.setMouseTracking(True)
        self.setCursor(Qt.PointingHandCursor)
        self.start, self.end, self.cursor = 0.0, 1.0, 0.0
        self.events = []
        self._cache = None
        self._kinds = list(COLORS)

    def set_data(self, start, end, events):
        self.start, self.end = float(start), max(float(start) + 0.05, float(end))
        self.events = list(events)
        self._cache = None
        self.update()

    def set_position(self, seconds):
        self.cursor = float(seconds)
        self.update()

    def _x(self, seconds):
        return 52 + (max(self.start, min(self.end, seconds)) - self.start) / (
            self.end - self.start
        ) * max(1, self.width() - 62)

    def _time(self, x):
        return self.start + max(0.0, min(1.0, (x - 52) / max(1, self.width() - 62))) * (
            self.end - self.start
        )

    def resizeEvent(self, event):
        self._cache = None
        super().resizeEvent(event)

    def paintEvent(self, event):
        if self._cache is None:
            self._cache = QPixmap(self.size())
            self._cache.fill(QColor(PANEL))
            p = QPainter(self._cache)
            font = p.font()
            font.setPixelSize(10)
            p.setFont(font)
            names = ["转头", "疲劳", "吸烟", "电话"]
            for i, kind in enumerate(self._kinds):
                y = 3 + i * 14
                p.setPen(QColor(TEXT_DIM))
                p.drawText(4, y + 10, names[i])
                p.fillRect(52, y, max(1, self.width() - 62), 10, QColor(BORDER))
            for ev in self.events:
                if (
                    ev["type"] not in self._kinds
                    or ev["end_ts"] < self.start
                    or ev["start_ts"] > self.end
                ):
                    continue
                y = 3 + self._kinds.index(ev["type"]) * 14
                x1, x2 = self._x(ev["start_ts"]), self._x(ev["end_ts"])
                p.fillRect(
                    int(x1), y, max(3, int(x2 - x1)), 10, QColor(COLORS[ev["type"]])
                )
            p.setPen(QColor(TEXT_DIM))
            p.drawText(52, 74, clock(self.start))
            p.drawText(max(52, self.width() - 65), 74, clock(self.end))
            p.end()
        p = QPainter(self)
        p.drawPixmap(0, 0, self._cache)
        if self.start <= self.cursor <= self.end:
            p.setPen(QPen(QColor(WARN), 1))
            x = int(self._x(self.cursor))
            p.drawLine(x, 0, x, 59)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and event.position().x() >= 52:
            self.seek.emit(self._time(event.position().x()))

    def mouseMoveEvent(self, event):
        ts = self._time(event.position().x())
        lane = int((event.position().y() - 3) // 14)
        matches = [
            e
            for e in self.events
            if 0 <= lane < 4
            and e["type"] == self._kinds[lane]
            and e["start_ts"] <= ts <= e["end_ts"]
        ]
        text = clock(ts)
        if matches:
            text += "\n" + "\n".join(
                f"{label(e['type'])} · {e['duration_s']:.1f}秒 · {clock(e['start_ts'])}–{clock(e['end_ts'])}"
                for e in matches[:5]
            )
        QToolTip.showText(event.globalPosition().toPoint(), text, self)

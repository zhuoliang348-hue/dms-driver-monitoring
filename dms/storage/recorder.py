"""录像：后台线程写 MP4，分段、磁盘空间保护。

为什么单独线程
--------------
``VideoWriter.write`` 是阻塞的 IO 操作，若放在采集或推理线程会直接拉低帧率。
录像线程通过有界队列与主流水线解耦，采集端不等待写盘；过载丢帧计数，
写入端按采集时间重采样，避免录像播放速度与真实时间不一致。

格式说明
--------
默认 ``mp4v``(MPEG-4 Part 2)，OpenCV 自带，无需额外依赖，兼容性好。
若需要 H.264 可用 ``--fourcc avc1``(取决于本机 OpenCV 的 FFmpeg 编译选项)。
"""

from __future__ import annotations

import shutil
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from ..core.buffers import BlockingQueue
from ..core.logging_setup import get_logger
from ..core.types import Frame

log = get_logger("storage.recorder")


@dataclass
class RecorderConfig:
    out_dir: str = "data/recordings"
    fps: float = 20.0
    fourcc: str = "mp4v"
    segment_minutes: int = 10
    max_total_gb: float = 8.0
    min_free_gb: float = 1.0


class VideoRecorder:
    """分段 MP4 录像器。"""

    def __init__(self, cfg: RecorderConfig | None = None, on_segment=None):
        self.cfg = cfg or RecorderConfig()
        self.out_dir = Path(self.cfg.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._q: BlockingQueue[Frame] = BlockingQueue(maxsize=120)
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._writer: cv2.VideoWriter | None = None
        self._seg_path: Path | None = None
        self._seg_start_ts = 0.0
        self._seg_frames = 0
        self._seg_started_mono = 0.0
        self._size: tuple[int, int] | None = None
        self._on_segment = on_segment
        self.recording = False
        self.written_frames = 0
        self.dropped_frames = 0
        self.last_error = ""
        self.segments: list[dict] = []

    # ------------------------------------------------------------------
    @property
    def segment_path(self) -> Path | None:
        return self._seg_path

    def _disk_ok(self) -> bool:
        try:
            usage = shutil.disk_usage(self.out_dir)
            free_gb = usage.free / (1024**3)
            if free_gb < self.cfg.min_free_gb:
                self.last_error = f"磁盘剩余空间不足({free_gb:.1f}GB < {self.cfg.min_free_gb}GB)，已停止录像"
                log.error(self.last_error)
                return False
            return True
        except OSError:
            return True

    def _total_size_gb(self) -> float:
        try:
            return sum(f.stat().st_size for f in self.out_dir.glob("*.mp4")) / (1024**3)
        except OSError:
            return 0.0

    # ------------------------------------------------------------------
    def start(self, size: tuple[int, int], fps: float | None = None) -> bool:
        """开始录像。``size`` 为 (w,h)。"""
        if self.recording:
            return True
        if self._thread is not None and self._thread.is_alive():
            self.last_error = "上一段录像仍在收尾，请稍后重试"
            return False
        if not self._disk_ok():
            return False
        # 用 >= 而非 >：总量已达上限时不应再开新的一段。
        if self._total_size_gb() >= self.cfg.max_total_gb:
            self.last_error = (
                f"录像总量超过上限 {self.cfg.max_total_gb}GB，请先清理历史录像"
            )
            log.error(self.last_error)
            return False

        self._size = (int(size[0]), int(size[1]))
        if fps:
            self.cfg.fps = float(fps)
        self._q = BlockingQueue(maxsize=120)
        self._stop.clear()
        self.recording = True
        self.written_frames = 0
        self.dropped_frames = 0
        self.last_error = ""
        self._thread = threading.Thread(
            target=self._loop, name="VideoRecorder", daemon=True
        )
        self._thread.start()
        log.info(
            "开始录像 -> %s (%dx%d @%.1ffps)", self.out_dir, *self._size, self.cfg.fps
        )
        return True

    def submit(self, frame: Frame) -> None:
        """由采集线程调用，非阻塞。"""
        if not self.recording:
            return
        if not self._q.put(frame, timeout=0):
            self.dropped_frames += 1

    @property
    def stopping(self) -> bool:
        return not self.recording and self._thread is not None and self._thread.is_alive()

    def stop(self, timeout: float | None = 3.0) -> bool:
        """请求停止；返回 True 才表示写入、尾段回调均已完成。可重复等待。"""
        self.recording = False
        if not self._stop.is_set():
            self._stop.set()
            self._q.close()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            if self._thread.is_alive():
                return False
            else:
                self._thread = None
        return True

    # ------------------------------------------------------------------
    def _open_segment(self, ts: float) -> None:
        assert self._size is not None
        name = datetime.now().strftime("rec_%Y%m%d_%H%M%S_%f") + ".mp4"
        self._seg_path = self.out_dir / name
        fourcc = cv2.VideoWriter_fourcc(*self.cfg.fourcc)
        self._writer = cv2.VideoWriter(
            str(self._seg_path), fourcc, self.cfg.fps, self._size
        )
        if not self._writer.isOpened():
            # 有些环境不支持 mp4v，退回 MJPG/AVI 保证不丢数据
            log.warning("fourcc %s 不可用，改用 MJPG/avi", self.cfg.fourcc)
            self._seg_path = self._seg_path.with_suffix(".avi")
            self._writer = cv2.VideoWriter(
                str(self._seg_path),
                cv2.VideoWriter_fourcc(*"MJPG"),
                self.cfg.fps,
                self._size,
            )
        self._seg_start_ts = ts
        if not self._writer.isOpened():
            raise OSError("录像编码器无法创建文件")
        self._seg_frames = 0
        self._seg_started_mono = time.monotonic()
        log.info("录像分段: %s", self._seg_path.name)

    def _close_segment(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        if self._seg_path is not None and self._seg_frames > 0:
            dur = self._seg_frames / max(self.cfg.fps, 1e-6)
            info = {
                "path": str(self._seg_path),
                "start_ts": self._seg_start_ts,
                "duration_s": dur,
                "frames": self._seg_frames,
                "fps": self.cfg.fps,
                "width": self._size[0] if self._size else 0,
                "height": self._size[1] if self._size else 0,
                "timebase": "session_cfr",
            }
            self.segments.append(info)
            log.info(
                "录像分段完成: %s (%.1fs, %d 帧)",
                self._seg_path.name,
                dur,
                self._seg_frames,
            )
            if self._on_segment:
                try:
                    self._on_segment(info)
                except Exception as exc:  # noqa: BLE001
                    log.error("分段回调失败: %s", exc)
        self._seg_path = None
        self._seg_frames = 0

    def _loop(self) -> None:
        """Resample timestamps to a CFR grid, splitting gaps over 500ms.

        All writes and finalization belong to this thread. Short gaps hold the
        preceding image; a long outage has no corresponding video segment.
        """
        seg_limit = max(1, int(self.cfg.segment_minutes * 60 * self.cfg.fps))
        period = 1.0 / max(self.cfg.fps, 1e-6)
        previous = None
        next_ts = None

        def write(image, timestamp):
            if self._writer is None:
                if (
                    not self._disk_ok()
                    or self._total_size_gb() >= self.cfg.max_total_gb
                ):
                    raise OSError(self.last_error or "录像空间达到上限")
                self._open_segment(timestamp)
            img = image
            if self._size and (img.shape[1], img.shape[0]) != self._size:
                img = cv2.resize(img, self._size)
            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            self._writer.write(np.ascontiguousarray(img))
            self._seg_frames += 1
            self.written_frames += 1
            if self._seg_frames >= seg_limit:
                self._close_segment()

        try:
            while True:
                frame = self._q.get(timeout=0.1)
                if frame is None:
                    if self._stop.is_set():
                        break
                    continue
                if previous is not None and frame.ts < previous.ts:
                    continue
                if previous is None or frame.ts - previous.ts > 0.5:
                    self._close_segment()
                    next_ts = frame.ts
                    previous = frame
                while next_ts <= frame.ts + 1e-7:
                    write(
                        frame.image
                        if abs(frame.ts - next_ts) < 1e-7
                        else previous.image,
                        next_ts,
                    )
                    next_ts += period
                previous = frame
        except Exception as exc:
            self.last_error = str(exc)
            log.error("录像停止: %s", exc)
        finally:
            self.recording = False
            self._close_segment()


class PlaybackController:
    """录像回放：按需 seek + 逐帧读取，供 GUI 的播放器使用。"""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._cap = cv2.VideoCapture(str(self.path))
        if not self._cap.isOpened():
            raise FileNotFoundError(f"无法打开录像: {self.path}")
        self.fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 20.0)
        self.frame_count = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        self.height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        self._pos = 0

    @property
    def duration_s(self) -> float:
        return self.frame_count / self.fps if self.fps > 0 else 0.0

    @property
    def position(self) -> int:
        return self._pos

    def seek(self, frame_idx: int) -> None:
        frame_idx = max(0, min(self.frame_count - 1, int(frame_idx)))
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        self._pos = frame_idx

    def seek_time(self, seconds: float) -> None:
        self.seek(int(seconds * self.fps))

    def read(self) -> tuple[bool, np.ndarray | None]:
        ok, img = self._cap.read()
        if ok:
            self._pos += 1
        return ok, img

    def release(self) -> None:
        self._cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.release()


__all__ = ["VideoRecorder", "RecorderConfig", "PlaybackController"]

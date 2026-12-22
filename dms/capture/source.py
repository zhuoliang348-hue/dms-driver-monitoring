"""视频源：摄像头与本地视频文件，统一接口。

- ``CameraSource``: 枚举/打开本地摄像头，支持分辨率与帧率设置
- ``VideoFileSource``: 离线测试用，支持按原速/加速播放
- ``MultiSourceHub``: 预留的多摄像头扩展点(第一版只用单路)

所有源都输出 :class:`~dms.core.types.Frame`，``ts`` 为会话内单调时间戳。
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from pathlib import Path

import cv2
import numpy as np

from ..core.logging_setup import get_logger
from ..core.types import Frame

log = get_logger("capture")

_BACKENDS = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "auto": cv2.CAP_ANY}
_AUTO_BACKENDS = ("dshow", "msmf", "auto")
_BACKEND_LABELS = {"dshow": "DirectShow", "msmf": "MediaFoundation", "auto": "Auto"}


class VideoSource(ABC):
    """视频源抽象基类。"""

    def __init__(self) -> None:
        self._index = 0
        self._t0 = time.monotonic()
        self._closed = False
        self.reconnect_count = 0

    @property
    def ts(self) -> float:
        return time.monotonic() - self._t0

    @property
    def exhausted(self) -> bool:
        """有限视频自然结束，与暂时没有帧不同。"""
        return False

    @abstractmethod
    def _read_frame(self) -> np.ndarray | None: ...

    def read(self) -> Frame | None:
        """读取一帧；失败返回 None(调用方负责重连/停止)。"""
        if self._closed:
            return None
        img = self._read_frame()
        if img is None:
            return None
        self._index += 1
        return Frame(index=self._index, ts=self.ts, image=img)

    @property
    @abstractmethod
    def info(self) -> str: ...

    @abstractmethod
    def release(self) -> None: ...

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self.release()


class CameraSource(VideoSource):
    """本地摄像头。支持自动重连(摄像头被拔/被占用后恢复)。"""

    def __init__(
        self,
        index: int = 0,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        backend: str = "auto",
        mirror: bool = False,
        auto_reconnect: bool = True,
    ):
        super().__init__()
        self.index = index
        self.width = width
        self.height = height
        self.fps_req = fps
        self.backend = backend if backend in _BACKENDS else "auto"
        self.mirror = mirror
        self.auto_reconnect = auto_reconnect
        self._cap: cv2.VideoCapture | None = None
        self._actual = (0, 0, 0.0)
        self._fail_streak = 0
        self._last_reconnect = 0.0
        self.open()

    # ---------------- 打开 ----------------
    def open(self) -> bool:
        order = _AUTO_BACKENDS if self.backend == "auto" else (self.backend,)
        opened_backends = []
        for name in order:
            cap = cv2.VideoCapture(self.index, _BACKENDS[name])
            if not cap.isOpened():
                cap.release()
                log.debug("摄像头 #%s [%s] 无法打开设备", self.index, name)
                continue
            opened_backends.append(name)
            if self._start_capture(cap, name, configure=True):
                return True

        # 能打开但在设置采集参数后取不到帧时，重新打开以恢复设备默认模式。
        for name in opened_backends:
            cap = cv2.VideoCapture(self.index, _BACKENDS[name])
            if not cap.isOpened():
                cap.release()
                log.debug("摄像头 #%s [%s] 无法重新打开设备", self.index, name)
                continue
            if self._start_capture(cap, name, configure=False):
                return True
        if opened_backends:
            log.error(
                "摄像头 #%s 无法读取首帧，已尝试配置参数和设备默认参数 [%s]",
                self.index, ", ".join(opened_backends),
            )
        else:
            log.error(
                "无法打开摄像头 #%s：所有后端均未打开设备 [%s]",
                self.index, ", ".join(order),
            )
        return False

    def _start_capture(self, cap: cv2.VideoCapture, name: str, *, configure: bool) -> bool:
        mode = "配置参数" if configure else "设备默认参数"
        try:
            if configure:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                cap.set(cv2.CAP_PROP_FPS, self.fps_req)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            for attempt in range(10):
                ok, frame = cap.read()
                if ok and frame is not None and frame.size:
                    self._actual = (
                        int(frame.shape[1]),
                        int(frame.shape[0]),
                        float(cap.get(cv2.CAP_PROP_FPS) or 0.0),
                    )
                    self._cap = cap
                    self._fail_streak = 0
                    log.info("摄像头 #%s 已打开 [%s，%s] %sx%s", self.index, name, mode, *self._actual[:2])
                    return True
                if attempt < 9:
                    time.sleep(0.1)
            log.warning("摄像头 #%s [%s，%s] 已打开但未收到画面", self.index, name, mode)
        except cv2.error as exc:
            log.warning("摄像头 #%s [%s，%s] 初始化采集失败：%s", self.index, name, mode, exc)
        finally:
            if self._cap is not cap:
                cap.release()
        return False

    # ---------------- 读取 ----------------
    def _read_frame(self) -> np.ndarray | None:
        if self._cap is None or not self._cap.isOpened():
            self._try_reconnect()
            return None
        ok, frame = self._cap.read()
        if not ok or frame is None:
            self._fail_streak += 1
            if self._fail_streak >= 5:
                self._try_reconnect()
            return None
        self._fail_streak = 0
        if self.mirror:
            frame = cv2.flip(frame, 1)
        return frame

    def _try_reconnect(self) -> None:
        """摄像头断开时尝试重连，最快每 2 秒一次。"""
        if not self.auto_reconnect:
            return
        now = time.monotonic()
        if now - self._last_reconnect < 2.0:
            return
        self._last_reconnect = now
        log.warning("摄像头断开，尝试重连 #%s ...", self.index)
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        if self.open():
            self.reconnect_count += 1
            log.info("摄像头重连成功(第 %s 次)", self.reconnect_count)

    @property
    def info(self) -> str:
        w, h, f = self._actual
        return f"摄像头 #{self.index} {w}x{h}" + (f" @{f:.0f}fps" if f > 0 else "")

    @property
    def size(self) -> tuple[int, int]:
        return int(self._actual[0]), int(self._actual[1])

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class VideoFileSource(VideoSource):
    """本地视频文件(离线测试/回放)。``speed`` 控制播放倍速。"""

    def __init__(self, path: str | Path, speed: float = 1.0, loop: bool = False, realtime: bool = True):
        super().__init__()
        self.path = Path(path)
        self.speed = max(0.05, float(speed))
        self.loop = loop
        self.realtime = realtime
        self._cap = cv2.VideoCapture(str(self.path))
        if not self._cap.isOpened():
            raise FileNotFoundError(f"无法打开视频文件: {self.path}")
        self._fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 25.0)
        self._n = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self._next_t = time.monotonic()
        self._eof = False

    def _read_frame(self) -> np.ndarray | None:
        if self.realtime:
            now = time.monotonic()
            wait = self._next_t - now
            if wait > 0:
                time.sleep(min(wait, 0.05))
        ok, frame = self._cap.read()
        if not ok:
            if self.loop:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self._cap.read()
            if not ok:
                self._eof = not self.loop and (not self._n or self._index >= self._n)
                return None
        self._next_t = max(self._next_t + 1.0 / (self._fps * self.speed), time.monotonic())
        return frame

    @property
    def info(self) -> str:
        return f"视频文件 {self.path.name} ({self._n} 帧 @{self._fps:.0f}fps)"

    @property
    def duration_s(self) -> float:
        return self._n / self._fps if self._fps > 0 else 0.0

    @property
    def exhausted(self) -> bool:
        return self._eof

    def release(self) -> None:
        self._cap.release()


# --------------------------------------------------------------------------
# 设备枚举(供 GUI 下拉框使用)
# --------------------------------------------------------------------------
def list_cameras(max_index: int = 6, probe: bool = True) -> list[dict]:
    """枚举可用摄像头。probe=True 时会真正打开读取一帧以确认可用。

    依次尝试 DirectShow / MediaFoundation，最后用 CAP_ANY 兜底
    （部分设备只通过自动选择的路径可用）。
    """
    found: list[dict] = []
    for idx in range(max_index):
        for backend in _AUTO_BACKENDS:
            cap = cv2.VideoCapture(idx, _BACKENDS[backend])
            if not cap.isOpened():
                cap.release()
                continue
            entry = {"index": idx, "backend": _BACKEND_LABELS[backend]}
            if probe:
                ok, frame = False, None
                # 有些摄像头打开后要过几百毫秒才出第一帧
                for _ in range(10):
                    ok, frame = cap.read()
                    if ok and frame is not None:
                        break
                    time.sleep(0.1)
                if not ok or frame is None:
                    cap.release()
                    continue
                entry["size"] = (int(frame.shape[1]), int(frame.shape[0]))
            cap.release()
            found.append(entry)
            break
    return found


class MultiSourceHub:
    """多摄像头扩展点：第一版只管理单路，后续可扩展为多路同步采集。

    设计上保持与 :class:`VideoSource` 相同的 ``read()`` 语义，GUI/流水线
    无需感知内部是一个还是多个摄像头。
    """

    def __init__(self, sources: list[VideoSource] | None = None):
        self.sources = sources or []
        self.active = 0

    def add(self, src: VideoSource) -> int:
        self.sources.append(src)
        return len(self.sources) - 1

    def read(self) -> Frame | None:
        if not self.sources:
            return None
        return self.sources[self.active].read()

    def release(self) -> None:
        for s in self.sources:
            try:
                s.close()
            except Exception:  # noqa: BLE001
                pass

    @property
    def info(self) -> str:
        if not self.sources:
            return "无视频源"
        return self.sources[self.active].info


__all__ = ["VideoSource", "CameraSource", "VideoFileSource", "MultiSourceHub", "list_cameras"]

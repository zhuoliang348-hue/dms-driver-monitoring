"""有界队列与性能计数工具。

采集线程 -> 推理线程 -> GUI 之间用有界队列传递数据。队列满时丢弃**最旧**
的数据(而不是阻塞生产者)，保证界面永远显示最新画面，不会越积越慢。
"""

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from typing import Generic, TypeVar

T = TypeVar("T")


class DropOldestQueue(Generic[T]):
    """线程安全的有界队列：put 永不阻塞，满则丢弃最旧元素。"""

    def __init__(self, maxsize: int = 4):
        self._q: deque[T] = deque(maxlen=max(1, maxsize))
        self._lock = threading.Lock()
        self.dropped = 0
        self.received = 0

    def put(self, item: T) -> int:
        """Insert and return the queue depth at insertion."""
        with self._lock:
            if len(self._q) == self._q.maxlen:
                self.dropped += 1
            self._q.append(item)
            self.received += 1
            return len(self._q)

    def get(self) -> T | None:
        with self._lock:
            return self._q.popleft() if self._q else None

    def peek(self) -> T | None:
        with self._lock:
            return self._q[-1] if self._q else None

    def clear(self) -> None:
        with self._lock:
            self._q.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._q)

    @property
    def maxsize(self) -> int:
        return int(self._q.maxlen or 0)


class BlockingQueue(Generic[T]):
    """阻塞式有界队列(需要严格不丢帧时使用，例如录像写盘)。"""

    def __init__(self, maxsize: int = 64):
        self._q: queue.Queue[T] = queue.Queue(maxsize=max(1, maxsize))
        self.dropped = 0

    def put(self, item: T, timeout: float = 0.5) -> bool:
        try:
            self._q.put(item, timeout=timeout)
            return True
        except queue.Full:
            self.dropped += 1
            return False

    def get(self, timeout: float = 0.1) -> T | None:
        try:
            return self._q.get(timeout=timeout)
        except queue.Empty:
            return None

    def close(self) -> None:
        while True:
            try:
                self._q.put_nowait(None)  # type: ignore[arg-type]
                return
            except queue.Full:
                try:
                    self._q.get_nowait()
                except queue.Empty:
                    return

    def __len__(self) -> int:
        return self._q.qsize()


class RateLimiter:
    """按目标频率放行，用于不同算法不同推理频率。"""

    def __init__(self, hz: float):
        self.set_hz(hz)
        self._last = 0.0

    def set_hz(self, hz: float) -> None:
        self.hz = max(0.1, float(hz))
        self.period = 1.0 / self.hz

    def ready(self, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        if now - self._last >= self.period:
            self._last = now
            return True
        return False


class FpsMeter:
    """滑动窗口 FPS / 延迟统计。"""

    def __init__(self, window: int = 60):
        self._t: deque[float] = deque(maxlen=window)
        self._lat: deque[float] = deque(maxlen=window)
        self._lock = threading.Lock()

    def tick(self, latency_ms: float | None = None) -> None:
        now = time.perf_counter()
        with self._lock:
            self._t.append(now)
            if latency_ms is not None:
                self._lat.append(latency_ms)

    @property
    def fps(self) -> float:
        with self._lock:
            if len(self._t) < 2:
                return 0.0
            span = self._t[-1] - self._t[0]
            return (len(self._t) - 1) / span if span > 1e-9 else 0.0

    @property
    def latency_ms(self) -> float:
        with self._lock:
            return sum(self._lat) / len(self._lat) if self._lat else 0.0

    def reset(self) -> None:
        with self._lock:
            self._t.clear()
            self._lat.clear()


class Ema:
    """指数移动平均滤波，用于角度/EAR 去抖。"""

    def __init__(self, alpha: float = 0.35):
        self.alpha = max(0.01, min(1.0, alpha))
        self.value: float | None = None

    def update(self, x: float) -> float:
        if self.value is None:
            self.value = x
        else:
            self.value = self.alpha * x + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class RingBuffer(Generic[T]):
    """定长环形缓冲，用于曲线滚动窗口。"""

    def __init__(self, capacity: int = 4096):
        self._buf: deque[T] = deque(maxlen=capacity)

    def append(self, item: T) -> None:
        self._buf.append(item)

    def since(self, ts: float) -> list[T]:
        return [x for x in self._buf if x[0] >= ts]  # type: ignore[index]

    def latest(self, n: int = 1) -> list[T]:
        if n <= 0:
            return []
        return list(self._buf)[-n:]

    def clear(self) -> None:
        self._buf.clear()

    def __len__(self) -> int:
        return len(self._buf)


__all__ = [
    "DropOldestQueue",
    "BlockingQueue",
    "RateLimiter",
    "FpsMeter",
    "Ema",
    "RingBuffer",
]

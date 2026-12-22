"""闭眼与疲劳指标：EAR、眨眼、持续闭眼、PERCLOS。

关键设计
--------
1. **迟滞阈值**：EAR 低于 ``ear_closed`` 判闭眼，高于 ``ear_open`` 判睁眼，
   两者之间保持上一状态，避免临界抖动。
2. **个人基线**：每个人的眼睛形状不同，绝对阈值不可靠。零位校正时记录
   睁眼基线 ``ear_open``，实际阈值取 ``baseline * ratio``(默认 0.72)。
3. **未知状态**：人脸/眼睛不可见时输出 ``EyeState.UNKNOWN``，
   **不计入 PERCLOS 分母**，绝不当作闭眼处理。
4. **PERCLOS**：滑动窗口内"闭眼帧时长 / 有效观测时长"。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from ..core.types import EyeState


@dataclass
class EyeThresholds:
    ear_closed: float = 0.16
    ear_open: float = 0.22
    ear_ratio: float = 0.72        # 相对个人睁眼基线的比例阈值
    ear_floor: float = 0.10        # 阈值下限，避免基线异常导致过低
    blink_max_s: float = 0.4       # 短于此为正常眨眼
    closed_alarm_s: float = 1.5    # 持续闭眼告警
    perclos_window_s: float = 30.0
    perclos_alarm: float = 0.30
    perclos_min_window_s: float = 10.0
    blink_rate_window_s: float = 60.0
    fatigue_blink_rate: float = 30.0   # 每分钟眨眼次数上限(超过可能疲劳/分心)


@dataclass
class EyeMetrics:
    ear: float = 0.0
    state: EyeState = EyeState.UNKNOWN
    closed_duration: float = 0.0     # 当前连续闭眼时长(s)
    closed_total: float = 0.0        # 累计闭眼时长(s)
    perclos: float = 0.0
    blink_count: int = 0
    blink_rate: float = 0.0          # 次/分钟
    long_closure: bool = False       # 是否发生过持续闭眼
    fatigue_score: float = 0.0       # 0~1 融合得分
    valid_ratio: float = 0.0         # 窗口内有效观测占比


class EyeAnalyzer:
    """把逐帧 EAR 变成疲劳指标。"""

    def __init__(self, th: EyeThresholds | None = None):
        self.th = th or EyeThresholds()
        self._baseline: float | None = None
        self._state = EyeState.UNKNOWN
        self._closed_since: float | None = None
        self._last_ts: float | None = None
        self._samples: deque[tuple[float, float, int]] = deque(maxlen=20000)  # (ts, dt, code)
        # code: 1=闭眼, 0=睁眼, -1=不可见(不计入 PERCLOS 分母)
        self._blinks: deque[float] = deque(maxlen=500)
        self._closed_total = 0.0
        self._long_closure = False

    # ---------------- 阈值 ----------------
    @property
    def threshold_closed(self) -> float:
        """闭眼阈值(优先用个人基线)。"""
        if self._baseline and self._baseline > 0:
            return max(self.th.ear_floor, self._baseline * self.th.ear_ratio)
        return self.th.ear_closed

    @property
    def threshold_open(self) -> float:
        t = self.threshold_closed
        return max(t * 1.25, t + 0.02) if self._baseline else max(self.th.ear_open, t + 0.02)

    def set_baseline(self, ear_open: float) -> None:
        """设置个人睁眼基线(来自零位校正)。"""
        if ear_open and ear_open > self.th.ear_floor:
            self._baseline = float(ear_open)

    @property
    def baseline(self) -> float | None:
        return self._baseline

    def reset(self) -> None:
        self._state = EyeState.UNKNOWN
        self._closed_since = None
        self._last_ts = None
        self._samples.clear()
        self._blinks.clear()
        self._closed_total = 0.0
        self._long_closure = False

    # ---------------- 主更新 ----------------
    def update(self, ts: float, ear: float | None, visible: bool = True) -> EyeMetrics:
        """每帧调用。``ear=None`` 或 ``visible=False`` 表示眼睛不可见。"""
        dt = 0.0 if self._last_ts is None else max(0.0, min(0.5, ts - self._last_ts))
        self._last_ts = ts

        if not visible or ear is None:
            # 不可见: 状态置 unknown，不计入 PERCLOS，也不延续闭眼计时
            prev = self._state
            self._state = EyeState.UNKNOWN
            self._closed_since = None
            self._samples.append((ts, dt, -1))
            return self._metrics(ts, 0.0)

        prev = self._state
        if prev is EyeState.UNKNOWN:
            # The first valid observation cannot describe the preceding unseen interval.
            dt = 0.0
        t_closed, t_open = self.threshold_closed, self.threshold_open

        if self._state is EyeState.CLOSED:
            self._state = EyeState.CLOSED if ear < t_open else EyeState.OPEN
        else:
            self._state = EyeState.CLOSED if ear < t_closed else EyeState.OPEN

        closed = self._state is EyeState.CLOSED
        self._samples.append((ts, dt, 1 if closed else 0))

        if closed:
            if self._closed_since is None:
                self._closed_since = ts
            self._closed_total += dt
            # 持续闭眼一旦超过告警时长，立刻置位(不必等闭眼结束)
            if ts - self._closed_since >= self.th.closed_alarm_s:
                self._long_closure = True
        else:
            if prev is EyeState.CLOSED and self._closed_since is not None:
                dur = ts - self._closed_since
                if dur <= self.th.blink_max_s:
                    self._blinks.append(ts)      # 正常眨眼
                elif dur >= self.th.closed_alarm_s:
                    self._long_closure = True
            self._closed_since = None

        return self._metrics(ts, ear)

    def _metrics(self, ts: float, ear: float) -> EyeMetrics:
        closed_dur = 0.0 if self._closed_since is None else max(0.0, ts - self._closed_since)
        perclos, valid_ratio = self._perclos(ts)
        blink_rate = self._blink_rate(ts)

        # 疲劳得分: PERCLOS 与持续闭眼、眨眼频率共同决定
        score = 0.0
        score += min(1.0, perclos / max(self.th.perclos_alarm, 1e-6)) * 0.6
        score += min(1.0, closed_dur / max(self.th.closed_alarm_s, 1e-6)) * 0.3
        if blink_rate > 0:
            score += min(1.0, max(0.0, (blink_rate - self.th.fatigue_blink_rate) / 20.0)) * 0.1
        score = min(1.0, score)

        return EyeMetrics(
            ear=float(ear),
            state=self._state,
            closed_duration=float(closed_dur),
            closed_total=float(self._closed_total),
            perclos=float(perclos),
            blink_count=len(self._blinks),
            blink_rate=float(blink_rate),
            long_closure=self._long_closure,
            fatigue_score=float(score),
            valid_ratio=float(valid_ratio),
        )

    def _perclos(self, ts: float) -> tuple[float, float]:
        """返回 (PERCLOS, 有效观测占比)。

        只统计窗口内**有效观测**的时长：眼睛不可见的帧(标记为 -1)既不算
        "闭眼"也不算"睁眼"，直接排除在分母之外。否则人脸短暂离开画面会
        把 PERCLOS 稀释掉，掩盖真实疲劳。
        """
        win = self.th.perclos_window_s
        cutoff = ts - win
        closed_t = 0.0
        valid_t = 0.0
        for t, dt, code in reversed(self._samples):
            if t < cutoff:
                break
            if code < 0:          # 不可见 -> 不计入分母
                continue
            valid_t += dt
            if code > 0:          # 闭眼
                closed_t += dt
        if valid_t < self.th.perclos_min_window_s:
            # 观测时间太短，不给结论(返回 0 且占比低)
            return 0.0, (valid_t / win if win > 0 else 0.0)
        return closed_t / valid_t, valid_t / win

    def _blink_rate(self, ts: float) -> float:
        cutoff = ts - self.th.blink_rate_window_s
        recent = [t for t in self._blinks if t >= cutoff]
        span = min(self.th.blink_rate_window_s, max(1e-6, ts))
        return len(recent) * 60.0 / span if span > 1 else 0.0

    # ---------------- 告警判定 ----------------
    def is_fatigued(self, m: EyeMetrics) -> bool:
        if m.valid_ratio <= 0:
            return False
        return m.perclos >= self.th.perclos_alarm or m.closed_duration >= self.th.closed_alarm_s


__all__ = ["EyeAnalyzer", "EyeThresholds", "EyeMetrics"]

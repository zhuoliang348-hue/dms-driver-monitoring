"""通用时序状态机(FSM)。

行为判定不能看单帧——必须"持续满足条件一段时间"才认为是真实行为，
否则一次眨眼、一次手抬都会被误报。这里提供一个可复用的
:class:`ThresholdFSM`：

- 条件连续满足 ``min_on_s`` 秒 -> 状态置为 ON(可产生事件)
- 条件连续不满足 ``min_off_s`` 秒 -> 状态回到 OFF(事件结束)

``min_off_s`` 大于 0 可以避免临界抖动导致的频繁开关(迟滞)。
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class FsmState:
    on: bool = False
    since: float = 0.0            # 当前状态开始时间
    score: float = 0.0            # 平滑后的得分 0~1
    total_on: float = 0.0         # 累计处于 ON 的时长
    on_count: int = 0             # 进入 ON 的次数


class ThresholdFSM:
    """带持续时间门限与滞回的二态机。"""

    def __init__(
        self,
        min_on_s: float = 1.0,
        min_off_s: float = 0.3,
        score_smooth: float = 0.35,
    ):
        self.min_on_s = max(0.0, min_on_s)
        self.min_off_s = max(0.0, min_off_s)
        self.score_smooth = max(0.01, min(1.0, score_smooth))
        self.state = FsmState()
        self._cand_since: float | None = None   # 候选(on/off)开始时间
        self._cand_kind: bool | None = None
        self._last_ts: float | None = None
        self._last_off_ts: float | None = None

    def reset(self) -> None:
        self.state = FsmState()
        self._cand_since = None
        self._cand_kind = None
        self._last_ts = None
        self._last_off_ts = None

    def update(self, ts: float, condition: bool, score: float = 0.0) -> FsmState:
        """每帧调用。``condition`` 是"此刻是否满足行为条件"。"""
        st = self.state
        dt = 0.0 if self._last_ts is None else max(0.0, min(0.5, ts - self._last_ts))
        self._last_ts = ts

        # 得分平滑(用于曲线显示与事件评分)
        st.score = self.score_smooth * float(score) + (1 - self.score_smooth) * st.score

        # 候选状态切换
        if self._cand_kind is None or self._cand_kind != condition:
            self._cand_kind = condition
            self._cand_since = ts

        held = 0.0 if self._cand_since is None else ts - self._cand_since

        if not st.on:
            if condition and held >= self.min_on_s:
                st.on = True
                st.since = ts
                st.on_count += 1
        else:
            if not condition and held >= self.min_off_s:
                st.on = False
                st.since = ts
                self._last_off_ts = ts

        if st.on:
            st.total_on += dt
        return st

    @property
    def duration(self) -> float:
        return self.state.total_on

    @property
    def current_duration(self) -> float:
        return 0.0 if not self.state.on or self._last_ts is None else max(0.0, self._last_ts - self.state.since)

    def progress(self, ts: float | None = None) -> float:
        """距离触发还差多少(0~1)，用于界面显示"正在判定"进度。"""
        if self.state.on:
            return 1.0
        if self._cand_since is None or self._cand_kind is not True or self.min_on_s <= 0:
            return 0.0
        ts = self._last_ts if ts is None else ts
        if ts is None:
            return 0.0
        return min(1.0, (ts - self._cand_since) / self.min_on_s)


class EventTracker:
    """把 FSM 的开关转换整理成带起止时间的事件，供数据库/统计使用。

    ``fsm.on`` 变 True 时打开事件，变 False 时关闭并回调 ``on_close``。
    """

    def __init__(self, on_close=None, on_open=None):
        self._open_ts: float | None = None
        self._open_score: float = 0.0
        self._on_close = on_close
        self._on_open = on_open

    @property
    def is_open(self) -> bool:
        return self._open_ts is not None

    @property
    def open_since(self) -> float | None:
        return self._open_ts

    def update(self, ts: float, fsm_on: bool, score: float, detail: str = "") -> None:
        if fsm_on and self._open_ts is None:
            self._open_ts = ts
            self._open_score = score
            if self._on_open:
                self._on_open(ts, score, detail)
        elif not fsm_on and self._open_ts is not None:
            start = self._open_ts
            self._open_ts = None
            if self._on_close:
                self._on_close(start, ts, max(self._open_score, score), detail)

    def force_close(self, ts: float, detail: str = "") -> None:
        if self._open_ts is not None:
            start = self._open_ts
            self._open_ts = None
            if self._on_close:
                self._on_close(start, ts, self._open_score, detail)


__all__ = ["ThresholdFSM", "FsmState", "EventTracker"]

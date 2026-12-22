"""行为引擎：汇总四类判定，产出 :class:`FrameAnalysis` 与事件。

职责边界
--------
- 输入：本帧的感知结果(人脸、姿态、手部、目标框) + 时间戳
- 输出：填充好的 ``FrameAnalysis``(状态/得分/曲线数据) + 开始/结束的 ``AlertEvent``

引擎不持有任何 IO(数据库/录像)引用，事件通过回调抛给上层，
保证行为逻辑可以独立单元测试。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from ..core.logging_setup import get_logger
from ..core.types import (
    AlertEvent,
    EventType,
    FaceInfo,
    FrameAnalysis,
    HeadPose,
    HeadState,
    ObjectDetections,
    PhoneState,
    SmokingState,
)
from .detectors import (
    FatigueBehavior,
    FatigueConfig,
    HeadBehavior,
    HeadConfig,
    PhoneBehavior,
    PhoneConfig,
    SmokingBehavior,
    SmokingConfig,
)
from .fsm import EventTracker

log = get_logger("behavior")


@dataclass
class EngineConfig:
    head: HeadConfig = field(default_factory=HeadConfig)
    fatigue: FatigueConfig = field(default_factory=FatigueConfig)
    smoking: SmokingConfig = field(default_factory=SmokingConfig)
    phone: PhoneConfig = field(default_factory=PhoneConfig)
    smoking_ready: bool = False
    phone_ready: bool = True


class BehaviorEngine:
    """四类行为的统一入口。线程内单实例使用。"""

    def __init__(self, cfg: EngineConfig | None = None):
        self.cfg = cfg or EngineConfig()
        self.head = HeadBehavior(self.cfg.head)
        self.fatigue = FatigueBehavior(self.cfg.fatigue)
        self.smoking = SmokingBehavior(self.cfg.smoking)
        self.phone = PhoneBehavior(self.cfg.phone)

        self._trackers: dict[EventType, EventTracker] = {}
        self._event_sink: Callable[[AlertEvent], None] | None = None
        self._make_trackers()

    def _make_trackers(self) -> None:
        self._trackers = {
            EventType.HEAD_ABNORMAL: EventTracker(on_close=self._close_cb(EventType.HEAD_ABNORMAL)),
            EventType.FATIGUE: EventTracker(on_close=self._close_cb(EventType.FATIGUE)),
            EventType.SMOKING: EventTracker(on_close=self._close_cb(EventType.SMOKING)),
            EventType.PHONE_CALL: EventTracker(on_close=self._close_cb(EventType.PHONE_CALL)),
        }

    def _close_cb(self, et: EventType):
        def _cb(start: float, end: float, score: float, detail: str) -> None:
            ev = AlertEvent(event_type=et, start_ts=start, end_ts=end, score=float(score), detail=detail)
            if self._event_sink:
                self._event_sink(ev)
        return _cb

    def set_event_sink(self, sink: Callable[[AlertEvent], None] | None) -> None:
        self._event_sink = sink

    def set_module_status(self, smoking_ready: bool, phone_ready: bool) -> None:
        self.cfg.smoking_ready = smoking_ready
        self.cfg.phone_ready = phone_ready

    def reset(self) -> None:
        self.head.reset()
        self.fatigue.reset()
        self.smoking.reset()
        self.phone.reset()
        for t in self._trackers.values():
            t._open_ts = None

    def close_open_events(self, ts: float) -> None:
        """会话结束时关闭所有仍打开的事件，避免丢事件。"""
        for t in self._trackers.values():
            t.force_close(ts, "会话结束")

    def invalidate(self, ts: float, modules=("head", "fatigue", "smoking", "phone")) -> None:
        """End interrupted observations immediately; do not bridge a gap with an old FSM."""
        events = {"head": EventType.HEAD_ABNORMAL, "fatigue": EventType.FATIGUE,
                  "smoking": EventType.SMOKING, "phone": EventType.PHONE_CALL}
        for name in modules:
            getattr(self, name).reset()
            self._trackers[events[name]].force_close(ts, "观测不可用")

    # ------------------------------------------------------------------
    def update(
        self,
        ts: float,
        frame_index: int,
        face: FaceInfo | None,
        pose: HeadPose | None,
        hands: list,
        objects: ObjectDetections | None,
        eye_metrics=None,
        frame_size: tuple[int, int] = (1280, 720),
        validity: dict[str, bool] | None = None,
    ) -> FrameAnalysis:
        w, h = frame_size
        fa = FrameAnalysis(ts=ts, frame_index=frame_index, face=face, pose=pose, objects=objects)
        validity = validity or {}

        # ---- 头部姿态 ----
        head_state, head_score, head_abn = self.head.update(ts, pose)
        fa.head_state = head_state
        self._trackers[EventType.HEAD_ABNORMAL].update(
            ts, head_abn, head_score, detail=head_state.value if head_abn else ""
        )

        # ---- 疲劳 ----
        if eye_metrics is not None:
            fa.ear = eye_metrics.ear
            fa.eye_state = eye_metrics.state
            fa.perclos = eye_metrics.perclos
            fa.closed_duration = eye_metrics.closed_duration
            fa.fatigue_score = eye_metrics.fatigue_score
            fatigued, f_score, reason = self.fatigue.update(
                ts,
                eye_metrics.state,
                eye_metrics.closed_duration,
                eye_metrics.perclos,
                eye_metrics.valid_ratio,
            )
            self._trackers[EventType.FATIGUE].update(ts, fatigued, f_score, detail=reason)
            if fatigued:
                fa.fatigue_score = max(fa.fatigue_score, f_score)

        # ---- 吸烟 ----
        cig_boxes = objects.by_label("cigarette") + objects.by_label("smoke") if objects else []
        spatial_valid = all(validity.get(k, True) for k in ("face", "hands", "objects"))
        smoking_valid = spatial_valid and validity.get("cigarette", True) and bool(objects and objects.valid_for("cigarette"))
        if not smoking_valid:
            self.invalidate(ts, ("smoking",))
            sm_state = SmokingState.UNKNOWN if self.cfg.smoking_ready else SmokingState.NOT_READY
            sm_score, sm_on = 0.0, False
        else:
            sm_state, sm_score, sm_on = self.smoking.update(
                ts, face, hands, cig_boxes, w, h, ready=self.cfg.smoking_ready
            )
        fa.smoking_state = sm_state
        fa.smoking_score = sm_score
        self._trackers[EventType.SMOKING].update(
            ts, sm_on, sm_score, detail="香烟贴近嘴部" if sm_on else ""
        )

        # ---- 打电话 ----
        phone_boxes = objects.by_label("cell phone") + objects.by_label("phone") if objects else []
        phone_valid = spatial_valid and validity.get("phone", True) and bool(objects and objects.valid_for("phone"))
        if not phone_valid or not self.cfg.phone_ready:
            self.invalidate(ts, ("phone",))
            ph_state, ph_score, ph_on = PhoneState.UNKNOWN, 0.0, False
        else:
            ph_state, ph_score, ph_on = self.phone.update(
                ts, face, hands, phone_boxes, pose, w, h, ready=self.cfg.phone_ready
            )
        fa.phone_state = ph_state
        fa.phone_score = ph_score
        self._trackers[EventType.PHONE_CALL].update(
            ts, ph_on, ph_score, detail="手机贴近耳部" if ph_on else ""
        )

        # ---- 当前告警文本 ----
        if head_abn:
            fa.alerts.append(f"头部姿态异常({_head_label(head_state)})")
        if eye_metrics is not None and self._trackers[EventType.FATIGUE].is_open:
            fa.alerts.append("疲劳: " + (self.fatigue.reason or "闭眼"))
        if sm_on:
            fa.alerts.append("疑似吸烟")
        if ph_on:
            fa.alerts.append("疑似打电话")
        return fa


def _head_label(s: HeadState) -> str:
    return {
        HeadState.LEFT: "左转头",
        HeadState.RIGHT: "右转头",
        HeadState.UP: "抬头",
        HeadState.DOWN: "低头",
        HeadState.TILT: "侧倾",
        HeadState.NORMAL: "正常",
        HeadState.UNKNOWN: "未知",
    }.get(s, s.value)


__all__ = ["BehaviorEngine", "EngineConfig", "_head_label"]

"""实时监控页面。

布局::

    ┌─ 顶部工具条: 状态徽标 + 曲线窗口选择 + 控制按钮 ─────────────┐
    ├─ 左: 视频画面 ─────────────────────┬─ 右: 4 张状态卡 + 事件日志 ┤
    ├─ 底部: 4 组实时曲线 (2x2) ───────────────────────────────────┤
    └─ 状态栏: FPS / 延迟 / CPU / 内存 ─────────────────────────────┘
"""

from __future__ import annotations

from collections import deque

import numpy as np
from PySide6.QtCore import Signal
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ...app.pipeline import PipelineStats
from ...core.types import (
    AlertEvent,
    EventType,
    EyeState,
    FrameAnalysis,
    HeadState,
    PhoneState,
    SmokingState,
)
from ..theme import BAD, OK, TEXT, TEXT_DIM, WARN
from ..widgets.cards import Badge, StatusCard
from ..widgets.curves import eye_curves, head_curves, phone_curves, smoking_curves
from ..widgets.video_view import VideoView

_HEAD_LABEL = {
    HeadState.NORMAL: "正常",
    HeadState.LEFT: "左转头",
    HeadState.RIGHT: "右转头",
    HeadState.UP: "抬头",
    HeadState.DOWN: "低头",
    HeadState.TILT: "侧倾",
    HeadState.UNKNOWN: "未知",
}
_EYE_LABEL = {EyeState.OPEN: "睁眼", EyeState.CLOSED: "闭眼", EyeState.UNKNOWN: "未知"}
_SMOKE_LABEL = {
    SmokingState.UNKNOWN: "未知",
    SmokingState.ABSENT: "无",
    SmokingState.PRESENT: "检测到香烟",
    SmokingState.HAND_TO_MOUTH: "手靠近嘴部",
    SmokingState.SUSPECTED: "疑似吸烟",
}
_PHONE_LABEL = {
    PhoneState.UNKNOWN: "未知",
    PhoneState.ABSENT: "无",
    PhoneState.PRESENT: "检测到手机",
    PhoneState.HOLDING: "手持手机",
    PhoneState.VIEWING: "查看手机",
    PhoneState.CALLING: "疑似通话",
}

_EVENT_COLOR = {
    EventType.HEAD_ABNORMAL: "#d29922",
    EventType.FATIGUE: "#f85149",
    EventType.SMOKING: "#f778ba",
    EventType.PHONE_CALL: "#58a6ff",
}


class MonitorPage(QWidget):
    start_requested = Signal()
    stop_requested = Signal()
    record_toggled = Signal(bool)
    baseline_requested = Signal()

    def __init__(self, window_s: int = 60, parent=None):
        super().__init__(parent)
        self._window_s = window_s
        self._event_items: deque[QListWidgetItem] = deque(maxlen=300)
        self._build()

    # ------------------------------------------------------------------
    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 8)
        root.setSpacing(8)

        # ---------- 顶部工具条 ----------
        bar = QHBoxLayout()
        bar.setSpacing(8)

        title = QLabel("实时监控")
        title.setObjectName("SectionTitle")
        bar.addWidget(title)

        self.badge_face = Badge("人脸: --", "dim")
        self.badge_phone = Badge("手机: --", "dim")
        self.badge_cig = Badge("香烟: --", "warn")
        for b in (self.badge_face, self.badge_phone, self.badge_cig):
            bar.addWidget(b)
        bar.addStretch(1)

        bar.addWidget(QLabel("曲线窗口"))
        self.cmb_window = QComboBox()
        self.cmb_window.addItems(["最近 30 秒", "最近 60 秒", "最近 120 秒"])
        self.cmb_window.setCurrentIndex({30: 0, 60: 1, 120: 2}.get(self._window_s, 1))
        self.cmb_window.currentIndexChanged.connect(self._on_window_changed)
        self.cmb_window.setFixedWidth(110)
        bar.addWidget(self.cmb_window)

        self.btn_baseline = QPushButton("零位校正")
        self.btn_baseline.setToolTip("正视前方时点击，记录头部姿态零位与睁眼基线")
        self.btn_baseline.clicked.connect(self.baseline_requested.emit)
        bar.addWidget(self.btn_baseline)

        self.btn_start = QPushButton("开始监测")
        self.btn_start.setObjectName("Primary")
        self.btn_start.clicked.connect(self.start_requested.emit)
        bar.addWidget(self.btn_start)

        self.btn_stop = QPushButton("停止监测")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop_requested.emit)
        bar.addWidget(self.btn_stop)

        self.btn_record = QPushButton("开始录像")
        self.btn_record.setCheckable(True)
        self.btn_record.toggled.connect(self._on_record_toggled)
        bar.addWidget(self.btn_record)

        root.addLayout(bar)

        # ---------- 中部: 视频 + 右侧面板 ----------
        mid = QHBoxLayout()
        mid.setSpacing(10)

        left = QVBoxLayout()
        left.setSpacing(6)
        self.video = VideoView("点击「开始监测」启动摄像头")
        self.video.setMinimumHeight(300)
        left.addWidget(self.video, 1)
        self.lbl_landmark_info = QLabel("左右以驾驶员自身为准。绿色小点：全部面部点；青色/红色：12 个 EAR 眼部点与编号。姿态使用三维面部变换，回退时橙色标出 6 个 PnP 点。")
        self.lbl_landmark_info.setToolTip("左眼：362、385、387、263、373、380；右眼：33、160、158、133、153、144。\nEAR=(两条上下眼睑距离之和)/(2×眼宽)，实际阈值显示在画面底部。")
        self.lbl_landmark_info.setWordWrap(True)
        self.lbl_landmark_info.setStyleSheet(f"color:{TEXT_DIM}; font-size:11px;")
        left.addWidget(self.lbl_landmark_info)

        self.lbl_alerts = QLabel("")
        self.lbl_alerts.setWordWrap(True)
        self.lbl_alerts.setMinimumHeight(24)
        self.lbl_alerts.setStyleSheet(f"color:{BAD}; font-size:12.5px; font-weight:600; padding:2px 4px;")
        left.addWidget(self.lbl_alerts)
        mid.addLayout(left, 1)

        right = QVBoxLayout()
        right.setSpacing(7)
        self.card_head = StatusCard("头部姿态", "--", "Yaw -- / Pitch -- / Roll --", "#58a6ff")
        self.card_eye = StatusCard("闭眼 / 疲劳", "--", "EAR --  PERCLOS --", "#39d3d3")
        self.card_smoke = StatusCard("吸烟", "--", "模块尚未就绪", "#f778ba")
        self.card_phone = StatusCard("打电话", "--", "手机 --", "#d29922")
        for c in (self.card_head, self.card_eye, self.card_smoke, self.card_phone):
            c.setMinimumHeight(70)
            right.addWidget(c)

        ev_title = QLabel("异常事件")
        ev_title.setStyleSheet(f"color:{TEXT_DIM}; font-size:11.5px; font-weight:600;")
        right.addWidget(ev_title)
        self.events = QListWidget()
        self.events.setAlternatingRowColors(True)
        self.events.setMinimumHeight(120)
        self.events.setStyleSheet("font-size:11.5px;")
        right.addWidget(self.events, 1)

        right_w = QWidget()
        right_w.setLayout(right)
        right_w.setFixedWidth(330)
        mid.addWidget(right_w)

        root.addLayout(mid, 1)

        # ---------- 底部: 4 组曲线 ----------
        grid = QGridLayout()
        grid.setSpacing(8)
        self.plot_head = head_curves(self._window_s)
        self.plot_eye = eye_curves(self._window_s)
        self.plot_smoke = smoking_curves(self._window_s)
        self.plot_phone = phone_curves(self._window_s)
        grid.addWidget(self.plot_head, 0, 0)
        grid.addWidget(self.plot_eye, 0, 1)
        grid.addWidget(self.plot_smoke, 1, 0)
        grid.addWidget(self.plot_phone, 1, 1)
        root.addLayout(grid)

        # ---------- 状态栏 ----------
        foot = QHBoxLayout()
        foot.setSpacing(14)
        self.lbl_stats = QLabel("就绪")
        self.lbl_stats.setStyleSheet(f"color:{TEXT_DIM}; font-size:11.5px;")
        foot.addWidget(self.lbl_stats)
        foot.addStretch(1)
        self.lbl_rec = QLabel("")
        self.lbl_rec.setStyleSheet(f"color:{BAD}; font-size:11.5px; font-weight:600;")
        foot.addWidget(self.lbl_rec)
        root.addLayout(foot)

    # ------------------------------------------------------------------
    # 交互
    # ------------------------------------------------------------------
    def _on_window_changed(self, idx: int) -> None:
        secs = [30, 60, 120][idx]
        self._window_s = secs
        for p in (self.plot_head, self.plot_eye, self.plot_smoke, self.plot_phone):
            p.set_window(secs)

    def _on_record_toggled(self, on: bool) -> None:
        self.btn_record.setText("停止录像" if on else "开始录像")
        self.record_toggled.emit(on)

    def set_monitoring(self, on: bool) -> None:
        self.btn_stop.setText("停止监测")
        self.btn_record.setEnabled(True)
        self.btn_start.setEnabled(not on)
        self.btn_stop.setEnabled(on)
        self.btn_baseline.setEnabled(on)
        if not on:
            self.video.set_placeholder("点击「开始监测」启动摄像头")
            self.lbl_alerts.setText("")
            self.lbl_rec.setText("")

    def set_stopping(self) -> None:
        self.video.clear()
        self.video.set_placeholder("正在停止，等待后台线程退出…")
        self.update_analysis(FrameAnalysis(ts=0.0, frame_index=-1,
                                          smoking_state=SmokingState.UNKNOWN,
                                          phone_state=PhoneState.UNKNOWN))
        self.btn_stop.setText("正在停止…")
        for button in (self.btn_start, self.btn_stop, self.btn_baseline, self.btn_record):
            button.setEnabled(False)

    def set_record_state(self, on: bool) -> None:
        if self.btn_record.isChecked() != on:
            self.btn_record.blockSignals(True)
            self.btn_record.setChecked(on)
            self.btn_record.setText("停止录像" if on else "开始录像")
            self.btn_record.blockSignals(False)

    def set_module_badges(self, face: tuple[str, str], phone: tuple[str, str], cig: tuple[str, str]) -> None:
        for badge, (text, level) in ((self.badge_face, face), (self.badge_phone, phone), (self.badge_cig, cig)):
            badge.set_state(text, level)

    # ------------------------------------------------------------------
    # 数据更新
    # ------------------------------------------------------------------
    def append_analysis(self, fa: FrameAnalysis) -> None:
        """Keep history buffers current even while this page is hidden."""
        ts = fa.ts
        pose = fa.pose

        # 曲线
        if pose is not None and pose.valid:
            self.plot_head.append(ts, {"yaw": pose.yaw, "pitch": pose.pitch, "roll": pose.roll})
        self.plot_eye.append(
            ts,
            {
                "ear": fa.ear if fa.eye_state is not EyeState.UNKNOWN else np.nan,
                "perclos": fa.perclos,
                "closed": 1.0 if fa.eye_state is EyeState.CLOSED else 0.0,
            },
        )
        # 模块未就绪时不给数据点(画成空白)，避免看起来像"0 = 没吸烟"
        smoke_na = fa.smoking_state is SmokingState.NOT_READY
        self.plot_smoke.append(
            ts,
            {
                "score": np.nan if smoke_na else fa.smoking_score,
                "state": np.nan if smoke_na else (1.0 if fa.smoking_state is SmokingState.SUSPECTED else 0.0),
            },
        )
        self.plot_phone.append(
            ts,
            {
                "score": fa.phone_score,
                "state": 1.0 if fa.phone_state is PhoneState.CALLING else 0.0,
            },
        )

    def update_analysis(self, fa: FrameAnalysis) -> None:
        self.append_analysis(fa)
        pose = fa.pose

        # 状态卡
        if pose is not None and pose.valid:
            hs = _HEAD_LABEL.get(fa.head_state, "--")
            color = OK if fa.head_state is HeadState.NORMAL else WARN
            self.card_head.set_value(
                hs,
                f"Yaw {pose.yaw:+.0f}°  Pitch {pose.pitch:+.0f}°  Roll {pose.roll:+.0f}°",
                color,
            )
        elif fa.validity.get("face") is False:
            self.card_head.set_value("未知", "人脸观测已过期，等待恢复", TEXT_DIM)
        else:
            self.card_head.set_value("无人脸", "请让面部进入画面", TEXT_DIM)

        eye = _EYE_LABEL.get(fa.eye_state, "--")
        eye_color = {"open": OK, "closed": BAD, "unknown": TEXT_DIM}.get(fa.eye_state.value, TEXT_DIM)
        self.card_eye.set_value(
            eye,
            f"EAR {fa.ear:.2f}  PERCLOS {fa.perclos * 100:.0f}%  闭眼 {fa.closed_duration:.1f}s",
            eye_color,
        )

        if fa.smoking_state is SmokingState.NOT_READY:
            # 明确告知未就绪，而不是显示"无吸烟"这种伪造的否定结论
            self.card_smoke.set_value("模块未就绪", "香烟检测模块尚未就绪（需自行训练权重）", WARN)
        elif fa.smoking_state is SmokingState.UNKNOWN:
            self.card_smoke.set_value("未知", "观测已过期，等待恢复", TEXT_DIM)
        else:
            sm = _SMOKE_LABEL.get(fa.smoking_state, "--")
            sm_color = BAD if fa.smoking_state is SmokingState.SUSPECTED else TEXT
            self.card_smoke.set_value(sm, f"得分 {fa.smoking_score:.2f}", sm_color)

        ph = _PHONE_LABEL.get(fa.phone_state, "--")
        ph_color = WARN if fa.phone_state is PhoneState.CALLING else TEXT
        self.card_phone.set_value(ph, "观测已过期，等待恢复" if fa.phone_state is PhoneState.UNKNOWN else f"得分 {fa.phone_score:.2f}", ph_color)

        # 告警行
        self.lbl_alerts.setText("  ·  ".join(fa.alerts) if fa.alerts else "")

    def refresh_plots(self, now_ts: float | None) -> None:
        for p in (self.plot_head, self.plot_eye, self.plot_smoke, self.plot_phone):
            p.refresh(now_ts)

    def update_stats(self, st: PipelineStats) -> None:
        self.lbl_stats.setText(
            f"采集 {st.capture_fps:4.1f} fps   分析 {st.analyze_fps:4.1f} fps   "
            f"人脸 {st.face_ms:4.1f}ms   手部 {st.hand_ms:4.1f}ms   "
            f"YOLO {st.yolo_ms:4.1f}ms   总延迟 {st.total_ms:4.1f}ms   "
            f"CPU {st.cpu_percent:4.1f}%   内存 {st.mem_mb:5.0f}MB   丢帧 {st.dropped_frames}"
        )
        self.lbl_rec.setText("● 录像中" if st.recording else "")

    # ------------------------------------------------------------------
    def add_event(self, ev: AlertEvent) -> None:
        color = _EVENT_COLOR.get(ev.event_type, TEXT_DIM)
        ts = _fmt_ts(ev.start_ts)
        item = QListWidgetItem(
            f"{ts}  {ev.label}  {ev.duration:.1f}s  得分{ev.score:.2f}"
            + (f"  ({ev.detail})" if ev.detail else "")
        )
        item.setForeground(QColor(color))
        f = QFont()
        f.setPointSize(9)
        item.setFont(f)
        self.events.insertItem(0, item)
        self._event_items.append(item)
        while self.events.count() > 200:
            self.events.takeItem(self.events.count() - 1)

    def clear_events(self) -> None:
        self.events.clear()
        self._event_items.clear()

    def reset_curves(self) -> None:
        for p in (self.plot_head, self.plot_eye, self.plot_smoke, self.plot_phone):
            p.clear()


def _fmt_ts(ts: float) -> str:
    m, s = divmod(max(0.0, ts), 60)
    return f"{int(m):02d}:{s:04.1f}"


__all__ = ["MonitorPage"]

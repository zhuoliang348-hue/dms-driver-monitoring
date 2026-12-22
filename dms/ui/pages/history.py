"""History workspace: sessions, asynchronous replay, event and sample timelines."""

from __future__ import annotations

import bisect
import csv
import math
import os
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
from shiboken6 import isValid
from PySide6.QtCore import QDate, Qt, QThreadPool, QTimer, Slot
from PySide6.QtGui import QColor, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDateEdit,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QSlider,
    QSplitter,
    QStackedWidget,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ...core.types import EVENT_LABELS, EventType
from ...storage.db import Database
from ..history_support import (
    COLORS,
    DecoderSignals,
    EventTimeline,
    JobSignals,
    ReadJob,
    VideoDecoder,
    clock,
    label,
)
from ..theme import TEXT, TEXT_DIM
from ..widgets.curves import eye_curves, head_curves, phone_curves, smoking_curves
from ..widgets.parameter_inputs import ParameterComboBox
from ..widgets.video_view import PlaybackView


def absolute_time(origin, seconds):
    try:
        return (
            datetime.fromisoformat(origin) + timedelta(seconds=float(seconds))
        ).strftime("%Y-%m-%d %H:%M:%S")
    except (ValueError, TypeError):
        return clock(seconds)


def session_payload(db, sid):
    session = db.session(sid)
    if session is None:
        raise ValueError("该监测会话已不存在，请刷新列表")
    records, bounds = db.recordings_for_session(sid), db.history_session_bounds(sid)
    duration = max(
        [
            0.0,
            bounds["sample_to"] or 0.0,
            bounds["event_to"] or 0.0,
            *(r.start_ts + r.duration_s for r in records),
        ]
    )
    if session.get("ended_at"):
        origin = session.get("time_origin") or session["started_at"]
        duration = max(
            duration,
            (
                datetime.fromisoformat(session["ended_at"])
                - datetime.fromisoformat(origin)
            ).total_seconds(),
        )
    return dict(session=session, records=records, duration=duration, bounds=bounds)


class HistoryPage(QWidget):
    SESSION_BATCH, EVENT_BATCH = 50, 100

    def __init__(self, db: Database, parent=None, export_dir="data/exports"):
        super().__init__(parent)
        self.db, self.export_dir, self._closing = db, Path(export_dir), False
        self._requests, self._handlers = {}, {}
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(2)
        self._jobs = JobSignals(self)
        self._jobs.done.connect(self._job_done, Qt.QueuedConnection)
        signals = self._decoder_signals = DecoderSignals(self)
        signals.opened.connect(self._video_opened, Qt.QueuedConnection)
        signals.frame.connect(self._video_frame, Qt.QueuedConnection)
        signals.failed.connect(self._video_failed, Qt.QueuedConnection)
        self._decoder = VideoDecoder(signals)
        self._generation = self._epoch = self._query_generation = 0
        self._sid = self._session = self._rec = self._media = None
        self._records, self._events, self._samples, self._sample_times = [], [], [], []
        self._session_nodes, self._date_nodes = {}, {}
        self._filters = {}
        self._session_offset = self._event_page = self._event_total = (
            self._session_total
        ) = 0
        self._pending_event = self._pending_row = None
        self._playing = False
        self._speed = 1.0
        self._position = 0.0
        self._offset = self._cursor_ts = self._session_duration = 0.0
        self._sample_center = None
        self._last_detail = self._pending_position = 0.0
        self._resume_after_seek = False
        self._fullscreen = self._last_requested = None
        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._on_tick)
        self._seek_timer = QTimer(self)
        self._seek_timer.setSingleShot(True)
        self._seek_timer.setInterval(80)
        self._seek_timer.timeout.connect(lambda: self._seek(self.slider.value() / 1000))
        self._build()
        self.refresh_sessions()

    def _build(self):
        self.setObjectName("HistoryWorkspace")
        self.setStyleSheet("""
            QFrame#HistorySurface {background:#161b22;border:1px solid #242c38;border-radius:9px;}
            QLabel#HistoryTitle {font-size:22px;font-weight:600;}
            QLabel#HistorySubtitle {color:#8b949e;font-size:12px;}
            QLabel#HistoryMetric {font-size:15px;font-weight:600;padding:7px 12px;background:#161b22;border:1px solid #242c38;border-radius:7px;}
            QTreeWidget {background:#161b22;border:none;outline:0;}
            QTreeWidget::item {padding:8px 3px;border-radius:5px;}
            QTreeWidget::item:selected {background:#1f3552;color:#e6edf3;}
            QTableWidget {background:#161b22;alternate-background-color:#19212b;border:none;gridline-color:#242c38;}
            QTableWidget::item {padding:6px;}
            QTableWidget::item:selected {background:#1f3552;}
            QHeaderView::section {background:#11161d;color:#8b949e;padding:8px;border:none;}
            QTabWidget::pane {border:1px solid #242c38;border-radius:7px;}
            QTabBar::tab {padding:8px 18px;background:#11161d;color:#8b949e;}
            QTabBar::tab:selected {background:#1b2838;color:#e6edf3;}
            QSplitter::handle {background:#0d1117;}
        """)
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 10)
        root.setSpacing(8)
        header = QHBoxLayout()
        title = QLabel("历史记录")
        title.setObjectName("HistoryTitle")
        header.addWidget(title)
        subtitle = QLabel("查找异常 · 定位录像 · 核对状态")
        subtitle.setObjectName("HistorySubtitle")
        header.addWidget(subtitle)
        header.addStretch()
        self.btn_nav = QPushButton("收起记录")
        self.btn_nav.clicked.connect(self._toggle_navigation)
        header.addWidget(self.btn_nav)
        self.btn_import = QPushButton("打开本地录像")
        self.btn_import.clicked.connect(self._import_video)
        header.addWidget(self.btn_import)
        self.btn_export = QPushButton("导出 ▾")
        menu = QMenu(self.btn_export)
        for text, kind in (
            ("当前筛选的事件 CSV", "filtered"),
            ("当前会话的全部事件 CSV", "session"),
            ("当前会话的指标 CSV", "samples"),
        ):
            menu.addAction(text, lambda checked=False, k=kind: self._export(k))
        self.btn_export.setMenu(menu)
        header.addWidget(self.btn_export)
        root.addLayout(header)
        bar = QHBoxLayout()
        bar.setSpacing(5)
        for text, days in (("今天", 0), ("昨天", 1), ("近7天", 6)):
            button = QPushButton(text)
            button.setMaximumWidth(70)
            button.clicked.connect(lambda checked=False, d=days: self._quick_range(d))
            bar.addWidget(button)
        self.dt_from = QDateEdit(QDate.currentDate().addDays(-6))
        self.dt_to = QDateEdit(QDate.currentDate())
        for edit in (self.dt_from, self.dt_to):
            edit.setCalendarPopup(True)
            edit.setDisplayFormat("yyyy-MM-dd")
            edit.setFixedWidth(116)
        bar.addWidget(self.dt_from)
        bar.addWidget(QLabel("至"))
        bar.addWidget(self.dt_to)
        self.cmb_type = ParameterComboBox()
        self.cmb_type.addItem("全部异常类型", None)
        for kind in EventType:
            self.cmb_type.addItem(EVENT_LABELS[kind], kind.value)
        self.cmb_type.setMaximumWidth(125)
        bar.addWidget(self.cmb_type)
        self.cmb_video = ParameterComboBox()
        for text, value in (
            ("全部记录", None),
            ("含录像", True),
            ("仅监测数据", False),
        ):
            self.cmb_video.addItem(text, value)
        self.cmb_video.setMaximumWidth(115)
        bar.addWidget(self.cmb_video)
        self.search = QLineEdit()
        self.search.setPlaceholderText("会话编号 / 备注 / 文件名")
        self.search.setClearButtonEnabled(True)
        self.search.setMinimumWidth(110)
        self.search.returnPressed.connect(self.refresh_sessions)
        bar.addWidget(self.search, 1)
        self.btn_query = QPushButton("查询")
        self.btn_query.setObjectName("Primary")
        self.btn_query.clicked.connect(self.refresh_sessions)
        bar.addWidget(self.btn_query)
        reset = QPushButton("重置")
        reset.clicked.connect(self._reset_filters)
        bar.addWidget(reset)
        root.addLayout(bar)
        summary = QHBoxLayout()
        self.metric_sessions = QLabel("监测会话  —")
        self.metric_video = QLabel("录像时长  —")
        self.metric_events = QLabel("筛选事件  —")
        for item in (self.metric_sessions, self.metric_video, self.metric_events):
            item.setObjectName("HistoryMetric")
            summary.addWidget(item, 1)
        root.addLayout(summary)
        self.split = QSplitter(Qt.Horizontal)
        self.split.setChildrenCollapsible(False)
        self.navigation = QFrame()
        self.navigation.setObjectName("HistorySurface")
        nl = QVBoxLayout(self.navigation)
        nl.setContentsMargins(9, 8, 9, 8)
        self.lbl_records = QLabel("监测记录 · 按开始日期分组")
        self.lbl_records.setStyleSheet(f"color:{TEXT_DIM};font-size:12px;")
        nl.addWidget(self.lbl_records)
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setIndentation(14)
        self.tree.setMinimumWidth(190)
        self.tree.currentItemChanged.connect(self._tree_selected)
        self.tree.itemExpanded.connect(self._tree_expanded)
        nl.addWidget(self.tree, 1)
        self.btn_more = QPushButton("加载更多记录")
        self.btn_more.clicked.connect(lambda: self._load_sessions(True))
        nl.addWidget(self.btn_more)
        self.navigation.setMinimumWidth(210)
        self.split.addWidget(self.navigation)
        workspace = QWidget()
        wl = QVBoxLayout(workspace)
        wl.setContentsMargins(0, 0, 0, 0)
        wl.setSpacing(5)
        self.lbl_current = QLabel("选择左侧监测会话，或打开本地录像")
        self.lbl_current.setStyleSheet("font-weight:600;font-size:14px;")
        self.lbl_current.setWordWrap(True)
        wl.addWidget(self.lbl_current)
        self._vertical = QSplitter(Qt.Vertical)
        self._vertical.setChildrenCollapsible(False)
        video = QFrame()
        video.setObjectName("HistorySurface")
        vl = QVBoxLayout(video)
        vl.setContentsMargins(8, 7, 8, 7)
        vl.setSpacing(4)
        self.view = PlaybackView()
        self.view.setMinimumSize(260, 145)
        holder = QWidget()
        self._video_holder = holder
        self._video_layout = QVBoxLayout(holder)
        self._video_layout.setContentsMargins(0, 0, 0, 0)
        self._video_layout.addWidget(self.view)
        vl.addWidget(holder, 1)
        controls = QHBoxLayout()
        controls.setSpacing(5)
        self.btn_play = QPushButton("▶ 播放")
        self.btn_play.clicked.connect(self.toggle_play)
        controls.addWidget(self.btn_play)
        self.btn_back = QPushButton("−5秒")
        self.btn_back.clicked.connect(lambda: self._seek(self._position - 5))
        controls.addWidget(self.btn_back)
        self.btn_forward = QPushButton("+5秒")
        self.btn_forward.clicked.connect(lambda: self._seek(self._position + 5))
        controls.addWidget(self.btn_forward)
        self.btn_step_back = QPushButton("‹帧")
        self.btn_step_back.setFixedWidth(48)
        self.btn_step_back.setToolTip("暂停并查看上一帧（逗号键）")
        self.btn_step_back.clicked.connect(lambda: self._step(-1))
        controls.addWidget(self.btn_step_back)
        self.btn_step_forward = QPushButton("帧›")
        self.btn_step_forward.setFixedWidth(48)
        self.btn_step_forward.setToolTip("暂停并查看下一帧（句号键）")
        self.btn_step_forward.clicked.connect(lambda: self._step(1))
        controls.addWidget(self.btn_step_forward)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.sliderPressed.connect(self._scrub_start)
        self.slider.sliderMoved.connect(lambda value: self._seek_timer.start())
        self.slider.sliderReleased.connect(self._scrub_end)
        controls.addWidget(self.slider, 1)
        self.lbl_time = QLabel("00:00 / 00:00")
        self.lbl_time.setStyleSheet(f"color:{TEXT_DIM};font-size:12px;")
        controls.addWidget(self.lbl_time)
        self.cmb_speed = ParameterComboBox()
        for speed in (0.25, 0.5, 1.0, 2.0, 4.0):
            self.cmb_speed.addItem(f"{speed:g}×", speed)
        self.cmb_speed.setCurrentIndex(2)
        self.cmb_speed.setFixedWidth(70)
        self.cmb_speed.currentIndexChanged.connect(self._on_speed)
        controls.addWidget(self.cmb_speed)
        self.btn_full = QPushButton("全屏")
        self.btn_full.clicked.connect(self._toggle_fullscreen)
        controls.addWidget(self.btn_full)
        vl.addLayout(controls)
        self.timeline = EventTimeline()
        self.timeline.seek.connect(self._seek_absolute)
        vl.addWidget(self.timeline)
        self.lbl_values = QLabel(
            "历史采样：姿态 —    EAR —    PERCLOS —    吸烟 —    电话 —"
        )
        self.lbl_values.setStyleSheet(f"color:{TEXT_DIM};font-size:11px;")
        self.lbl_values.setWordWrap(True)
        vl.addWidget(self.lbl_values)
        self._vertical.addWidget(video)
        self.tabs = QTabWidget()
        self.tabs.setMinimumHeight(145)
        self.tabs.currentChanged.connect(self._tab_changed)
        events = QWidget()
        el = QVBoxLayout(events)
        el.setContentsMargins(8, 5, 8, 5)
        el.setSpacing(3)
        row = QHBoxLayout()
        self.cmb_scope = ParameterComboBox()
        self.cmb_scope.addItems(["当前会话事件", "筛选范围内全部事件"])
        self.cmb_scope.currentIndexChanged.connect(self._scope_changed)
        row.addWidget(self.cmb_scope)
        self.btn_prev_event = QPushButton("上一事件")
        self.btn_next_event = QPushButton("下一事件")
        self.btn_prev_event.clicked.connect(lambda: self._adjacent_event(-1))
        self.btn_next_event.clicked.connect(lambda: self._adjacent_event(1))
        row.addWidget(self.btn_prev_event)
        row.addWidget(self.btn_next_event)
        row.addStretch()
        self.lbl_event_count = QLabel("请选择会话")
        row.addWidget(self.lbl_event_count)
        self.btn_prev_page = QPushButton("‹")
        self.btn_next_page = QPushButton("›")
        self.btn_prev_page.clicked.connect(lambda: self._change_event_page(-1))
        self.btn_next_page.clicked.connect(lambda: self._change_event_page(1))
        row.addWidget(self.btn_prev_page)
        row.addWidget(self.btn_next_page)
        el.addLayout(row)
        self.tbl = QTableWidget(0, 5)
        self.tbl.setHorizontalHeaderLabels(
            ["发生时间 / 会话", "异常类型", "持续时间", "规则得分", "事件详情"]
        )
        self.tbl.verticalHeader().hide()
        self.tbl.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tbl.setSelectionMode(QAbstractItemView.SingleSelection)
        self.tbl.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.tbl.setAlternatingRowColors(True)
        self.tbl.setShowGrid(False)
        self.tbl.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.tbl.horizontalHeader().setSectionResizeMode(4, QHeaderView.Stretch)
        self.tbl.verticalHeader().setDefaultSectionSize(34)
        self.tbl.cellClicked.connect(self._table_clicked)
        el.addWidget(self.tbl, 1)
        self.tabs.addTab(events, "异常事件")
        charts = QWidget()
        cl = QVBoxLayout(charts)
        cl.setContentsMargins(8, 5, 8, 5)
        row = QHBoxLayout()
        self.cmb_chart = ParameterComboBox()
        self.cmb_chart.addItems(["头部姿态", "眼部 / 疲劳", "吸烟检测", "打电话检测"])
        self.cmb_chart.currentIndexChanged.connect(self._chart_changed)
        row.addWidget(self.cmb_chart)
        row.addWidget(QLabel("播放位置前后30秒 · 历史采样，不重新运行模型"))
        row.addStretch()
        cl.addLayout(row)
        self.plots = QStackedWidget()
        self._plots = [
            head_curves(60),
            eye_curves(60),
            smoking_curves(60),
            phone_curves(60),
        ]
        for plot in self._plots:
            plot.plot.setMinimumHeight(85)
            plot.plot.setMaximumHeight(2000)
            for curve in plot._curves.values():
                curve.setData([], [], antialias=False)
            self.plots.addWidget(plot)
        cl.addWidget(self.plots, 1)
        self.tabs.addTab(charts, "指标曲线")
        info = QWidget()
        il = QVBoxLayout(info)
        il.setContentsMargins(14, 10, 14, 10)
        self.lbl_info = QLabel("选择记录后显示监测时间、视频信息与定位精度。")
        self.lbl_info.setWordWrap(True)
        self.lbl_info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        il.addWidget(self.lbl_info)
        il.addStretch()
        self.tabs.addTab(info, "会话信息")
        self._vertical.addWidget(self.tabs)
        self._vertical.setStretchFactor(0, 3)
        self._vertical.setStretchFactor(1, 1)
        self._vertical.setSizes([440, 200])
        wl.addWidget(self._vertical, 1)
        footer = QHBoxLayout()
        self.notice = QLabel("监测日期以会话开始日期为准。列表与曲线按需加载。")
        self.notice.setWordWrap(True)
        self.notice.setStyleSheet(f"color:{TEXT_DIM};font-size:11px;")
        footer.addWidget(self.notice, 1)
        self.btn_repair = QPushButton("重新定位文件")
        self.btn_repair.clicked.connect(self._repair_file)
        self.btn_repair.hide()
        footer.addWidget(self.btn_repair)
        wl.addLayout(footer)
        self.split.addWidget(workspace)
        self.split.setStretchFactor(0, 0)
        self.split.setStretchFactor(1, 1)
        self.split.setSizes([255, 1000])
        root.addWidget(self.split, 1)
        self._shortcuts = []
        for key, callback in (
            ("Space", self.toggle_play),
            ("Left", lambda: self._seek(self._position - 5)),
            ("Right", lambda: self._seek(self._position + 5)),
            (",", lambda: self._step(-1)),
            (".", lambda: self._step(1)),
            ("F", self._toggle_fullscreen),
        ):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.WidgetWithChildrenShortcut)
            shortcut.activated.connect(callback)
            self._shortcuts.append(shortcut)
        self.btn_full.setToolTip(
            "F：全屏；空格：播放/暂停；← →：前后5秒；, .：逐帧查看"
        )
        self._enable_media(False)

    def _submit(self, key, operation, handler):
        if self._closing:
            return
        token = self._requests.get(key, 0) + 1
        self._requests[key] = token
        self._handlers[key] = handler
        self._pool.start(
            ReadJob(
                self.db.path,
                key,
                token,
                operation,
                self._jobs,
                lambda: not self._closing and self._requests.get(key) == token,
            )
        )

    @Slot(str, int, object, str)
    def _job_done(self, key, token, data, error):
        if self._closing or self._requests.get(key) != token:
            return
        if key == "export":
            self.btn_export.setEnabled(True)
        if error:
            self.notice.setText(f"操作未完成：{error}")
            if key == "samples":
                self._sample_center = None
            if key == "sessions":
                self.btn_query.setEnabled(True)
                self.btn_more.setEnabled(True)
            if key == "events":
                self.tbl.setEnabled(True)
            return
        self._handlers[key](data)

    def _read_filters(self):
        return dict(
            date_from=self.dt_from.date().toString("yyyy-MM-dd"),
            date_to=self.dt_to.date().toString("yyyy-MM-dd"),
            types=[self.cmb_type.currentData()]
            if self.cmb_type.currentData()
            else None,
            has_recording=self.cmb_video.currentData(),
            search=self.search.text().strip(),
        )

    def _quick_range(self, days):
        today = QDate.currentDate()
        self.dt_from.setDate(today.addDays(-days))
        self.dt_to.setDate(today.addDays(-1) if days == 1 else today)
        self.refresh_sessions()

    def _reset_filters(self):
        self.cmb_type.setCurrentIndex(0)
        self.cmb_video.setCurrentIndex(0)
        self.search.clear()
        self._quick_range(6)

    def refresh_sessions(self):
        if self._closing:
            return
        if self.dt_from.date() > self.dt_to.date():
            self.notice.setText("开始日期不能晚于结束日期。")
            return
        self._filters = self._read_filters()
        self._query_generation += 1
        self._requests["retain-selection"] = (
            self._requests.get("retain-selection", 0) + 1
        )
        self._session_offset = 0
        self._event_page = 0
        self._load_sessions(False)

    def open_from_statistics(self, payload):
        """Apply the statistics scope and select a session, even outside page 1."""
        self._clear_selection()
        self.dt_from.setDate(QDate.fromString(payload["date_from"], "yyyy-MM-dd"))
        self.dt_to.setDate(QDate.fromString(payload["date_to"], "yyyy-MM-dd"))
        self.search.clear()
        self.cmb_video.setCurrentIndex(0)
        self.cmb_type.setCurrentIndex(max(0,self.cmb_type.findData(payload.get("type"))))
        sid = payload.get("session_id")
        self._sid = int(sid) if sid is not None else None
        self.cmb_scope.blockSignals(True)
        self.cmb_scope.setCurrentIndex(0 if sid is not None else 1)
        self.cmb_scope.blockSignals(False)
        self.refresh_sessions()

    def _load_sessions(self, append=False):
        filters = dict(self._filters)
        offset = self._session_offset if append else 0
        self.btn_query.setEnabled(False)
        self.btn_more.setEnabled(False)

        def operation(db):
            return dict(
                sessions=db.history_sessions(
                    limit=self.SESSION_BATCH, offset=offset, **filters
                ),
                summary=db.history_summary(**filters) if not append else None,
            )

        def apply(data):
            self.btn_query.setEnabled(True)
            self.btn_more.setEnabled(True)
            keep = self._sid
            self.tree.blockSignals(True)
            if not append:
                self.tree.clear()
                self._session_nodes.clear()
                self._date_nodes.clear()
            result = data["sessions"]
            self._session_total = result["total"]
            for item in result["rows"]:
                day = item["started_at"][:10]
                if day not in self._date_nodes:
                    group = QTreeWidgetItem([day])
                    group.setForeground(0, QColor(TEXT_DIM))
                    self.tree.addTopLevelItem(group)
                    group.setExpanded(True)
                    self._date_nodes[day] = group
                start = item["started_at"][11:19]
                end = (item["ended_at"] or "")[11:19]
                status = (
                    f"录像 {item['recording_count']}段"
                    if item["recording_count"]
                    else "仅监测数据"
                )
                duration = max(item["recording_s"], item["last_sample_ts"] or 0.0)
                if item["ended_at"]:
                    origin = item.get("time_origin") or item["started_at"]
                    duration = max(
                        duration,
                        (
                            datetime.fromisoformat(item["ended_at"])
                            - datetime.fromisoformat(origin)
                        ).total_seconds(),
                    )
                node = QTreeWidgetItem(
                    [
                        f"#{item['id']}  {start} — {end or '未结束'}\n{clock(duration)} · 异常 {item['event_count']}条 · {status}"
                    ]
                )
                node.setData(0, Qt.UserRole, ("session", item["id"]))
                node.setToolTip(
                    0,
                    f"{item['camera'] or '视频源未记录'}\n{item['note'] or '无备注'}\n异常类型："
                    + (
                        " / ".join(
                            label(kind) for kind in item["event_types"].split(",")
                        )
                        if item["event_types"]
                        else "无异常事件"
                    ),
                )
                self._date_nodes[day].addChild(node)
                self._session_nodes[item["id"]] = node
                if item["recording_count"]:
                    QTreeWidgetItem(node, ["展开查看录像分段…"])
            self._session_offset = offset + len(result["rows"])
            self.tree.blockSignals(False)
            self.btn_more.setVisible(self._session_offset < self._session_total)
            self.lbl_records.setText(
                f"监测记录  {self._session_offset} / {self._session_total}"
            )
            if data["summary"]:
                s = data["summary"]
                self.metric_sessions.setText(f"监测会话  {s['sessions']}")
                self.metric_video.setText(f"录像时长  {clock(s['recording_s'])}")
                self.metric_events.setText(f"筛选事件  {s['events']}")
            if not append:
                if keep in self._session_nodes:
                    self.tree.setCurrentItem(self._session_nodes[keep])
                elif keep is not None:

                    def retain(result):
                        if self._sid != keep:
                            return
                        if result["rows"]:
                            # A selected session may be outside the first page.
                            if self._session is None:
                                self._select_session(keep)
                        else:
                            self._clear_selection()
                            self._load_events()

                    self._submit(
                        "retain-selection",
                        lambda db: db.history_sessions(session_id=keep, **filters),
                        retain,
                    )
                elif result["rows"] and self.isVisible():
                    self.tree.setCurrentItem(
                        self._session_nodes[result["rows"][0]["id"]]
                    )
                else:
                    self._clear_selection()
                self._load_events()
                self.notice.setText(
                    "未找到符合条件的记录，请调整日期或筛选条件。"
                    if not self._session_total
                    else "按会话选择录像；点击事件打开对应分段，并预留最多3秒前情。"
                )

        self._submit("sessions", operation, apply)

    def _tree_selected(self, item, previous=None):
        data = item.data(0, Qt.UserRole) if item else None
        if not data:
            return
        if data[0] == "session":
            self._select_session(data[1])
        elif data[0] == "recording":
            record = data[1]
            self._pending_event = None
            if self._sid != record.session_id:
                self._select_session(record.session_id, record=record)
            else:
                self._open_video(record.path, record)

    def _tree_expanded(self, item):
        data = item.data(0, Qt.UserRole)
        if not data or data[0] != "session":
            return
        sid = data[1]
        generation = self._query_generation
        self._submit(
            f"tree-{sid}",
            lambda db: db.recordings_for_session(sid),
            lambda records: (
                self._populate_segments(sid, records)
                if generation == self._query_generation
                else None
            ),
        )

    def _populate_segments(self, sid, records):
        node = self._session_nodes.get(sid)
        if node is None:
            return
        node.takeChildren()
        for number, record in enumerate(records, 1):
            child = QTreeWidgetItem(
                [
                    f"分段 {number} · {clock(record.start_ts)} · {clock(record.duration_s)}"
                ]
            )
            child.setData(0, Qt.UserRole, ("recording", record))
            child.setToolTip(0, record.path)
            node.addChild(child)

    def _clear_selection(self):
        self._sid = self._session = None
        self._records = []
        self._session_duration = 0.0
        self._pending_event = None
        self._requests["session"] = self._requests.get("session", 0) + 1
        self._clear_video("选择左侧监测会话，或打开本地录像")
        self.lbl_current.setText("选择监测会话，查看录像与异常事件")
        self.lbl_info.setText("尚未选择监测会话。")

    def _select_session(self, sid, event=None, record=None):
        self._sid = int(sid)
        self.tree.blockSignals(True)
        node = self._session_nodes.get(sid)
        if node is not None:
            self.tree.setCurrentItem(node)
            self.tree.scrollToItem(node)
        else:
            self.tree.setCurrentItem(None)
            self.tree.clearSelection()
        self.tree.blockSignals(False)
        self._pending_event = event
        self._clear_video("正在加载监测会话…")
        self.lbl_current.setText(f"监测会话 #{sid} · 正在加载…")
        if self.cmb_scope.currentIndex() == 0:
            self._event_page = 0
            self._load_events()

        def apply(data):
            if self._sid != sid:
                return
            self._session = data["session"]
            self._records = data["records"]
            self._session_duration = data["duration"]
            self._populate_segments(sid, self._records)
            item = self._session
            self.lbl_current.setText(
                f"会话 #{sid}  ·  {item['started_at'].replace('T', ' ')[:19]}  ·  {clock(self._session_duration)}"
            )
            self._update_info()
            if event is not None:
                self._open_for_event(event)
            elif record is not None:
                self._open_video(record.path, record)
            elif self._records:
                self._open_video(self._records[0].path, self._records[0])
            else:
                self._show_data_only("该会话未保存录像，可查看事件与历史指标。", 0.0)

        self._submit("session", lambda db: session_payload(db, sid), apply)

    def _scope_changed(self, *args):
        self._event_page = 0
        self._load_events()

    def _load_events(self):
        sid = self._sid if self.cmb_scope.currentIndex() == 0 else None
        if sid is None and self.cmb_scope.currentIndex() == 0:
            self._requests["events"] = self._requests.get("events", 0) + 1
            self._events = []
            self._event_total = 0
            self.tbl.setRowCount(0)
            self.tbl.setEnabled(True)
            self.lbl_event_count.setText("请选择会话，或查看全部事件")
            self._set_page_buttons()
            return
        filters = dict(self._filters)
        offset = self._event_page * self.EVENT_BATCH
        self.tbl.setEnabled(False)

        def apply(result):
            self.tbl.setEnabled(True)
            self._events = result["rows"]
            self._event_total = result["total"]
            self.tbl.setRowCount(len(self._events))
            for i, event in enumerate(self._events):
                values = [
                    f"{absolute_time(event['session_started_at'], event['start_ts'])}  / #{event['session_id']}",
                    label(event["type"]),
                    f"{event['duration_s']:.1f}秒",
                    f"{event['score']:.2f}",
                    event["detail"] or "—",
                ]
                for j, value in enumerate(values):
                    cell = QTableWidgetItem(value)
                    cell.setToolTip(event["detail"] or value)
                    if j == 1:
                        cell.setForeground(QColor(COLORS.get(event["type"], TEXT)))
                    self.tbl.setItem(i, j, cell)
            pages = max(1, math.ceil(self._event_total / self.EVENT_BATCH))
            self.lbl_event_count.setText(
                f"{self._event_total}条 · {self._event_page + 1}/{pages}页"
            )
            self._set_page_buttons()
            if self._pending_row is not None and self._events:
                row = 0 if self._pending_row == "first" else len(self._events) - 1
                self._pending_row = None
                self.tbl.selectRow(row)
                self._locate_event(self._events[row])
            elif self._pending_event:
                for row, event in enumerate(self._events):
                    if event["id"] == self._pending_event["id"]:
                        self.tbl.selectRow(row)
                        break

        self._submit(
            "events",
            lambda db: db.history_events(
                session_id=sid, limit=self.EVENT_BATCH, offset=offset, **filters
            ),
            apply,
        )

    def _set_page_buttons(self):
        self.btn_prev_page.setEnabled(self._event_page > 0)
        self.btn_next_page.setEnabled(
            (self._event_page + 1) * self.EVENT_BATCH < self._event_total
        )
        self.btn_prev_event.setEnabled(self._event_total > 0)
        self.btn_next_event.setEnabled(self._event_total > 0)

    def _change_event_page(self, direction):
        page = self._event_page + direction
        if 0 <= page and page * self.EVENT_BATCH < self._event_total:
            self._event_page = page
            self._load_events()

    def _adjacent_event(self, direction):
        row = self.tbl.currentRow()
        target = (
            row + direction
            if row >= 0
            else (0 if direction > 0 else len(self._events) - 1)
        )
        if 0 <= target < len(self._events):
            self.tbl.selectRow(target)
            self._locate_event(self._events[target])
        elif (
            direction > 0
            and (self._event_page + 1) * self.EVENT_BATCH < self._event_total
        ):
            self._pending_row = "first"
            self._change_event_page(1)
        elif direction < 0 and self._event_page > 0:
            self._pending_row = "last"
            self._change_event_page(-1)

    def _table_clicked(self, row, column=0):
        if 0 <= row < len(self._events):
            self._locate_event(self._events[row])

    def _locate_event(self, event):
        self._pending_event = event
        if self._sid != event["session_id"] or self._session is None:
            self._select_session(event["session_id"], event=event)
        else:
            self._open_for_event(event)

    def _open_for_event(self, event):
        timestamp = float(event["start_ts"])
        record = next(
            (
                r
                for r in reversed(self._records)
                if r.start_ts <= timestamp < r.start_ts + r.duration_s
            ),
            None,
        )
        if record is None:
            self._show_data_only(
                "该事件时段没有对应录像，已定位历史指标；不会跳到其他时段的视频。",
                timestamp,
            )
            return
        position = max(0.0, timestamp - record.start_ts - 3.0)
        if self._rec and self._rec.id == record.id and self._media is not None:
            self._seek(position)
        else:
            self._open_video(record.path, record, position)
        self.notice.setText(
            f"{label(event['type'])} · {absolute_time(event['session_started_at'], timestamp)} · 持续{event['duration_s']:.1f}秒；预留最多3秒前情。"
            + (" 旧录像定位为近似值。" if record.timebase != "session_cfr" else "")
        )

    def _clear_video(self, text):
        if self._fullscreen is not None:
            self._fullscreen.close()
        self._pause()
        self._seek_timer.stop()
        self._generation += 1
        self._epoch += 1
        self._decoder.open(None, self._generation)
        self._media = self._rec = None
        self._offset = self._position = self._cursor_ts = 0.0
        self._samples = []
        self._sample_times = []
        self._sample_center = None
        self._last_requested = None
        for key in ("samples", "timeline"):
            self._requests[key] = self._requests.get(key, 0) + 1
        self.view.clear()
        self.view.set_placeholder(text)
        self.btn_repair.hide()
        self._enable_media(False)
        self.slider.setRange(0, 0)
        self.lbl_time.setText("00:00 / 00:00")
        self.lbl_values.setText(
            "历史采样：姿态 —    EAR —    PERCLOS —    吸烟 —    电话 —"
        )
        for plot in self._plots:
            plot.clear()
            plot.set_vline(None)
        self.timeline.set_data(0, 1, [])
        self._preview_mode(compact=True)

    def _preview_mode(self, compact):
        # Data-only history gives the space back to its events and charts.
        self.view.setMinimumHeight(54 if compact else 145)
        self.view.setMaximumHeight(80 if compact else 16777215)
        self._video_holder.setMaximumHeight(80 if compact else 16777215)
        self._vertical.setSizes([230, 400] if compact else [440, 200])

    def _open_video(self, path, rec=None, position=0.0):
        self._clear_video("正在打开录像…")
        self._preview_mode(compact=False)
        self._rec = rec
        self._offset = float(rec.start_ts) if rec else 0.0
        self._pending_position = max(0.0, position)
        if rec is None:
            self.tree.blockSignals(True)
            self.tree.setCurrentItem(None)
            self.tree.clearSelection()
            self.tree.blockSignals(False)
            self._sid = self._session = None
            self._records = []
            self._session_duration = 0.0
            self._pending_event = None
            for key in ("session", "events"):
                self._requests[key] = self._requests.get(key, 0) + 1
            self._events = []
            self._event_total = 0
            self.tbl.setRowCount(0)
            self.tbl.setEnabled(True)
            self._set_page_buttons()
            self.lbl_event_count.setText("外部录像无关联事件")
            self.lbl_current.setText(f"本地录像 · {Path(path).name}")
            self.lbl_info.setText("本地外部录像，无关联监测数据或事件。")
        self._decoder.open(str(path), self._generation)

    @Slot(object)
    def _video_opened(self, info):
        if self._closing or info["generation"] != self._generation:
            return
        self._media = info
        self._enable_media(True)
        self.slider.setRange(
            0, max(0, round((info["duration"] - 1 / info["fps"]) * 1000))
        )
        self._pending_position = min(
            self._pending_position, max(0.0, info["duration"] - 1 / info["fps"])
        )
        if self._rec:
            self.notice.setText(
                "按采集时间重采样的录像；短缺帧可能重复上一帧，超过500毫秒的中断另起分段。"
                if self._rec.timebase == "session_cfr"
                else "旧录像未保存逐帧时间信息，事件与视频定位为近似值；原始文件保持不变。"
            )
            self._load_timeline(self._offset, self._offset + info["duration"])
        else:
            self.timeline.set_data(0, info["duration"], [])
            self.notice.setText(
                "本地录像仅回放，不自动推理；空格播放，方向键前后5秒，逗号/句号逐帧。"
            )
        self._update_info()
        self._seek(self._pending_position)

    @Slot(object)
    def _video_failed(self, error):
        if (
            self._closing
            or error["generation"] != self._generation
            or ("epoch" in error and error["epoch"] != self._epoch)
        ):
            return
        self._pause()
        self._media = None
        self.view.clear()
        self.view.set_placeholder(error["message"])
        self._enable_media(False)
        self.notice.setText(error["message"])
        self._preview_mode(compact=True)
        self.btn_repair.setVisible(self._rec is not None)
        if self._sid is not None:
            timestamp = (
                self._pending_event["start_ts"]
                if self._pending_event
                else (self._rec.start_ts if self._rec else 0.0)
            )
            self._data_position(timestamp)
            self._load_timeline(0, self._session_duration)

    @Slot(object)
    def _video_frame(self, result):
        if (
            self._closing
            or self._media is None
            or result["generation"] != self._generation
            or result["epoch"] != self._epoch
        ):
            return
        self.view.set_image(result["image"])
        self._position = result["position"]
        self._cursor_ts = self._offset + self._position
        self.slider.blockSignals(True)
        self.slider.setValue(round(self._position * 1000))
        self.slider.blockSignals(False)
        self.lbl_time.setText(
            f"{clock(self._position)} / {clock(self._media['duration'])}"
        )
        self.timeline.set_position(self._cursor_ts)
        if time.monotonic() - self._last_detail > 0.4:
            self._last_detail = time.monotonic()
            self._update_details()

    def _enable_media(self, enabled):
        for control in (
            self.btn_play,
            self.cmb_speed,
            self.btn_full,
            self.btn_step_back,
            self.btn_step_forward,
        ):
            control.setEnabled(enabled)
        self.btn_back.setEnabled(enabled or self._sid is not None)
        self.btn_forward.setEnabled(enabled or self._sid is not None)
        self.slider.setEnabled(enabled or self._sid is not None)

    def toggle_play(self):
        if self._media is None:
            return
        if self._playing:
            self._pause()
        else:
            if self._position >= self._media["duration"] - 1 / self._media["fps"]:
                self._seek(0.0)
            self._play_anchor = time.monotonic()
            self._play_position = self._position
            self._playing = True
            self.btn_play.setText("⏸ 暂停")
            self._timer.start()

    def _pause(self):
        self._playing = False
        self._timer.stop()
        if hasattr(self, "btn_play"):
            self.btn_play.setText("▶ 播放")

    def _on_tick(self):
        if not self._playing or self._media is None:
            return
        desired = (
            self._play_position + (time.monotonic() - self._play_anchor) * self._speed
        )
        self._request_frame(
            min(desired, max(0.0, self._media["duration"] - 1 / self._media["fps"]))
        )
        if desired >= self._media["duration"]:
            self._pause()

    def _request_frame(self, position):
        if self._media is None:
            return
        key = (self._generation, self._epoch, int(round(position * self._media["fps"])))
        if key != self._last_requested:
            self._last_requested = key
            self._decoder.request(self._generation, self._epoch, position)

    def _seek(self, seconds):
        if self._media is None:
            if self._sid is not None:
                self._data_position(max(0.0, min(self._session_duration, seconds)))
            return
        self._position = max(
            0.0, min(self._media["duration"] - 1 / self._media["fps"], float(seconds))
        )
        self._epoch += 1
        self._cursor_ts = self._offset + self._position
        self._last_detail = 0.0
        if self._playing:
            self._play_anchor = time.monotonic()
            self._play_position = self._position
        self._request_frame(self._position)
        self._update_details()

    def _seek_absolute(self, seconds):
        if self._media is None:
            self._data_position(seconds)
        else:
            self._seek(seconds - self._offset)

    def _step(self, direction):
        if self._media is not None:
            self._pause()
            self._seek(self._position + direction / self._media["fps"])

    def _on_speed(self, index):
        self._speed = float(self.cmb_speed.itemData(index) or 1.0)
        if self._playing:
            self._play_anchor = time.monotonic()
            self._play_position = self._position

    def _scrub_start(self):
        self._resume_after_seek = self._playing
        self._pause()

    def _scrub_end(self):
        self._seek_timer.stop()
        self._seek(self.slider.value() / 1000)
        if self._resume_after_seek and self._media is not None:
            self.toggle_play()
        self._resume_after_seek = False

    def _show_data_only(self, message, timestamp):
        self._clear_video(message)
        self._enable_media(False)
        self._data_position(timestamp)
        self._load_timeline(0, self._session_duration)
        self.notice.setText(message)

    def _data_position(self, timestamp):
        self._cursor_ts = max(0.0, min(self._session_duration, float(timestamp)))
        self._position = self._cursor_ts
        self.slider.setRange(0, max(0, round(self._session_duration * 1000)))
        self.slider.setValue(round(self._cursor_ts * 1000))
        self.lbl_time.setText(
            f"{clock(self._cursor_ts)} / {clock(self._session_duration)}"
        )
        self.timeline.set_position(self._cursor_ts)
        self._update_details()

    def _load_timeline(self, start, end):
        sid = self._sid
        if sid is None:
            return
        types = self._filters.get("types")

        def apply(result):
            self.timeline.set_data(start, end, result["rows"])
            self.timeline.set_position(self._cursor_ts)
            if result["total"] > len(result["rows"]):
                self.notice.setText(
                    f"当前时间轴有{result['total']}条事件，显示前5000条；事件表可分页查看全部。"
                )

        self._submit(
            "timeline",
            lambda db: db.history_events(
                session_id=sid, types=types, ts_from=start, ts_to=end, limit=5000
            ),
            apply,
        )

    def _update_details(self):
        if self._sid is None:
            return
        timestamp, sid = self._cursor_ts, self._sid
        if self._sample_center is None or abs(timestamp - self._sample_center) > 20:
            self._sample_center = timestamp

            def apply(rows):
                self._samples = rows
                self._sample_times = [r["ts"] for r in rows]
                self._render_details()

            self._submit(
                "samples",
                lambda db: db.query_samples(
                    session_id=sid,
                    ts_from=max(0, timestamp - 35),
                    ts_to=timestamp + 35,
                    limit=5000,
                ),
                apply,
            )
        else:
            self._render_details()

    def _current_sample(self):
        index = bisect.bisect_right(self._sample_times, self._cursor_ts + 1e-6) - 1
        return (
            self._samples[index]
            if index >= 0 and self._cursor_ts - self._sample_times[index] <= 1.0
            else None
        )

    def _render_details(self):
        sample = self._current_sample()

        def number(key, precision=2):
            value = sample.get(key) if sample else None
            if sample and (
                (key.startswith("head_") and sample.get("head_state") == "unknown")
                or (key in ("ear", "perclos") and sample.get("eye_state") == "unknown")
            ):
                value = None
            return (
                f"{value:.{precision}f}"
                if value is not None and math.isfinite(value)
                else "—"
            )

        pose = (
            f"Yaw {number('head_yaw', 1)}° / Pitch {number('head_pitch', 1)}°"
            if sample and sample.get("head_state") != "unknown"
            else "姿态未知"
        )
        names = {
            "unknown": "未知",
            "not_ready": "未就绪",
            "suspected": "疑似吸烟",
            "calling": "疑似通话",
            "normal": "正常",
            "absent": "未检出",
            "present": "检出目标",
            "holding": "手持手机",
            "viewing": "查看手机",
            "hand_to_mouth": "手靠近嘴部",
        }
        state = lambda key: (
            names.get(sample.get(key), sample.get(key, "未知")) if sample else "未知"
        )
        self.lbl_values.setText(
            f"历史采样：{pose}    EAR {number('ear')}    PERCLOS {number('perclos')}    吸烟 {state('smoking_state')}    电话 {state('phone_state')}"
            + ("  · 此处无有效采样" if sample is None else "")
        )
        if self.tabs.currentIndex() == 1 and self.isVisible():
            self._render_plot()

    def _chart_changed(self, index):
        self.plots.setCurrentIndex(index)
        self._render_details()

    def _tab_changed(self, index):
        if index == 1:
            self._update_details()

    def _render_plot(self):
        index = self.cmb_chart.currentIndex()
        plot = self._plots[index]
        if not self._samples:
            plot.clear()
            plot.set_vline(self._cursor_ts)
            return
        keys = [
            ("head_yaw", "head_pitch", "head_roll"),
            ("ear", "perclos", "eye_state"),
            ("smoking_score", "smoking_state"),
            ("phone_score", "phone_state"),
        ][index]
        destinations = [
            ("yaw", "pitch", "roll"),
            ("ear", "perclos", "closed"),
            ("score", "state"),
            ("score", "state"),
        ][index]
        series = {}
        for source, destination in zip(keys, destinations):
            values = []
            for item in self._samples:
                value = item.get(source)
                invalid = (
                    item.get("head_state") == "unknown"
                    if index == 0
                    else item.get("eye_state") == "unknown"
                    if index == 1
                    else item.get("smoking_state" if index == 2 else "phone_state")
                    in ("unknown", "not_ready")
                )
                if source.endswith("state"):
                    value = (
                        np.nan
                        if value in (None, "unknown", "not_ready")
                        else float(value in ("closed", "suspected", "calling"))
                    )
                values.append(value if value is not None and not invalid else np.nan)
            series[destination] = values
        plot.extend(self._sample_times, series)
        current = self._current_sample()
        plot._latest = {}
        if current is not None:
            idx = self._samples.index(current)
            plot._latest = {
                key: values[idx]
                for key, values in series.items()
                if np.isfinite(values[idx])
            }
        for key, widget in plot._value_labels.items():
            spec = next(s for s in plot.specs if s.key == key)
            widget.setText(
                f"{spec.name} {plot._latest[key]:.2f}"
                if key in plot._latest
                else f"{spec.name} —"
            )
        plot.refresh(self._cursor_ts + 30)
        plot.set_vline(self._cursor_ts)

    def _update_info(self):
        session = self._session
        if session is None:
            if self._media:
                self.lbl_info.setText(
                    f"外部录像 · {self._media['width']}×{self._media['height']} · {self._media['fps']:.2f} FPS\n无关联事件或历史指标，不自动重新分析。"
                )
            return
        text = f"监测会话 #{session['id']}\n开始：{session['started_at']}    结束：{session['ended_at'] or '未结束'}\n视频源：{session['camera'] or '未记录'}\n备注：{session['note'] or '无'}\n录像：{len(self._records)}段；超过1秒没有历史采样时显示未知。"
        if self._rec:
            text += f"\n当前文件：{self._rec.path}\n定位精度：" + (
                "按采集时间重采样，短缺帧保留前帧"
                if self._rec.timebase == "session_cfr"
                else "旧录像近似定位，原始文件未改变"
            )
        self.lbl_info.setText(text)

    def _import_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "打开本地录像",
            str(Path("data/recordings").resolve()),
            "视频 (*.mp4 *.avi *.mov *.mkv)",
        )
        if path:
            self._open_video(path)

    def _repair_file(self):
        rec = self._rec
        if rec is None:
            return
        path, _ = QFileDialog.getOpenFileName(
            self,
            "重新定位原录像文件",
            str(Path(rec.path).parent),
            "视频 (*.mp4 *.avi *.mov *.mkv)",
        )
        if not path:
            return

        def operation(db):
            cap = cv2.VideoCapture(path)
            try:
                if not cap.isOpened():
                    raise ValueError("所选录像无法打开，未更改关联")
                if (
                    abs(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - rec.frames) > 1
                    or abs(cap.get(cv2.CAP_PROP_FPS) - rec.fps) > 0.1
                    or int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) != rec.width
                    or int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) != rec.height
                ):
                    raise ValueError(
                        "帧数、帧率或分辨率不匹配，请选择原录像文件；未更改关联"
                    )
            finally:
                cap.release()
            self.db.relocate_recording(rec.id, str(Path(path).resolve()))
            return str(Path(path).resolve())

        def apply(result):
            rec.path = result
            if self._sid == rec.session_id:
                for item in self._records:
                    if item.id == rec.id:
                        item.path = result
                self._populate_segments(self._sid, self._records)
            if self._rec and self._rec.id == rec.id:
                self._open_video(result, rec)

        self._submit("repair", operation, apply)

    def _export(self, kind):
        if kind != "filtered" and self._sid is None:
            self.notice.setText("请先选择一个监测会话。")
            return
        name = f"{'samples' if kind == 'samples' else 'events'}_{datetime.now():%Y%m%d_%H%M%S}.csv"
        path, _ = QFileDialog.getSaveFileName(
            self, "导出历史记录 CSV", str(self.export_dir / name), "CSV (*.csv)"
        )
        if not path:
            return
        filters = dict(self._filters) if kind == "filtered" else {}
        sid = self._sid if kind != "filtered" else None
        self.btn_export.setEnabled(False)
        self.notice.setText("正在导出完整结果，界面仍可操作…")

        def operation(db):
            count = offset = 0
            descriptor, temporary_name = tempfile.mkstemp(
                dir=Path(path).parent,
                prefix="." + Path(path).name + ".",
                suffix=".part",
            )
            os.close(descriptor)
            temporary = Path(temporary_name)
            db._conn.execute("BEGIN")
            try:
                with temporary.open("w", newline="", encoding="utf-8-sig") as stream:
                    writer = csv.writer(stream)
                    columns = [
                        "ts",
                        "head_yaw",
                        "head_pitch",
                        "head_roll",
                        "head_state",
                        "ear",
                        "perclos",
                        "eye_state",
                        "closed_s",
                        "fatigue_score",
                        "smoking_state",
                        "smoking_score",
                        "phone_state",
                        "phone_score",
                    ]
                    writer.writerow(
                        ["会话ID", *columns]
                        if kind == "samples"
                        else [
                            "会话ID",
                            "事件ID",
                            "发生时间",
                            "类型",
                            "开始秒",
                            "结束秒",
                            "持续秒",
                            "规则得分",
                            "详情",
                        ]
                    )
                    while True:
                        if self._closing:
                            raise RuntimeError("导出已随窗口关闭取消")
                        rows = (
                            db.query_samples(session_id=sid, limit=1000, offset=offset)
                            if kind == "samples"
                            else db.history_events(
                                session_id=sid, limit=1000, offset=offset, **filters
                            )["rows"]
                        )
                        if not rows:
                            break
                        for item in rows:
                            values = (
                                [item["session_id"], *[item.get(c) for c in columns]]
                                if kind == "samples"
                                else [
                                    item["session_id"],
                                    item["id"],
                                    absolute_time(
                                        item["session_started_at"], item["start_ts"]
                                    ),
                                    label(item["type"]),
                                    item["start_ts"],
                                    item["end_ts"],
                                    item["duration_s"],
                                    item["score"],
                                    item["detail"],
                                ]
                            )
                            writer.writerow(
                                [
                                    ("'" + v)
                                    if isinstance(v, str)
                                    and v.startswith(("=", "+", "-", "@"))
                                    else v
                                    for v in values
                                ]
                            )
                        count += len(rows)
                        offset += len(rows)
                os.replace(temporary, path)
            finally:
                if temporary.exists():
                    temporary.unlink()
            return count

        self._submit(
            "export",
            operation,
            lambda count: self.notice.setText(f"已导出{count}行：{path}"),
        )

    def _toggle_navigation(self):
        visible = self.navigation.isVisible()
        self.navigation.setVisible(not visible)
        self.btn_nav.setText("展开记录" if visible else "收起记录")

    def _toggle_fullscreen(self):
        if self._fullscreen is not None:
            self._fullscreen.close()
            return
        if self._media is None:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("录像回放 · Esc退出全屏")
        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.view)
        self.view.set_hint("Esc 退出全屏")
        self._fullscreen = dialog
        dialog._history_shortcuts = []
        for key, callback in (
            ("Space", self.toggle_play),
            ("Left", lambda: self._seek(self._position - 5)),
            ("Right", lambda: self._seek(self._position + 5)),
            (",", lambda: self._step(-1)),
            (".", lambda: self._step(1)),
            ("F", self._toggle_fullscreen),
        ):
            shortcut = QShortcut(QKeySequence(key), dialog)
            shortcut.activated.connect(callback)
            dialog._history_shortcuts.append(shortcut)

        def restore(*args):
            self._video_layout.addWidget(self.view)
            self.view.set_hint("")
            self._fullscreen = None
            dialog.deleteLater()

        dialog.finished.connect(restore)
        dialog.showFullScreen()

    def hideEvent(self, event):
        if not self._closing and isValid(self._timer) and isValid(self.btn_play):
            self._pause()
            if isValid(self._seek_timer):
                self._seek_timer.stop()
        super().hideEvent(event)

    def shutdown(self):
        if self._closing:
            return
        self._closing = True
        self._pause()
        self._seek_timer.stop()
        if self._fullscreen is not None:
            self._fullscreen.close()
        self._pool.clear()
        self._pool.waitForDone(3000)
        self._decoder.shutdown()


__all__ = ["HistoryPage"]

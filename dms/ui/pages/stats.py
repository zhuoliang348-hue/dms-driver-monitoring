"""Statistics workspace: scope, overview, trends, observation quality and history."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QDate, Qt, QThreadPool, Signal, Slot
from PySide6.QtGui import QColor, QCursor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMenu,
    QPushButton,
    QScrollArea,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
    QToolTip,
)

from ...storage.db import Database
from ...storage.statistics import KINDS, build_statistics, export_statistics
from ..history_support import COLORS, JobSignals, ReadJob, clock, label
from ..theme import ACCENT, PANEL, TEXT_DIM, WARN
from ..widgets.parameter_inputs import ParameterComboBox, ParameterDateEdit


def duration(seconds):
    if seconds is None:
        return "—"
    if seconds < 60:
        return f"{seconds:.1f}秒"
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}小时{minutes:02d}分" if hours else f"{minutes}分{secs:02d}秒"


class StatsPage(QWidget):
    history_requested = Signal(object)
    PAGE_SIZE = 10

    def __init__(
        self, db: Database, export_dir="data/exports", parent=None, perclos_alarm=0.30
    ):
        super().__init__(parent)
        self.db = db
        self.export_dir = Path(export_dir)
        self._reference = float(perclos_alarm)
        self._report = None
        self._session_rows = []
        self._page = 0
        self._closing = False
        self._plot_dirty = True
        self._requests = {}
        self._handlers = {}
        self._hover_key = None
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(2)
        self._signals = JobSignals(self)
        self._signals.done.connect(self._done, Qt.QueuedConnection)
        self._build()
        self.refresh()

    def _build(self):
        self.setObjectName("StatisticsWorkspace")
        self.setStyleSheet("""
            QLabel {background:transparent;}
            QFrame#StatsSurface {background:#161b22;border:1px solid #242c38;border-radius:8px;}
            QLabel#StatsTitle {font-size:22px;font-weight:600;}
            QLabel#StatsCaption {color:#8b949e;font-size:12px;}
            QLabel#StatsNumber {font-size:24px;font-weight:600;color:#e6edf3;}
            QTableWidget {background:#161b22;alternate-background-color:#19212b;border:1px solid #242c38;border-radius:7px;}
            QTableWidget::item {padding:5px;}
            QTableWidget::item:selected {background:#1f3552;}
            QHeaderView::section {background:#11161d;color:#8b949e;padding:8px;border:none;}
            QTabWidget::pane {border:1px solid #242c38;border-radius:7px;background:#161b22;}
            QTabBar::tab {padding:9px 20px;color:#8b949e;}
            QTabBar::tab:selected {background:#1b2838;color:#e6edf3;}
        """)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        outer.addWidget(self.scroll)
        body = QWidget()
        root = QVBoxLayout(body)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(9)
        self.scroll.setWidget(body)
        header = QHBoxLayout()
        title = QLabel("数据统计")
        title.setObjectName("StatsTitle")
        header.addWidget(title)
        sub = QLabel("总体情况 · 异常分布 · 会话追溯")
        sub.setObjectName("StatsCaption")
        header.addWidget(sub)
        header.addStretch()
        self.btn_csv = QPushButton("导出 ▾")
        menu = QMenu(self.btn_csv)
        for text, kind in (
            ("当前统计摘要 CSV", "summary"),
            ("当前日期范围全部事件 CSV", "events"),
            ("当前会话筛选（全部页）CSV", "sessions"),
        ):
            menu.addAction(text, lambda checked=False, k=kind: self._export(k))
        self.btn_csv.setMenu(menu)
        self.btn_csv.setEnabled(False)
        header.addWidget(self.btn_csv)
        root.addLayout(header)
        query = QHBoxLayout()
        query.setSpacing(6)
        for text, days in (("今天", 0), ("近7天", 6), ("近30天", 29)):
            button = QPushButton(text)
            button.clicked.connect(lambda checked=False, d=days: self._quick_range(d))
            query.addWidget(button)
        query.addWidget(QLabel("监测开始日期"))
        self.dt_from = ParameterDateEdit(QDate.currentDate().addDays(-6))
        self.dt_to = ParameterDateEdit(QDate.currentDate())
        for edit in (self.dt_from, self.dt_to):
            edit.setCalendarPopup(True)
            edit.setDisplayFormat("yyyy-MM-dd")
            edit.setFixedWidth(117)
            edit.dateChanged.connect(self._pending_changed)
        query.addWidget(self.dt_from)
        query.addWidget(QLabel("至"))
        query.addWidget(self.dt_to)
        self.btn_refresh = QPushButton("统计")
        self.btn_refresh.setObjectName("Primary")
        self.btn_refresh.clicked.connect(self.refresh)
        query.addWidget(self.btn_refresh)
        reset = QPushButton("重置")
        reset.clicked.connect(self._reset)
        query.addWidget(reset)
        query.addStretch()
        root.addLayout(query)
        self.status = QLabel("正在读取统计数据…")
        self.status.setObjectName("StatsCaption")
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.PlainText)
        root.addWidget(self.status)
        cards = QHBoxLayout()
        self.kpi = {}
        for key, title, note in (
            ("monitor_s", "监测时长", "各会话时长合计"),
            ("sessions", "监测会话数", "完整日期范围"),
            ("events", "异常事件数", "系统已记录的事件"),
            ("affected_sessions", "涉及异常的会话", "至少记录一次异常"),
        ):
            frame = QFrame()
            frame.setObjectName("StatsSurface")
            layout = QVBoxLayout(frame)
            layout.setContentsMargins(12, 8, 12, 8)
            layout.setSpacing(2)
            caption = QLabel(title)
            caption.setObjectName("StatsCaption")
            value = QLabel("—")
            value.setObjectName("StatsNumber")
            hint = QLabel(note)
            hint.setObjectName("StatsCaption")
            for widget in (caption, value, hint):
                layout.addWidget(widget)
            self.kpi[key] = value
            cards.addWidget(frame, 1)
        root.addLayout(cards)
        self.tabs = QTabWidget()
        self.tabs.currentChanged.connect(self._tab_changed)
        self._plots = []
        self._proxies = []
        overview = QWidget()
        ol = QVBoxLayout(overview)
        ol.setContentsMargins(10, 8, 10, 8)
        row = QHBoxLayout()
        self.cmb_measure = ParameterComboBox()
        self.cmb_measure.addItems(["发生次数", "分类累计时长"])
        self.cmb_measure.currentIndexChanged.connect(self._invalidate_plot)
        row.addWidget(self.cmb_measure)
        row.addWidget(QLabel("点击条形筛选下方会话 · 悬停查看数值"))
        row.addStretch()
        ol.addLayout(row)
        self.plot_count = self._new_plot()
        self.plot_count.showGrid(x=False, y=False)
        self.plot_count.getViewBox().invertY(True)
        ol.addWidget(self.plot_count)
        self.overview_note = QLabel("")
        self.overview_note.setObjectName("StatsCaption")
        self.overview_note.setWordWrap(True)
        ol.addWidget(self.overview_note)
        self.tabs.addTab(overview, "异常概览")
        trend = QWidget()
        tl = QVBoxLayout(trend)
        tl.setContentsMargins(10, 8, 10, 8)
        row = QHBoxLayout()
        self.cmb_trend = ParameterComboBox()
        self.cmb_trend.addItem("全部异常类型", None)
        for kind in KINDS:
            self.cmb_trend.addItem(label(kind), kind)
        self.cmb_trend.currentIndexChanged.connect(self._invalidate_plot)
        row.addWidget(self.cmb_trend)
        row.addWidget(QLabel("按监测开始日期归属；跨日会话归入开始日"))
        row.addStretch()
        tl.addLayout(row)
        self.plot_trend = self._new_plot()
        self.plot_trend.showGrid(x=False, y=True, alpha=0.12)
        self.plot_trend.addLegend(offset=(6, 4), labelTextColor=TEXT_DIM)
        tl.addWidget(self.plot_trend)
        self.trend_note = QLabel("")
        self.trend_note.setObjectName("StatsCaption")
        self.trend_note.setWordWrap(True)
        tl.addWidget(self.trend_note)
        self.tabs.addTab(trend, "变化趋势")
        eye = QWidget()
        el = QVBoxLayout(eye)
        el.setContentsMargins(10, 8, 10, 8)
        self.eye_values = QLabel("有效眼部观测 —    估算闭眼时长 —    PERCLOS均值 —")
        self.eye_values.setWordWrap(True)
        el.addWidget(self.eye_values)
        self.plot_eye = self._new_plot()
        self.plot_eye.getViewBox().invertY(True)
        el.addWidget(self.plot_eye)
        self.eye_note = QLabel("")
        self.eye_note.setObjectName("StatsCaption")
        self.eye_note.setWordWrap(True)
        el.addWidget(self.eye_note)
        self.tabs.addTab(eye, "眼部观测")
        root.addWidget(self.tabs)
        heading = QHBoxLayout()
        heading.addWidget(QLabel("监测会话明细"))
        self.cmb_sessions = ParameterComboBox()
        self.cmb_sessions.addItems(["全部会话", "有异常的会话", "无已记录异常的会话"])
        self.cmb_sessions.currentIndexChanged.connect(self._table_filter_changed)
        heading.addWidget(self.cmb_sessions)
        self.cmb_type = ParameterComboBox()
        self.cmb_type.addItem("全部异常类型", None)
        for kind in KINDS:
            self.cmb_type.addItem(label(kind), kind)
        self.cmb_type.setToolTip("仅筛选下方会话与眼部图；上方概览保留整个日期范围。")
        self.cmb_type.currentIndexChanged.connect(self._table_filter_changed)
        heading.addWidget(self.cmb_type)
        heading.addStretch()
        self.page_label = QLabel("—")
        heading.addWidget(self.page_label)
        self.btn_prev = QPushButton("‹")
        self.btn_next = QPushButton("›")
        self.btn_prev.clicked.connect(lambda: self._change_page(-1))
        self.btn_next.clicked.connect(lambda: self._change_page(1))
        heading.addWidget(self.btn_prev)
        heading.addWidget(self.btn_next)
        root.addLayout(heading)
        self.tbl = QTableWidget(0, 9)
        self.tbl.setHorizontalHeaderLabels(
            [
                "开始时间 / 会话",
                "监测时长",
                "异常数",
                "头部",
                "疲劳",
                "吸烟",
                "电话",
                "眼部有效观测",
                "追溯",
            ]
        )
        self.tbl.verticalHeader().hide()
        self.tbl.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.tbl.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tbl.setSelectionMode(QAbstractItemView.SingleSelection)
        self.tbl.setAlternatingRowColors(True)
        self.tbl.setShowGrid(False)
        self.tbl.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.tbl.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.tbl.verticalHeader().setDefaultSectionSize(34)
        self.tbl.setMinimumHeight(175)
        self.tbl.setMaximumHeight(280)
        self.tbl.cellDoubleClicked.connect(
            lambda row, col: (
                self._open_history(self._page_rows()[row])
                if 0 <= row < len(self._page_rows())
                else None
            )
        )
        root.addWidget(self.tbl)
        self.detail_note = QLabel(
            "表格筛选仅影响会话明细与眼部图；监测未知或没有事件记录，均不等于确认正常。"
        )
        self.detail_note.setObjectName("StatsCaption")
        self.detail_note.setWordWrap(True)
        root.addWidget(self.detail_note)
        root.addStretch(1)
        for index, plot in enumerate(self._plots):
            plot.scene().sigMouseClicked.connect(
                lambda event, i=index: self._chart_clicked(i, event)
            )
            proxy = pg.SignalProxy(
                plot.scene().sigMouseMoved,
                rateLimit=12,
                slot=lambda args, i=index: self._hover(i, args[0]),
            )
            self._proxies.append(proxy)

    def _new_plot(self):
        plot = pg.PlotWidget()
        plot.setBackground(QColor(PANEL))
        plot.setFixedHeight(185)
        plot.setMouseEnabled(x=False, y=False)
        plot.hideButtons()
        plot.setMenuEnabled(False)
        plot.showGrid(x=True, y=False, alpha=0.12)
        for name in ("left", "bottom"):
            axis = plot.getAxis(name)
            axis.setTextPen(QColor(TEXT_DIM))
            axis.setPen(pg.mkPen("#242c38"))
            axis.setStyle(tickLength=-3)
        self._plots.append(plot)
        return plot

    def _filters(self):
        return {
            "date_from": self.dt_from.date().toString("yyyy-MM-dd"),
            "date_to": self.dt_to.date().toString("yyyy-MM-dd"),
        }

    def _quick_range(self, days):
        self.dt_from.setDate(QDate.currentDate().addDays(-days))
        self.dt_to.setDate(QDate.currentDate())
        self.refresh()

    def _reset(self):
        self.cmb_type.setCurrentIndex(0)
        self.cmb_sessions.setCurrentIndex(0)
        self._quick_range(6)

    def _pending_changed(self, *args):
        if self._report is not None:
            scope = self._report["filters"]
            self.status.setText(
                f"当前结果：{scope['date_from']} 至 {scope['date_to']}。日期已更改，点击「统计」后应用。"
                if self._filters() != scope
                else self._status_text()
            )

    def _status_text(self):
        if self._report is None:
            return "尚无统计结果"
        scope = self._report["filters"]
        stamp = self._report["updated_at"].replace("T", " ")
        return f"已统计 {scope['date_from']} 至 {scope['date_to']} · 按监测开始日期归属 · 更新于 {stamp}"

    def _submit(self, key, operation, handler):
        if self._closing:
            return
        token = self._requests.get(key, 0) + 1
        self._requests[key] = token
        self._handlers[key] = handler
        current = lambda: not self._closing and self._requests.get(key) == token

        def run(db):
            db._conn.set_progress_handler(lambda: 0 if current() else 1, 5000)
            try:
                return operation(db, lambda: not current())
            finally:
                db._conn.set_progress_handler(None, 0)

        self._pool.start(ReadJob(self.db.path, key, token, run, self._signals, current))

    @Slot(str, int, object, str)
    def _done(self, key, token, data, error):
        if self._closing or self._requests.get(key) != token:
            return
        if key == "report":
            self.btn_refresh.setEnabled(True)
        if key == "export":
            self.btn_csv.setEnabled(self._report is not None)
        if key == "export":
            self._export_running = False
        if error:
            suffix = (
                ("；保留上次成功结果：" + self._status_text())
                if self._report is not None
                else ""
            )
            self.status.setText(f"操作未完成：{error}{suffix}")
            return
        self._handlers[key](data)

    def refresh(self):
        if self._closing:
            return
        filters = self._filters()
        if filters["date_from"] > filters["date_to"]:
            self.status.setText("开始日期不能晚于结束日期；原结果保持不变。")
            return
        self.btn_refresh.setEnabled(False)
        self.status.setText("正在后台统计… 界面仍可操作，原结果保留至计算完成。")
        self._submit(
            "report",
            lambda db, cancelled: build_statistics(db, **filters, cancelled=cancelled),
            self._apply_report,
        )

    def _apply_report(self, report):
        self._report = report
        self._page = 0
        summary = report["summary"]
        for key, widget in self.kpi.items():
            widget.setText(
                duration(summary[key]) if key == "monitor_s" else str(summary[key])
            )
        self.btn_csv.setEnabled(
            self._requests.get("export", 0) == 0
            or not getattr(self, "_export_running", False)
        )
        self.status.setText(self._status_text())
        self._pending_changed()
        self._filter_rows()
        self._invalidate_plot()

    def _filter_rows(self):
        if self._report is None:
            return
        kind = self.cmb_type.currentData()
        mode = self.cmb_sessions.currentIndex()
        self._session_rows = []
        for row in self._report["sessions"]:
            if kind and row["counts"].get(kind, 0) == 0:
                continue
            if mode == 1 and row["total_events"] == 0:
                continue
            if mode == 2 and row["total_events"] != 0:
                continue
            self._session_rows.append(row)
        self._render_table()

    def _table_filter_changed(self, *args):
        # The last edited selector wins over an incompatible "no events" filter.
        if self.cmb_sessions.currentIndex() == 2 and self.cmb_type.currentData():
            other = (
                self.cmb_sessions if self.sender() is self.cmb_type else self.cmb_type
            )
            other.blockSignals(True)
            other.setCurrentIndex(0)
            other.blockSignals(False)
        self._page = 0
        self._filter_rows()
        self._invalidate_plot()

    def _page_rows(self):
        return self._session_rows[
            self._page * self.PAGE_SIZE : (self._page + 1) * self.PAGE_SIZE
        ]

    def _change_page(self, delta):
        page = self._page + delta
        if 0 <= page and page * self.PAGE_SIZE < len(self._session_rows):
            self._page = page
            self._render_table()
            self._invalidate_plot()

    def _render_table(self):
        rows = self._page_rows()
        self.tbl.setRowCount(len(rows))
        for index, row in enumerate(rows):
            eye = row["eye"]
            coverage = (
                f"{min(1, eye['valid_s'] / row['duration_s']) * 100:.1f}%"
                if row["duration_s"] and eye["valid_s"]
                else "无有效时段"
            )
            values = [
                f"{row['started_at'].replace('T', ' ')[:19]} / #{row['id']}",
                clock(row["duration_s"]),
                str(row["total_events"]),
                *[str(row["counts"].get(k, 0)) for k in KINDS],
                coverage,
            ]
            for col, value in enumerate(values):
                cell = QTableWidgetItem(value)
                cell.setToolTip((row["note"] or "无备注") if col == 0 else value)
                if 3 <= col <= 6:
                    cell.setForeground(QColor(COLORS[KINDS[col - 3]]))
                self.tbl.setItem(index, col, cell)
            button = QPushButton("查看历史")
            button.clicked.connect(lambda checked=False, r=row: self._open_history(r))
            self.tbl.setCellWidget(index, 8, button)
        total = len(self._session_rows)
        pages = max(1, (total + self.PAGE_SIZE - 1) // self.PAGE_SIZE)
        self.page_label.setText(f"{total}个会话 · {self._page + 1}/{pages}页")
        self.btn_prev.setEnabled(self._page > 0)
        self.btn_next.setEnabled((self._page + 1) * self.PAGE_SIZE < total)

    def _invalidate_plot(self, *args):
        self._plot_dirty = True
        if self.isVisible():
            self._render_plot()

    def _tab_changed(self, *args):
        self._invalidate_plot()

    def _render_plot(self):
        if not self._plot_dirty or self._report is None or not self.isVisible():
            return
        index = self.tabs.currentIndex()
        if index == 0:
            self._render_overview()
        elif index == 1:
            self._render_trend()
        else:
            self._render_eye()
        self._plot_dirty = False
        self._hover_key = None

    def _render_overview(self):
        plot = self.plot_count
        plot.clear()
        rows = self._report["by_type"]
        is_time = self.cmb_measure.currentIndex() == 1
        values = [r["total_s"] if is_time else r["count"] for r in rows]
        maximum = max(values, default=0.0) or 1.0
        plot.addItem(
            pg.BarGraphItem(
                x0=0,
                width=values,
                y=np.arange(len(rows)),
                height=0.48,
                brushes=[pg.mkBrush(COLORS.get(r["type"], ACCENT)) for r in rows],
                pen=None,
            )
        )
        plot.getAxis("left").setTicks(
            [[(i, label(r["type"])) for i, r in enumerate(rows)]]
        )
        plot.getAxis("left").setWidth(115)
        plot.setLabel(
            "bottom", "累计时长（秒）" if is_time else "事件次数", color=TEXT_DIM
        )
        plot.setXRange(0, maximum * 1.35, padding=0)
        plot.setYRange(-0.65, len(rows) - 0.35, padding=0)
        for index, value in enumerate(values):
            text = pg.TextItem(
                duration(value) if is_time else f"{value}次",
                color=TEXT_DIM,
                anchor=(0, 0.5),
            )
            text.setPos(value + maximum * 0.02, index)
            plot.addItem(text)
        summary = self._report["summary"]
        self.overview_note.setText(
            (
                "所选范围没有监测会话。"
                if not summary["sessions"]
                else f"异常覆盖时长（同会话内去重）：{duration(summary['covered_s'])}。"
            )
            + " 分类时长可重叠，不能相加当作实际异常覆盖时间；未记录事件不等于确认正常。"
        )

    def _render_trend(self):
        plot = self.plot_trend
        plot.clear()
        bins = self._report["trend"]
        selected = self.cmb_trend.currentData()
        kinds = [selected] if selected else [r["type"] for r in self._report["by_type"]]
        for index, item in enumerate(bins):
            if not item["sessions"]:
                region = pg.LinearRegionItem(
                    (index - 0.48, index + 0.48),
                    movable=False,
                    brush=pg.mkBrush(100, 110, 125, 35),
                    pen=pg.mkPen((0, 0, 0, 0)),
                )
                region.setZValue(-10)
                plot.addItem(region)
        for kind in kinds:
            ys = [r["counts"].get(kind, 0) if r["sessions"] else np.nan for r in bins]
            plot.plot(
                np.arange(len(bins)),
                ys,
                pen=pg.mkPen(COLORS.get(kind, ACCENT), width=1),
                symbol="o",
                symbolSize=5,
                symbolBrush=COLORS.get(kind, ACCENT),
                name=label(kind),
                connect="finite",
                antialias=False,
            )
        step = max(1, len(bins) // 9)
        plot.getAxis("bottom").setTicks(
            [
                [
                    (
                        i,
                        bins[i]["start"][:7]
                        if self._report["granularity"] == "月"
                        else bins[i]["start"][5:],
                    )
                    for i in range(0, len(bins), step)
                ]
            ]
        )
        plot.setLabel("left", "事件次数", color=TEXT_DIM)
        plot.setLabel(
            "bottom",
            f"监测开始日期 · 按{self._report['granularity']}汇总",
            color=TEXT_DIM,
        )
        plot.setXRange(-0.5, max(0.5, len(bins) - 0.5), padding=0)
        plot.enableAutoRange(axis="y")
        self.trend_note.setText(
            "灰色区间：没有监测会话，折线不连接该区间。0次：有监测记录，但没有记录该类事件；仍需结合眼部观测覆盖情况。"
        )

    def _render_eye(self):
        plot = self.plot_eye
        plot.clear()
        rows = self._page_rows()
        eye = self._report["eye"]
        summary = self._report["summary"]
        percent = lambda value: f"{value * 100:.1f}%" if value is not None else "—"
        self.eye_values.setText(
            f"范围内有效眼部观测 {duration(eye['valid_s'])}（占监测时长 {percent(summary['eye_valid_ratio'])}） · 估算闭眼 {duration(eye['closed_sum']) if eye['valid_s'] else '—'} · PERCLOS均值 {percent(eye['perclos_avg'])}"
        )
        values = [
            r["eye"]["perclos_max"] * 100
            if r["eye"]["perclos_max"] is not None
            else 0.0
            for r in rows
        ]
        if rows:
            plot.addItem(
                pg.BarGraphItem(
                    x0=0,
                    width=values,
                    y=np.arange(len(rows)),
                    height=0.45,
                    brush=pg.mkBrush("#bc8cff"),
                    pen=None,
                )
            )
        plot.getAxis("left").setTicks(
            [[(i, f"#{r['id']} {r['started_at'][5:16]}") for i, r in enumerate(rows)]]
        )
        plot.getAxis("left").setWidth(142)
        for index, row in enumerate(rows):
            peak = row["eye"]["perclos_max"]
            text = pg.TextItem(
                f"{peak * 100:.1f}%" if peak is not None else "无有效观测",
                color=TEXT_DIM,
                anchor=(0, 0.5),
            )
            text.setPos(values[index] + 2, index)
            plot.addItem(text)
        plot.addItem(
            pg.InfiniteLine(
                self._reference * 100,
                angle=90,
                pen=pg.mkPen(WARN, width=1, style=Qt.DashLine),
            )
        )
        plot.setLabel("bottom", "PERCLOS采样峰值（%）", color=TEXT_DIM)
        plot.setXRange(0, 122, padding=0)
        plot.setYRange(-0.65, max(0.65, len(rows) - 0.35), padding=0)
        self.eye_note.setText(
            f"图表显示下方当前会话页。虚线为当前参考阈值 {self._reference * 100:.1f}%，并非历史判定阈值。仅连接间隔不超过1秒的有效采样；闭眼时长为估算，PERCLOS为窗口指标摘要，不作疲劳评级。"
        )

    def _chart_position(self, index, scene_pos):
        plot = self._plots[index]
        view = plot.getViewBox()
        return (
            view.mapSceneToView(scene_pos)
            if view.sceneBoundingRect().contains(scene_pos)
            else None
        )

    def _chart_clicked(self, index, event):
        if self._report is None or event.button() != Qt.LeftButton:
            return
        pos = self._chart_position(index, event.scenePos())
        if pos is None:
            return
        row = int(round(pos.y()))
        if (
            index == 0
            and 0 <= row < len(self._report["by_type"])
            and abs(pos.y() - row) < 0.45
        ):
            kind = self._report["by_type"][row]["type"]
            combo_index = self.cmb_type.findData(kind)
            if combo_index >= 0:
                self.cmb_sessions.setCurrentIndex(0)
                self.cmb_type.setCurrentIndex(combo_index)
        elif (
            index == 2
            and 0 <= row < len(self._page_rows())
            and abs(pos.y() - row) < 0.45
        ):
            self._open_history(self._page_rows()[row])

    def _hover(self, index, scene_pos):
        if (
            not self.isVisible()
            or self._report is None
            or self.tabs.currentIndex() != index
        ):
            return
        pos = self._chart_position(index, scene_pos)
        if pos is None:
            return
        row = int(round(pos.x() if index == 1 else pos.y()))
        key = (index, row)
        if self._hover_key == key:
            return
        self._hover_key = key
        text = ""
        if index == 0 and 0 <= row < len(self._report["by_type"]):
            item = self._report["by_type"][row]
            text = f"{label(item['type'])}\n{item['count']}次 · 累计{duration(item['total_s'])}\n点击筛选下方会话"
        elif index == 1 and 0 <= row < len(self._report["trend"]):
            item = self._report["trend"][row]
            kind = self.cmb_trend.currentData()
            count = (
                item["counts"].get(kind, 0) if kind else sum(item["counts"].values())
            )
            text = (
                f"{item['start']} 至 {item['end']}\n{item['sessions']}个会话 · {label(kind) if kind else '全部异常'} {count}次"
                if item["sessions"]
                else f"{item['start']} 至 {item['end']}\n没有监测会话"
            )
        elif index == 2 and 0 <= row < len(self._page_rows()):
            item = self._page_rows()[row]
            peak = item["eye"]["perclos_max"]
            text = (
                f"会话 #{item['id']} · {item['started_at']}\nPERCLOS采样峰值："
                + (f"{peak * 100:.1f}%" if peak is not None else "无有效观测")
                + "\n点击查看历史"
            )
        if text:
            QToolTip.showText(QCursor.pos(), text, self)

    def _open_history(self, row):
        if self._report is None:
            return
        self.history_requested.emit(
            {
                **self._report["filters"],
                "session_id": row["id"],
                "type": self.cmb_type.currentData(),
            }
        )

    def set_reference_threshold(self, value):
        self._reference = float(value)
        self._invalidate_plot()

    def _export(self, kind="summary"):
        if self._report is None:
            self.status.setText("请先完成统计。")
            return
        report = self._report
        scope = report["filters"]
        name = f"statistics_{kind}_{scope['date_from']}_{scope['date_to']}.csv"
        path, _ = QFileDialog.getSaveFileName(
            self, "导出当前已展示统计范围", str(self.export_dir / name), "CSV (*.csv)"
        )
        if not path:
            return
        rows = list(self._session_rows)
        self._export_running = True
        self.btn_csv.setEnabled(False)
        self.status.setText(
            f"正在导出已展示范围 {scope['date_from']} 至 {scope['date_to']}…"
        )

        def operation(db, cancelled):
            return export_statistics(
                db, path, report, kind, sessions=rows, cancelled=cancelled
            )

        def done(count):
            self._export_running = False
            self.status.setText(f"已导出{count}行：{path}")
            self.btn_csv.setEnabled(True)

        self._submit("export", operation, done)

    def showEvent(self, event):
        super().showEvent(event)
        self._render_plot()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        target = 185 if self.height() < 800 else 250
        for plot in self._plots:
            if plot.height() != target:
                plot.setFixedHeight(target)

    def shutdown(self):
        if self._closing:
            return
        self._closing = True
        self._pool.clear()
        self._pool.waitForDone(3000)


__all__ = ["StatsPage"]

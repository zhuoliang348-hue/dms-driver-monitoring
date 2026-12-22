"""主窗口：侧边导航 + 五个页面 + 流水线编排。

线程与界面
----------
Qt 主线程只做界面刷新；采集/推理在 :class:`Pipeline` 的独立线程里跑。
两者通过 **QTimer 轮询** 交互(而不是跨线程 signal)，
因为 ``FrameAnalysis`` 里含 numpy 数组，轮询最简单也最不容易出线程问题。
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, Signal, Slot
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLayout,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from ..app.pipeline import Pipeline, PipelineConfig
from ..calib.intrinsics import BoardSpec, Intrinsics, ZeroPose
from ..capture.source import CameraSource, VideoFileSource, VideoSource, list_cameras
from ..config import AppConfig, resolve_path
from ..core.logging_setup import get_logger
from ..core.types import AlertEvent, FrameAnalysis, ModuleStatus, PhoneState, SmokingState
from ..perception.face import FaceAnalyzer, HandAnalyzer
from ..perception.objects import ObjectAnalyzer
from ..storage.db import Database
from ..storage.recorder import RecorderConfig, VideoRecorder
from ..training.job import TrainingManager
from .overlay import annotate, prepare_preview
from .pages.calibration import CalibrationPage
from .pages.history import HistoryPage
from .pages.monitor import MonitorPage
from .pages.settings import SettingsPage
from .pages.stats import StatsPage
from .theme import BG_ALT, BORDER, OK, TEXT_DIM, WARN

log = get_logger("ui.main")

NAV = [
    ("实时监控", "monitor"),
    ("历史记录", "history"),
    ("数据统计", "stats"),
    ("相机标定", "calib"),
    ("系统设置", "settings"),
]


class PageStack(QStackedWidget):
    """Let the active page determine sizing, rather than every hidden page."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.layout().setSizeConstraint(QLayout.SetNoConstraint)
        self.currentChanged.connect(lambda index: self.updateGeometry())

    def minimumSizeHint(self):
        page = self.currentWidget()
        return page.minimumSizeHint() if page is not None else super().minimumSizeHint()

    def sizeHint(self):
        page = self.currentWidget()
        return page.sizeHint() if page is not None else super().sizeHint()


class MainWindow(QMainWindow):
    _pipeline_event = Signal(int, object)
    _pipeline_error = Signal(int, str)

    def __init__(self, cfg: AppConfig):
        super().__init__()
        self.cfg = deepcopy(cfg)
        self.pipeline: Pipeline | None = None
        self.source: VideoSource | None = None
        self._pipeline_generation = 0
        self._result_unavailable = False
        self._pipeline_event.connect(self._deliver_pipeline_event, Qt.QueuedConnection)
        self._pipeline_error.connect(self._deliver_pipeline_error, Qt.QueuedConnection)
        self.db = Database(resolve_path(cfg.storage.db))
        self.recorder = VideoRecorder(
            RecorderConfig(
                out_dir=str(resolve_path(cfg.recording.dir)),
                fps=cfg.recording.fps,
                fourcc=cfg.recording.fourcc,
                segment_minutes=cfg.recording.segment_minutes,
                max_total_gb=cfg.recording.max_total_gb,
            ),
            on_segment=self._on_segment_written,
        )
        self.intrinsics: Intrinsics | None = self._load_intrinsics()
        self.zero_pose: ZeroPose = self._load_zero_pose()
        self.ear_baseline: float = self._load_ear_baseline()
        self._objects: ObjectAnalyzer | None = None
        self._objects_config = None
        self._face: FaceAnalyzer | None = None
        self._hands: HandAnalyzer | None = None
        self._face_config = None
        self._hands_config = None
        self._monitoring = False
        self._starting = False
        self._stopping = False
        self._close_pending = False
        self._settings_waiting = 0
        self._calib_preview = False
        self._last_frame_ts = 0.0
        self._session_id: int | None = None
        self._video_file: str | None = None
        self._cameras_scanned = False
        # 零位采集分阶段计数（画面/有脸/姿态有效）
        self._zero_frames = 0
        self._zero_faces = 0
        self._zero_last_face_frame = 0
        self._zero_starting = False
        # 最近一次统计快照（画面内帧率叠加用，避免每帧调用 update_stats）
        from ..app.pipeline import PipelineStats

        self._live_stats = PipelineStats()
        # 本次运行产生的录像(用于退出时询问保留还是删除)
        self._run_recordings: list[Path] = []
        self._run_session_ids: set[int] = set()
        self._exit_confirmed = False
        # 后台训练（独立子进程，与实时监测并行）
        self.train_mgr = TrainingManager(resolve_path("data/train_logs"))
        self._train_timer = QTimer(self)
        self._train_timer.setInterval(800)

        self.setWindowTitle("DMS 驾驶员状态监测系统 — 实验性原型")
        self.resize(1560, 940)
        self._build()
        self._setup_timers()
        self._stop_timer = QTimer(self)
        self._stop_timer.setInterval(50)
        self._stop_timer.timeout.connect(self._finish_stop_monitoring)
        self._update_module_badges()

    # ------------------------------------------------------------------
    # 构建界面
    # ------------------------------------------------------------------
    def _build(self) -> None:
        central = QWidget()
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ---- 侧边栏 ----
        side = QFrame()
        side.setObjectName("Sidebar")
        side.setFixedWidth(178)
        sv = QVBoxLayout(side)
        sv.setContentsMargins(0, 0, 0, 0)
        sv.setSpacing(0)

        brand = QLabel("DMS")
        brand.setObjectName("BrandTitle")
        sv.addWidget(brand)
        sub = QLabel("驾驶员状态监测\n实验性原型 v1.0")
        sub.setObjectName("BrandSub")
        sv.addWidget(sub)

        self._nav_group = QButtonGroup(self)
        self._nav_group.setExclusive(True)
        for i, (label, _key) in enumerate(NAV):
            b = QPushButton(label)
            b.setObjectName("NavButton")
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            self._nav_group.addButton(b, i)
            sv.addWidget(b)
        self._nav_group.button(0).setChecked(True)
        self._nav_group.idClicked.connect(self._on_nav)
        sv.addStretch(1)

        self.lbl_side_state = QLabel("未监测")
        self.lbl_side_state.setStyleSheet(f"color:{TEXT_DIM}; font-size:11px; padding:10px 16px;")
        self.lbl_side_state.setWordWrap(True)
        sv.addWidget(self.lbl_side_state)
        root.addWidget(side)

        # ---- 页面 ----
        self.stack = PageStack()
        self.page_monitor = MonitorPage(self.cfg.ui.curve_window_s)
        self.page_history = HistoryPage(self.db, export_dir=str(resolve_path(self.cfg.storage.export_dir)))
        self.page_stats = StatsPage(self.db, str(resolve_path(self.cfg.storage.export_dir)),
            perclos_alarm=self.cfg.thresholds.fatigue.perclos_alarm)
        self.page_stats.history_requested.connect(self._open_statistics_history)
        self.page_calib = CalibrationPage(
            str(resolve_path(self.cfg.calib.file)),
            str(resolve_path(self.cfg.calib.zero_pose_file)),
            BoardSpec(self.cfg.calib.board.cols, self.cfg.calib.board.rows, self.cfg.calib.board.square_mm),
        )
        self.page_settings = SettingsPage(self.cfg, [])

        for w in (self.page_monitor, self.page_history, self.page_stats, self.page_calib, self.page_settings):
            self.stack.addWidget(w)
        root.addWidget(self.stack, 1)
        self.setCentralWidget(central)

        # ---- 状态栏 ----
        sb = QStatusBar()
        sb.setStyleSheet(f"background:{BG_ALT}; color:{TEXT_DIM}; border-top:1px solid {BORDER};")
        self.lbl_sb = QLabel("就绪")
        sb.addWidget(self.lbl_sb)
        self.setStatusBar(sb)

        # ---- 信号连接 ----
        self.page_monitor.start_requested.connect(self.start_monitoring)
        self.page_monitor.stop_requested.connect(self.stop_monitoring)
        self.page_monitor.record_toggled.connect(self._toggle_recording)
        self.page_monitor.baseline_requested.connect(self._start_baseline)
        self.page_calib.start_preview.connect(self._start_calib_preview)
        self.page_calib.stop_preview.connect(self._stop_calib_preview)
        self.page_calib.calibration_done.connect(self._on_calibration_done)
        self.page_calib.zero_pose_requested.connect(self._start_baseline)
        self.page_calib.zero_pose_done.connect(self._on_zero_pose_done)
        self.page_settings.applied.connect(self._on_settings_applied)
        self.page_settings.reload_camera.connect(self._on_reload_camera)
        self.page_settings.btn_train_start.clicked.connect(self._start_training)
        self.page_settings.btn_train_stop.clicked.connect(self._stop_training)
        self.page_settings.update_train_progress(None)
        self.page_stats.refresh()
        self.page_history.refresh_sessions()

    # ------------------------------------------------------------------
    def _setup_timers(self) -> None:
        # 界面刷新(30Hz)
        self._ui_timer = QTimer(self)
        self._ui_timer.timeout.connect(self._on_ui_tick)
        self._ui_timer.start(33)
        # 曲线刷新(可配置)
        self._curve_timer = QTimer(self)
        self._curve_timer.timeout.connect(self._on_curve_tick)
        self._set_curve_interval()
        # 统计刷新(低频)
        self._stats_timer = QTimer(self)
        self._stats_timer.timeout.connect(self._on_stats_tick)
        self._stats_timer.start(500)
        # 训练进度轮询（低频，非阻塞；训练跑在子进程里，不影响监测帧率）
        self._train_timer.timeout.connect(self._on_train_tick)
        self._train_timer.start(800)

    def _set_curve_interval(self) -> None:
        hz = max(1.0, float(self.cfg.ui.curve_refresh_hz))
        self._curve_timer.start(int(1000 / hz))

    # ------------------------------------------------------------------
    def set_video_file(self, path: str) -> None:
        """用视频文件代替摄像头(离线调试/演示)。"""
        self._video_file = str(path)
        self.lbl_sb.setText(f"视频文件模式: {path}")

    # ------------------------------------------------------------------
    # 导航
    # ------------------------------------------------------------------
    def _on_nav(self, idx: int) -> None:
        self.stack.setCurrentIndex(idx)
        if idx == 1:
            self.page_history.refresh_sessions()
        elif idx == 2:
            self.page_stats.refresh()
        elif idx == 3:
            if not self._calib_preview and not self._monitoring:
                self.page_calib.view.set_placeholder("点击「开始预览」显示摄像头画面")
        elif idx == 4:
            # 摄像头枚举会真正打开设备，放到进入设置页时再做，避免启动卡顿
            if not self._cameras_scanned:
                self._cameras_scanned = True
                self.page_settings.set_cameras(list_cameras(probe=False))
            self.page_settings.load_from_config()

    @Slot(object)
    def _open_statistics_history(self, payload) -> None:
        self._nav_group.button(1).setChecked(True)
        self.stack.setCurrentIndex(1)
        self.page_history.open_from_statistics(payload)

    # ------------------------------------------------------------------
    # 配置/资源
    # ------------------------------------------------------------------
    def _load_intrinsics(self) -> Intrinsics | None:
        p = resolve_path(self.cfg.calib.file)
        if p.exists():
            try:
                return Intrinsics.load(p)
            except Exception as exc:  # noqa: BLE001
                log.warning("加载标定失败: %s", exc)
        return None

    def _load_zero_pose(self) -> ZeroPose:
        p = resolve_path(self.cfg.calib.zero_pose_file)
        if p.exists():
            try:
                zero = ZeroPose.load(p)
                if zero.coordinate_space == "camera":
                    return zero
                log.warning("旧版零位可能基于镜像图像，已保留原文件，请重新做零位校正")
            except Exception:  # noqa: BLE001
                pass
        return ZeroPose()

    def _load_ear_baseline(self) -> float:
        p = resolve_path(self.cfg.calib.zero_pose_file)
        try:
            import json

            if p.exists():
                return float(json.loads(p.read_text(encoding="utf-8")).get("ear_open", 0.0) or 0.0)
        except Exception:  # noqa: BLE001
            pass
        return 0.0

    def _ensure_models(self) -> bool:
        """停止后按配置复用或重建模型，缓存必须与实际模型参数一致。"""
        if self._face is None or not self._face.ready or self._face_config != self.cfg.models.face_landmarker:
            if self._face is not None:
                self._face.close()
            self._face = FaceAnalyzer(resolve_path(self.cfg.models.face_landmarker))
            self._face_config = self.cfg.models.face_landmarker
        if self._hands is None or not self._hands.ready or self._hands_config != self.cfg.models.hand_landmarker:
            if self._hands is not None:
                self._hands.close()
            self._hands = HandAnalyzer(resolve_path(self.cfg.models.hand_landmarker))
            self._hands_config = self.cfg.models.hand_landmarker
        model = self.cfg.models
        signature = (model.yolo_weights, model.cigarette_weights, model.device,
                     model.imgsz, model.conf, model.iou, model.half)
        if self._objects is None or self._objects_config != signature:
            self._objects = ObjectAnalyzer(
                yolo_weights=str(resolve_path(self.cfg.models.yolo_weights)),
                cigarette_weights=(
                    str(resolve_path(self.cfg.models.cigarette_weights))
                    if self.cfg.models.cigarette_weights
                    else ""
                ),
                device=self.cfg.models.device,
                imgsz=self.cfg.models.imgsz,
                conf=self.cfg.models.conf,
                iou=self.cfg.models.iou,
                half=getattr(self.cfg.models, "half", False),
            )
            self._objects_config = signature
        return self._face.ready

    def _update_module_badges(self) -> None:
        face = ("人脸: 就绪", "ok") if (self._face and self._face.ready) else ("人脸: 未加载", "dim")
        if self.pipeline is not None and any(k in self.pipeline.module_errors for k in ("face", "pose")):
            face = ("人脸/姿态: 推理异常", "bad")
        if self._objects is None:
            phone = ("手机: 未加载", "dim")
            cig = ("香烟模块未就绪", "warn")
        else:
            phone = (f"手机: {self._objects.phone.status_text}", "ok" if self._objects.phone.status is ModuleStatus.OK else "bad")
            st, txt = self._objects.cigarette_status
            cig = (f"香烟: {txt}", "ok" if st is ModuleStatus.OK else "bad" if st is ModuleStatus.ERROR else "warn")
            if self.pipeline is not None and "objects" in self.pipeline.module_errors:
                phone = ("手机: 目标检测异常", "bad")
                cig = ("香烟: 目标检测异常", "bad")
        self.page_monitor.set_module_badges(face, phone, cig)

    # ------------------------------------------------------------------
    # 监测控制
    # ------------------------------------------------------------------
    def start_monitoring(self) -> None:
        if self._monitoring or self._starting or self._stopping or self._close_pending:
            return
        self._starting = True
        try:
            self._start_monitoring()
        finally:
            self._starting = False
            if self._close_pending:
                QTimer.singleShot(0, self.close)

    def _start_monitoring(self) -> None:
        if self._monitoring:
            return
        self._stop_calib_preview()
        self.lbl_sb.setText("正在加载模型…")
        QApplication.processEvents()
        if self._close_pending:
            return
        if not self._ensure_models():
            QMessageBox.critical(self, "模型缺失", "人脸关键点模型加载失败，无法开始监测。\n请检查模型路径。")
            self.lbl_sb.setText("模型缺失")
            return
        self._update_module_badges()

        src = self._make_source()
        if src is None:
            return
        self.source = src

        pcfg = PipelineConfig.from_app(self.cfg)
        self.pipeline = Pipeline(
            source=self.source,
            intrinsics=self.intrinsics,
            zero_pose=self.zero_pose,
            cfg=pcfg,
            db=self.db,
            recorder=self.recorder,
            face=self._face,
            hands=self._hands,
            objects=self._objects,
        )
        if self.ear_baseline:
            self.pipeline._eyes.set_baseline(self.ear_baseline)
        self._pipeline_generation += 1
        generation = self._pipeline_generation
        self.pipeline.on_event = lambda event, token=generation: self._pipeline_event.emit(token, event)
        self.pipeline.on_error = lambda message, token=generation: self._pipeline_error.emit(token, message)
        self._result_unavailable = False
        self.pipeline.start()

        self._monitoring = True
        self._session_id = self.pipeline.session_id
        if self._session_id is not None:
            self._run_session_ids.add(self._session_id)
        self.page_monitor.set_monitoring(True)
        self.page_monitor.clear_events()
        self.page_monitor.reset_curves()
        self.lbl_side_state.setText("监测中")
        self.lbl_side_state.setStyleSheet(f"color:{OK}; font-size:11px; padding:10px 16px;")
        self.lbl_sb.setText(f"监测中 — {self.source.info}")

    def _make_source(self) -> VideoSource | None:
        if self._video_file:
            try:
                src = VideoFileSource(self._video_file, realtime=True, loop=True)
                self.lbl_sb.setText(f"视频文件源 — {src.info}")
                return src
            except Exception as exc:  # noqa: BLE001
                QMessageBox.critical(self, "视频文件错误", f"无法打开视频:\n{exc}")
                return None
        try:
            src = CameraSource(
                index=self.cfg.camera.index,
                width=self.cfg.camera.width,
                height=self.cfg.camera.height,
                fps=self.cfg.camera.fps,
                backend=self.cfg.camera.backend,
                # Inference and calibration always use the original camera coordinates.
                # Mirroring belongs to the display only, otherwise yaw/roll reverse.
                mirror=False,
            )
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "摄像头错误", f"打开摄像头失败:\n{exc}")
            return None
        if getattr(src, "_cap", None) is None:
            QMessageBox.warning(
                self,
                "无法打开摄像头",
                "未能打开摄像头。可能原因：\n"
                "• 设备被其它程序占用（微信/QQ/浏览器/手机连接）\n"
                "• Windows 隐私设置未允许桌面应用访问相机\n"
                "• 相机帧服务器(FrameServer)状态异常\n"
                "• 摄像头序号不正确（可在系统设置页更换）\n\n"
                "排查工具（逐项检查并给出建议）：\n"
                "    .\\.venv\\Scripts\\python.exe tools\\diag_camera.py\n\n"
                "临时替代：用「打开视频文件」以离线方式使用全部功能。",
            )
            return None
        return src

    def stop_monitoring(self) -> None:
        if self._stopping:
            return
        if self.pipeline is None and not self._monitoring and not self.recorder.recording and not self.recorder.stopping:
            return
        if self.page_calib.zero_active:
            self.page_calib.abort_zero_capture("监测已停止，请重新开始零位标定")
        self._monitoring = False
        self._stopping = True
        self._settings_waiting = 0
        self.page_monitor.set_stopping()
        self.lbl_side_state.setText("正在停止")
        self.lbl_sb.setText("正在停止：等待采集、推理、采样与录像线程退出…")
        if self.pipeline is not None:
            self.pipeline.stop(timeout=0)
        else:
            self.recorder.stop(timeout=0)
        self._stop_timer.start()
        self._finish_stop_monitoring()

    def _finish_stop_monitoring(self) -> None:
        if not self._stopping:
            return
        if self.pipeline is not None and not self.pipeline.close(timeout=0):
            return
        if not self.recorder.stop(timeout=0):
            return
        # 此时所有使用 source / MediaPipe / DB 的监测线程都已完成。
        self.pipeline = None
        self._face = None
        self._hands = None
        if self.source is not None:
            self.source.close()
            self.source = None
        self._stopping = False
        self._stop_timer.stop()
        self.page_monitor.set_monitoring(False)
        self.page_monitor.set_record_state(False)
        self.lbl_side_state.setText("未监测")
        self.lbl_side_state.setStyleSheet(f"color:{TEXT_DIM}; font-size:11px; padding:10px 16px;")
        self.lbl_sb.setText("已停止监测")
        self.page_stats.refresh()
        self.page_history.refresh_sessions()
        if self._close_pending:
            QTimer.singleShot(0, self.close)

    # ------------------------------------------------------------------
    # 定时刷新
    # ------------------------------------------------------------------
    def _on_ui_tick(self) -> None:
        # 标定页预览
        if self._calib_preview and self.source is not None:
            f = self.source.read()
            if f is not None:
                self.page_calib.update_frame(f.image)
            return

        if not self._monitoring or self.pipeline is None:
            return
        fa = self.pipeline.poll_result()
        if fa is None:
            if self.pipeline.results_expired():
                self._show_result_unavailable()
            return
        if fa.frame is None or fa.frame.index != fa.frame_index:
            return
        if self._result_unavailable:
            self._result_unavailable = False
            self.lbl_side_state.setText("监测中")
            self.lbl_side_state.setStyleSheet(f"color:{OK}; font-size:11px; padding:10px 16px;")
            self.lbl_sb.setText(f"监测已恢复 — {self.source.info}")
        self._last_frame_ts = fa.ts

        # 零位采集：优先处理，且不依赖当前显示在哪一页
        if self.page_calib.zero_active:
            self._zero_frames += 1
            if fa.face_frame_index is not None and fa.face_frame_index > self._zero_last_face_frame:
                self._zero_last_face_frame = fa.face_frame_index
                if fa.face is not None:
                    self._zero_faces += 1
                    pose = fa.raw_pose
                    if pose is not None and pose.valid:
                        self.page_calib.feed_zero_sample(pose.yaw, pose.pitch, pose.roll, fa.face.ear)
            self.page_calib.note_zero_health(self._zero_frames, self._zero_faces)
            frame = fa.frame
            if frame is not None:
                self.page_calib.update_zero_preview(frame.image)
            # 采集期间不做叠加绘制，把时间留给姿态估计（帧越多基线越稳）
            return

        if not self.page_monitor.isVisible():
            # Monitoring and persistence continue; hidden preview rendering does not.
            self.page_monitor.append_analysis(fa)
            return

        # 画面叠加
        frame = fa.frame
        if frame is not None:
            # Cached detections may support short-term temporal fusion, but geometry
            # is drawn only on the exact frame on which that detector ran.
            pose = fa.pose
            if pose is not None and fa.face_frame_index != fa.frame_index:
                pose = replace(pose, rvec=None, tvec=None)
            geometry = replace(
                fa,
                face=fa.face if fa.face_frame_index == fa.frame_index else None,
                hands=fa.hands if fa.hand_frame_index == fa.frame_index else [],
                objects=fa.objects if fa.object_frame_index == fa.frame_index else None,
                pose=pose,
            )
            disp, display_fa = prepare_preview(frame.image, geometry, self.cfg.camera.mirror and not self._video_file)
            st = self._live_stats
            annotate(
                disp,
                display_fa,
                K=self.pipeline._pose.K,
                dist=self.pipeline._pose.dist,
                show_landmarks=self.cfg.ui.show_landmarks,
                show_boxes=self.cfg.ui.show_boxes,
                show_axis=self.cfg.ui.show_axis,
                all_landmarks=self.cfg.ui.show_all_landmarks,
                show_decision_points=self.cfg.ui.show_decision_points,
                eye_thresholds=(self.pipeline._eyes.threshold_closed, self.pipeline._eyes.threshold_open),
                fps=(st.capture_fps, st.analyze_fps) if self.cfg.ui.show_fps else None,
            )
            # Drawing the overlay can take long enough for a polled frame to expire.
            if not self.pipeline.frame_is_fresh(frame):
                self._show_result_unavailable()
                return
            self.page_monitor.video.set_image(disp)
        self.page_monitor.update_analysis(fa)

    def _show_result_unavailable(self) -> None:
        if self._result_unavailable:
            return
        self._result_unavailable = True
        self.page_monitor.video.clear()
        self.page_monitor.video.set_placeholder("采集或分析超时，等待恢复…")
        self.page_monitor.update_analysis(FrameAnalysis(
            ts=self._last_frame_ts, frame_index=-1,
            smoking_state=SmokingState.UNKNOWN, phone_state=PhoneState.UNKNOWN,
            validity={"face": False, "hands": False, "objects": False},
        ))
        self.lbl_side_state.setText("观测不可用")
        self.lbl_side_state.setStyleSheet(f"color:{WARN}; font-size:11px; padding:10px 16px;")
        self.lbl_sb.setText("采集或分析超时：已停用旧结果，等待新画面")
        if self.page_calib.zero_active:
            self.page_calib.abort_zero_capture("采集或分析超时，请恢复画面后重新校正")

    def _on_stats_tick(self) -> None:
        """低频刷新统计，并缓存一份供画面内帧率叠加使用。"""
        if self.pipeline is None:
            return
        st = self.pipeline.update_stats()
        self._live_stats = st
        self.page_monitor.update_stats(st)
        self._update_module_badges()
        if self._settings_waiting and self.pipeline.applied_settings_revision >= self._settings_waiting:
            self._settings_waiting = 0
            self.page_settings.lbl_status.setText("检测阈值已生效；摄像头/模型配置重启监测后生效，录像配置下次录像生效")

    def _on_curve_tick(self) -> None:
        if not self.page_monitor.isVisible():
            return
        ts = self._last_frame_ts
        self.page_monitor.refresh_plots(ts if ts > 0 else None)

    # ------------------------------------------------------------------
    # 事件
    # ------------------------------------------------------------------
    @Slot(int, object)
    def _deliver_pipeline_event(self, generation: int, event: AlertEvent) -> None:
        if generation == self._pipeline_generation:
            self._on_event(event)

    @Slot(int, str)
    def _deliver_pipeline_error(self, generation: int, message: str) -> None:
        if generation == self._pipeline_generation and self._monitoring:
            self._on_pipeline_error(message)

    def _on_event(self, ev: AlertEvent) -> None:
        self.page_monitor.add_event(ev)

    def _on_pipeline_error(self, msg: str) -> None:
        self.lbl_sb.setText(msg)

    def _on_segment_written(self, info: dict) -> None:
        """一段录像写完：登记到本次运行清单，并写入数据库索引。

        注意：必须能在 ``pipeline`` 已关闭时仍然工作——退出流程里会先停录像，
        若此时拿不到 session_id，最后一段就无法回放（历史页看不到）。
        因此这里缓存最近一次已知的 session_id。
        """
        path = info.get("path")
        if path:
            p = Path(path)
            if p not in self._run_recordings:
                self._run_recordings.append(p)

        sid = None
        if self.pipeline is not None and self.pipeline.session_id is not None:
            sid = self.pipeline.session_id
        elif self._session_id is not None:
            sid = self._session_id
        if sid is not None:
            self._session_id = sid
            self._run_session_ids.add(sid)

        try:
            if sid is not None:
                self.db.add_recording(
                    sid,
                    info["path"],
                    info["start_ts"],
                    info["fps"],
                    info["width"],
                    info["height"],
                    info["duration_s"],
                    info["frames"],
                    timebase=info.get("timebase", "legacy"),
                )
        except Exception as exc:  # noqa: BLE001
            log.error("写入录像索引失败: %s", exc)

    def _toggle_recording(self, on: bool) -> None:
        if on:
            if not self._monitoring or self._stopping or self.source is None:
                self.page_monitor.set_record_state(False)
                QMessageBox.information(self, "提示", "请先开始监测，再开始录像。")
                return
            size = getattr(self.source, "size", (self.cfg.camera.width, self.cfg.camera.height))
            if not self.recorder.recording and not self.recorder.stopping:
                rc = self.cfg.recording
                self.recorder.cfg = RecorderConfig(
                    out_dir=str(resolve_path(rc.dir)), fps=rc.fps, fourcc=rc.fourcc,
                    segment_minutes=rc.segment_minutes, max_total_gb=rc.max_total_gb,
                )
                self.recorder.out_dir = Path(self.recorder.cfg.out_dir)
                self.recorder.out_dir.mkdir(parents=True, exist_ok=True)
            if not self.recorder.start(size, self.cfg.recording.fps):
                QMessageBox.warning(self, "录像失败", self.recorder.last_error or "无法开始录像")
                self.page_monitor.set_record_state(False)
        else:
            self.recorder.stop(timeout=0)

    # ------------------------------------------------------------------
    # 标定页
    # ------------------------------------------------------------------
    def _start_calib_preview(self) -> None:
        if self._monitoring or self._stopping or self._starting or self._close_pending:
            QMessageBox.information(self, "提示", "请先停止实时监测，再使用标定预览。")
            self.page_calib.set_preview_state(False)
            return
        self.lbl_sb.setText("正在打开摄像头(标定预览)…")
        QApplication.processEvents()
        src = self._make_source()
        if src is None:
            self.page_calib.set_preview_state(False)
            self.lbl_sb.setText("摄像头打开失败")
            return
        self.source = src
        self._calib_preview = True
        self.lbl_sb.setText(f"标定预览 — {src.info}")

    def _stop_calib_preview(self) -> None:
        if not self._calib_preview:
            return
        self._calib_preview = False
        if self.source is not None and not self._monitoring:
            self.source.close()
            self.source = None
        self.page_calib.set_preview_state(False)
        self.lbl_sb.setText("已停止预览")

    def _on_calibration_done(self, cal: Intrinsics) -> None:
        self.intrinsics = cal
        if self.pipeline is not None:
            self.pipeline.intrinsics = cal
            self.pipeline._pose.set_intrinsics(cal, cal.image_size)
        self.lbl_sb.setText(f"标定完成: RMS {cal.rms:.4f}px")

    def _on_zero_pose_done(self, zp: ZeroPose) -> None:
        self.zero_pose = zp
        self.ear_baseline = self._load_ear_baseline()
        if self.pipeline is not None:
            self.pipeline.set_baseline(zp, self.ear_baseline)
        self.lbl_sb.setText("零位校正已保存")

    def _start_baseline(self) -> None:
        """两个入口共用同一条启动链路，模型和视频源就绪后开始计时。"""
        if self._zero_starting or self.page_calib.zero_active:
            return
        self._zero_starting = True
        try:
            self._nav_group.button(3).setChecked(True)
            self.stack.setCurrentIndex(3)
            self.page_calib.prepare_zero_capture()
            if not self._monitoring:
                self.start_monitoring()
            if self.pipeline is None:
                self.page_calib.abort_zero_capture("监测未能启动，请先解决摄像头或模型问题")
                return
            self._zero_frames = 0
            self._zero_faces = 0
            frame = self.pipeline.latest_frame
            self._zero_last_face_frame = frame.index if frame is not None else 0
            self.page_calib.start_zero_capture()
        finally:
            self._zero_starting = False

    # ------------------------------------------------------------------
    # 设置
    # ------------------------------------------------------------------
    def _on_settings_applied(self, cfg: AppConfig) -> None:
        self.cfg = deepcopy(cfg)
        self._set_curve_interval()
        index = {30: 0, 60: 1, 120: 2}.get(cfg.ui.curve_window_s, -1)
        if index >= 0:
            self.page_monitor.cmb_window.setCurrentIndex(index)
        if self.pipeline is not None and not self._stopping:
            pc = PipelineConfig.from_app(self.cfg)
            self._settings_waiting = self.pipeline.set_thresholds(pc.head, pc.fatigue, pc.smoking, pc.phone, pc.eye)
            self.page_settings.lbl_status.setText("参数已提交，等待分析线程应用；摄像头/模型配置重启监测后生效")
        self.page_stats.export_dir = resolve_path(cfg.storage.export_dir)
        self.page_stats.set_reference_threshold(cfg.thresholds.fatigue.perclos_alarm)
        self.lbl_sb.setText("设置已应用")

    def _on_reload_camera(self) -> None:
        was = self._monitoring
        if was:
            self.stop_monitoring()
        if not self._stopping:
            self.lbl_sb.setText("摄像头设置已更新，请重新开始监测")
        self._cameras_scanned = True
        self.page_settings.set_cameras(list_cameras(probe=False))

    # ------------------------------------------------------------------
    # 退出：询问是否保留本次录像
    # ------------------------------------------------------------------
    def _ask_keep_recordings(self) -> bool:
        """询问是否保留本次运行的录像。

        返回 False 表示用户选择取消退出。
        保留 -> 文件已在 data/recordings，数据库索引已写入，历史页可直接回放。
        不保留 -> 删除视频文件并移除本次会话的索引与事件数据。
        """
        total = 0
        for p in self._run_recordings:
            try:
                total += p.stat().st_size
            except OSError:
                pass
        n = len(self._run_recordings)
        mb = total / (1024**2)

        box = QMessageBox(self)
        box.setWindowTitle("退出确认")
        box.setIcon(QMessageBox.Icon.Question)
        box.setText(f"本次运行录制了 {n} 段录像（约 {mb:.1f} MB）。")
        box.setInformativeText(
            "是否保留这些录像？\n\n"
            "• 保留：保存在 data/recordings，可在「历史记录」页回放\n"
            "• 不保留：删除视频文件，并移除本次会话的录像索引、事件与统计数据"
        )
        btn_keep = box.addButton("保留录像并退出", QMessageBox.ButtonRole.AcceptRole)
        btn_drop = box.addButton("删除录像并退出", QMessageBox.ButtonRole.DestructiveRole)
        btn_cancel = box.addButton("取消（继续使用）", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(btn_keep)
        box.exec()
        clicked = box.clickedButton()

        if clicked is btn_cancel:
            return False
        if clicked is btn_drop:
            self._discard_run_recordings()
        return True

    def _discard_run_recordings(self) -> None:
        """删除本次运行的录像文件与相关数据库记录。"""
        # 先删数据库(含会话级联)，避免出现"有索引无文件"的悬空记录
        for sid in list(self._run_session_ids):
            try:
                self.db.delete_session(sid)
            except Exception as exc:  # noqa: BLE001
                log.error("删除会话 #%s 失败: %s", sid, exc)
        # 再删文件(即使数据库删除失败也要清理文件)
        for p in list(self._run_recordings):
            try:
                if p.exists():
                    p.unlink()
                    log.info("已删除录像: %s", p.name)
            except OSError as exc:
                log.error("删除录像失败 %s: %s", p, exc)
        self._run_recordings.clear()
        self._run_session_ids.clear()

    # ------------------------------------------------------------------
    # 后台训练（独立子进程，与实时监测并行）
    # ------------------------------------------------------------------
    def _start_training(self) -> None:
        if self.train_mgr.running:
            QMessageBox.information(self, "提示", "已有训练任务在运行。")
            return
        cfg = self.page_settings.train_config()
        data_yaml = resolve_path(cfg["data"])
        if not Path(data_yaml).exists():
            QMessageBox.warning(
                self, "无法开始训练",
                f"数据集配置不存在：{cfg['data']}\n\n"
                "请先准备香烟数据集（采集 → 抽帧 → 构建 → 划分 → 校验）：\n"
                "  .\\run.ps1 train_cigarette.py --help",
            )
            return
        try:
            job = self.train_mgr.start(cfg)
        except RuntimeError as exc:
            QMessageBox.warning(self, "无法开始训练", str(exc))
            return
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "训练启动失败", f"{type(exc).__name__}: {exc}")
            return
        self.page_settings.set_train_running(True)
        self.page_settings.update_train_progress(job)
        self.lbl_sb.setText("训练已在后台启动（GPU 子进程），实时监测继续运行")
        log.info("后台训练已启动: job=%s pid=%s", job.job_id, job.pid)

    def _stop_training(self) -> None:
        if not self.train_mgr.running:
            self.page_settings.set_train_running(False)
            return
        if QMessageBox.question(self, "停止训练", "确定要停止当前训练任务吗？") != QMessageBox.StandardButton.Yes:
            return
        self.train_mgr.stop()
        self.page_settings.set_train_running(False)
        self.page_settings.update_train_progress(self.train_mgr.status())
        self.lbl_sb.setText("训练已停止")

    def _on_train_tick(self) -> None:
        """轮询训练进度。必须保持非阻塞，否则会拖慢实时画面。"""
        job = self.train_mgr.poll()
        if job is None:
            return
        self.page_settings.set_train_log(self.train_mgr.tail(8))
        self.page_settings.update_train_progress(job)
        if not job.running:
            self.page_settings.set_train_running(False)
            if job.state == "finished":
                self.lbl_sb.setText(f"训练完成：{job.summary()}")
                # 训练产出新权重时提示用户，但不自动热替换（避免读到写一半的文件）
                weights = (job.result or {}).get("weights")
                if weights:
                    log.info("训练产出权重: %s", weights)
            elif job.state == "failed":
                self.lbl_sb.setText(f"训练失败：{job.error}")

    def closeEvent(self, ev) -> None:  # noqa: N802
        # 先异步等待监测/录像收尾，期间窗口保持响应，不关闭仍被线程使用的资源。
        if self._starting:
            self._close_pending = True
            ev.ignore()
            return
        if self.pipeline is not None or self._stopping or self.recorder.recording or self.recorder.stopping:
            self._close_pending = True
            ev.ignore()
            self.stop_monitoring()
            return

        # 2) 若本次有录像，询问保留还是删除
        if self._run_recordings and not self._exit_confirmed:
            if not self._ask_keep_recordings():
                self._close_pending = False
                # 用户取消退出：录像器已在上面停止，同步界面状态避免"显示录像中却没在录"
                try:
                    self.page_monitor.set_record_state(False)
                    self.lbl_sb.setText("已取消退出；监测和录像已安全停止，可重新开始")
                except Exception:  # noqa: BLE001
                    pass
                ev.ignore()
                return
            self._exit_confirmed = True

        # 3) 正常清理
        try:
            self._ui_timer.stop()
            self._curve_timer.stop()
            self._stats_timer.stop()
            self._train_timer.stop()
            self._stop_timer.stop()
            # 后台训练子进程必须收掉，否则退出后会残留 GPU 训练进程
            self.train_mgr.cleanup()
            self.page_history.shutdown()
            self.page_stats.shutdown()
            # 也释放加载过模型但尚未成功打开摄像头时留下的实例。
            if self._face is not None:
                self._face.close()
                self._face = None
            if self._hands is not None:
                self._hands.close()
                self._hands = None
            if self.source is not None:
                self.source.close()
                self.source = None
            self.db.close()
        except Exception as exc:  # noqa: BLE001
            log.error("退出清理异常: %s", exc)
        super().closeEvent(ev)


__all__ = ["MainWindow"]

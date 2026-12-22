"""系统设置页面：摄像头、模型、设备、阈值、录像、曲线刷新。"""

from __future__ import annotations

from copy import deepcopy

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ...config import AppConfig, save_config
from ...perception.objects import gpu_info
from ..theme import ACCENT, BAD, OK, TEXT_DIM, WARN
from ..widgets.parameter_inputs import (
    ParameterComboBox as QComboBox,
    ParameterDoubleSpinBox as QDoubleSpinBox,
    ParameterSpinBox as QSpinBox,
)


class SettingsPage(QWidget):
    """修改后点「应用」生效(热更新阈值，无需重启)。"""

    applied = Signal(object)          # AppConfig
    reload_camera = Signal()

    def __init__(self, cfg: AppConfig, cameras: list[dict] | None = None, parent=None):
        super().__init__(parent)
        self.cfg = deepcopy(cfg)
        self.cameras = cameras or []
        self._train_lines: list[str] = []
        self._build()
        self.load_from_config()

    # ------------------------------------------------------------------
    def _build(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 10, 12, 8)
        outer.setSpacing(8)

        head = QHBoxLayout()
        t = QLabel("系统设置")
        t.setObjectName("SectionTitle")
        head.addWidget(t)
        head.addStretch(1)
        self.lbl_status = QLabel("")
        self.lbl_status.setStyleSheet(f"color:{OK}; font-size:11.5px;")
        head.addWidget(self.lbl_status)
        self.btn_apply = QPushButton("应用")
        self.btn_apply.setObjectName("Primary")
        self.btn_apply.clicked.connect(self.apply)
        head.addWidget(self.btn_apply)
        self.btn_save = QPushButton("保存到配置文件")
        self.btn_save.clicked.connect(self.save)
        head.addWidget(self.btn_save)
        outer.addLayout(head)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea{border:none;}")
        body = QWidget()
        cols = QHBoxLayout(body)
        cols.setSpacing(10)

        # ---------- 左列 ----------
        lcol = QVBoxLayout()
        lcol.setSpacing(8)

        gb_cam = QGroupBox("摄像头")
        f = QFormLayout(gb_cam)
        self.cmb_cam = QComboBox()
        if self.cameras:
            for c in self.cameras:
                size = c.get("size")
                label = f"#{c['index']} {c['backend']}" + (f" {size[0]}x{size[1]}" if size else "")
                self.cmb_cam.addItem(label, c["index"])
        else:
            self.cmb_cam.addItem("未检测到摄像头", 0)
        f.addRow("设备", self.cmb_cam)
        self.cmb_res = QComboBox()
        for w, h in ((640, 480), (848, 480), (960, 540), (1280, 720), (1920, 1080)):
            self.cmb_res.addItem(f"{w} x {h}", (w, h))
        f.addRow("分辨率", self.cmb_res)
        self.sp_fps = QSpinBox(); self.sp_fps.setRange(5, 120)
        f.addRow("帧率", self.sp_fps)
        self.cmb_backend = QComboBox()
        for b in ("auto", "dshow", "msmf"):
            self.cmb_backend.addItem(b, b)
        f.addRow("后端", self.cmb_backend)
        self.chk_mirror = QCheckBox("镜像显示")
        f.addRow("", self.chk_mirror)
        self.btn_reload_cam = QPushButton("重新打开摄像头")
        self.btn_reload_cam.clicked.connect(self.reload_camera.emit)
        f.addRow("", self.btn_reload_cam)
        lcol.addWidget(gb_cam)

        gb_model = QGroupBox("模型与推理设备")
        f2 = QFormLayout(gb_model)
        self.txt_face = _file_row(f2, "人脸关键点", self._pick_face)
        self.txt_hand = _file_row(f2, "手部关键点", self._pick_hand)
        self.txt_yolo = _file_row(f2, "手机检测(YOLO)", self._pick_yolo)
        self.txt_cig = _file_row(f2, "香烟检测(自定义)", self._pick_cig)
        self.lbl_cig_state = QLabel("未就绪：需要自行训练权重")
        self.lbl_cig_state.setStyleSheet(f"color:{WARN}; font-size:11px;")
        f2.addRow("", self.lbl_cig_state)

        self.cmb_device = QComboBox()
        self.cmb_device.addItem("自动 (有 CUDA 则用 GPU)", "auto")
        self.cmb_device.addItem("CPU", "cpu")
        self.cmb_device.addItem("CUDA GPU", "cuda")
        f2.addRow("推理设备", self.cmb_device)
        gi = gpu_info()
        gpu_txt = (
            f"CUDA 可用: {gi['device_name']}" if gi["cuda_available"]
            else f"当前 PyTorch 为 CPU 版 (torch {gi['torch']})，如需 GPU 请安装 CUDA 版本"
        )
        self.lbl_gpu = QLabel(gpu_txt)
        self.lbl_gpu.setWordWrap(True)
        self.lbl_gpu.setStyleSheet(
            f"color:{OK if gi['cuda_available'] else WARN}; font-size:11px;"
        )
        f2.addRow("", self.lbl_gpu)

        self.sp_imgsz = QSpinBox(); self.sp_imgsz.setRange(320, 1280); self.sp_imgsz.setSingleStep(32)
        f2.addRow("检测输入尺寸", self.sp_imgsz)
        self.sp_conf = QDoubleSpinBox(); self.sp_conf.setRange(0.05, 0.95); self.sp_conf.setSingleStep(0.05)
        f2.addRow("检测置信度阈值", self.sp_conf)
        lcol.addWidget(gb_model)
        lcol.addStretch(1)

        # ---------- 右列 ----------
        rcol = QVBoxLayout()
        rcol.setSpacing(8)

        gb_head = QGroupBox("头部姿态阈值")
        f3 = QFormLayout(gb_head)
        self.sp_yaw = _dspin(f3, "左右转头 (deg)", 5, 90)
        self.sp_pitch_up = _dspin(f3, "抬头 (deg)", 5, 90)
        self.sp_pitch_down = _dspin(f3, "低头 (deg)", 5, 90)
        self.sp_roll = _dspin(f3, "侧倾 (deg)", 5, 90)
        self.sp_head_dur = _dspin(f3, "持续时长 (s)", 0.2, 10.0)
        rcol.addWidget(gb_head)

        gb_fat = QGroupBox("疲劳 / 闭眼阈值")
        f4 = QFormLayout(gb_fat)
        self.sp_ear_closed = _dspin(f4, "EAR 闭眼阈值", 0.05, 0.5, 0.01)
        self.sp_closed_alarm = _dspin(f4, "持续闭眼告警 (s)", 0.5, 10.0)
        self.sp_perclos_win = _dspin(f4, "PERCLOS 窗口 (s)", 5.0, 120.0)
        self.sp_perclos_alarm = _dspin(f4, "PERCLOS 告警阈值", 0.05, 1.0, 0.01)
        rcol.addWidget(gb_fat)

        gb_sm = QGroupBox("吸烟 / 打电话阈值")
        f5 = QFormLayout(gb_sm)
        self.sp_sm_dur = _dspin(f5, "吸烟持续 (s)", 0.2, 10.0)
        self.sp_sm_dist = _dspin(f5, "手-嘴距离", 0.02, 0.6, 0.01)
        self.sp_ph_dur = _dspin(f5, "通话持续 (s)", 0.2, 10.0)
        self.sp_ph_ear = _dspin(f5, "手机-耳距离", 0.02, 0.6, 0.01)
        rcol.addWidget(gb_sm)

        gb_rec = QGroupBox("录像与存储")
        f6 = QFormLayout(gb_rec)
        self.txt_rec_dir = _file_row(f6, "录像目录", self._pick_rec_dir, directory=True)
        self.sp_seg = QSpinBox(); self.sp_seg.setRange(1, 120)
        f6.addRow("分段时长 (min)", self.sp_seg)
        self.sp_keep = QSpinBox(); self.sp_keep.setRange(1, 365)
        f6.addRow("保留天数", self.sp_keep)
        self.sp_maxgb = QDoubleSpinBox(); self.sp_maxgb.setRange(1, 500)
        f6.addRow("总量上限 (GB)", self.sp_maxgb)
        rcol.addWidget(gb_rec)

        gb_ui = QGroupBox("界面与曲线")
        f7 = QFormLayout(gb_ui)
        self.cmb_curve_win = QComboBox()
        for s in (30, 60, 120):
            self.cmb_curve_win.addItem(f"最近 {s} 秒", s)
        f7.addRow("默认曲线窗口", self.cmb_curve_win)
        self.sp_refresh = QDoubleSpinBox(); self.sp_refresh.setRange(1, 60)
        f7.addRow("曲线刷新频率 (Hz)", self.sp_refresh)
        self.chk_landmarks = QCheckBox("显示人脸框 / 稀疏轮廓（未开全量点时）")
        self.chk_boxes = QCheckBox("显示检测框")
        self.chk_axis = QCheckBox("显示头部坐标轴")
        self.chk_all_landmarks = QCheckBox("显示全部 478 个关键点")
        self.chk_decision_points = QCheckBox("突出判定依据（眼部点编号 / EAR 连线 / 姿态来源）")
        self.chk_fps = QCheckBox("画面内显示采集帧率")
        for c in (self.chk_landmarks, self.chk_boxes, self.chk_axis,
                  self.chk_all_landmarks, self.chk_decision_points, self.chk_fps):
            f7.addRow("", c)
        rcol.addWidget(gb_ui)

        # ---------- 训练（独立子进程，不阻塞监测） ----------
        gb_train = QGroupBox("模型训练（GPU 后台运行）")
        f8 = QFormLayout(gb_train)
        self.sp_tr_epochs = QSpinBox(); self.sp_tr_epochs.setRange(1, 1000)
        f8.addRow("训练轮数 (epoch)", self.sp_tr_epochs)
        self.sp_tr_batch = QSpinBox(); self.sp_tr_batch.setRange(1, 128)
        f8.addRow("批大小 (batch)", self.sp_tr_batch)
        self.cmb_tr_device = QComboBox()
        self.cmb_tr_device.addItem("自动 (优先 GPU)", "auto")
        self.cmb_tr_device.addItem("GPU (cuda:0)", "0")
        self.cmb_tr_device.addItem("CPU", "cpu")
        f8.addRow("训练设备", self.cmb_tr_device)

        tr_btns = QHBoxLayout()
        self.btn_train_start = QPushButton("开始训练")
        self.btn_train_stop = QPushButton("停止训练")
        self.btn_train_stop.setEnabled(False)
        tr_btns.addWidget(self.btn_train_start)
        tr_btns.addWidget(self.btn_train_stop)
        f8.addRow("", tr_btns)

        self.prg_train = QProgressBar()
        self.prg_train.setRange(0, 100)
        self.prg_train.setValue(0)
        self.prg_train.setTextVisible(True)
        f8.addRow("进度", self.prg_train)

        self.lbl_train = QLabel("未开始训练")
        self.lbl_train.setWordWrap(True)
        self.lbl_train.setStyleSheet(f"color:{TEXT_DIM}; font-size:11.5px;")
        f8.addRow("状态", self.lbl_train)

        self.txt_train_log = QPlainTextEdit()
        self.txt_train_log.setReadOnly(True)
        self.txt_train_log.setMaximumHeight(96)
        self.txt_train_log.setPlaceholderText("训练输出（末尾若干行）…")
        f8.addRow("输出", self.txt_train_log)

        hint = QLabel(
            "训练在独立子进程中运行，使用自己的 CUDA 上下文，"
            "因此训练期间实时监测照常进行，互不阻塞。"
        )
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color:{TEXT_DIM}; font-size:11px;")
        f8.addRow("", hint)
        rcol.addWidget(gb_train)

        rcol.addStretch(1)

        cols.addLayout(lcol, 1)
        cols.addLayout(rcol, 1)
        scroll.setWidget(body)
        outer.addWidget(scroll, 1)

    # ------------------------------------------------------------------
    def set_cameras(self, cameras: list[dict]) -> None:
        """更新摄像头下拉框(由主窗口按需扫描后调用)。"""
        self.cameras = cameras or []
        cur = self.cmb_cam.currentData()
        self.cmb_cam.clear()
        if self.cameras:
            for c in self.cameras:
                size = c.get("size")
                label = f"#{c['index']} {c['backend']}" + (f" {size[0]}x{size[1]}" if size else "")
                self.cmb_cam.addItem(label, c["index"])
            idx = self.cmb_cam.findData(cur) if cur is not None else -1
            self.cmb_cam.setCurrentIndex(idx if idx >= 0 else 0)
        else:
            self.cmb_cam.addItem("未检测到摄像头", cur if cur is not None else 0)

    # ------------------------------------------------------------------
    # 文件选择
    # ------------------------------------------------------------------
    def _pick(self, target: QLabel, title: str, filt: str, directory: bool = False) -> None:
        if directory:
            p = QFileDialog.getExistingDirectory(self, title, target.text() or ".")
        else:
            p, _ = QFileDialog.getOpenFileName(self, title, str(Path(target.text()).parent), filt)
        if p:
            target.setText(p)

    def _pick_face(self):
        self._pick(self.txt_face, "选择人脸关键点模型", "Task 模型 (*.task)")

    def _pick_hand(self):
        self._pick(self.txt_hand, "选择手部关键点模型", "Task 模型 (*.task)")

    def _pick_yolo(self):
        self._pick(self.txt_yolo, "选择 YOLO 权重", "PyTorch (*.pt);;ONNX (*.onnx)")

    def _pick_cig(self):
        self._pick(self.txt_cig, "选择香烟检测权重", "PyTorch (*.pt)")

    def _pick_rec_dir(self):
        self._pick(self.txt_rec_dir, "选择录像目录", "", directory=True)

    # ------------------------------------------------------------------
    # 读写配置
    # ------------------------------------------------------------------
    def load_from_config(self) -> None:
        c = self.cfg
        idx = self.cmb_cam.findData(c.camera.index)
        if idx >= 0:
            self.cmb_cam.setCurrentIndex(idx)
        ri = self.cmb_res.findData((c.camera.width, c.camera.height))
        self.cmb_res.setCurrentIndex(ri if ri >= 0 else 3)
        self.sp_fps.setValue(c.camera.fps)
        bi = self.cmb_backend.findData(c.camera.backend)
        self.cmb_backend.setCurrentIndex(bi if bi >= 0 else 0)
        self.chk_mirror.setChecked(c.camera.mirror)

        self.txt_face.setText(c.models.face_landmarker)
        self.txt_hand.setText(c.models.hand_landmarker)
        self.txt_yolo.setText(c.models.yolo_weights)
        self.txt_cig.setText(c.models.cigarette_weights)
        self._update_cig_state()
        di = self.cmb_device.findData(c.models.device)
        self.cmb_device.setCurrentIndex(di if di >= 0 else 0)
        self.sp_imgsz.setValue(c.models.imgsz)
        self.sp_conf.setValue(c.models.conf)

        self.sp_yaw.setValue(c.thresholds.head.yaw_limit)
        self.sp_pitch_up.setValue(c.thresholds.head.pitch_up_limit)
        self.sp_pitch_down.setValue(c.thresholds.head.pitch_down_limit)
        self.sp_roll.setValue(c.thresholds.head.roll_limit)
        self.sp_head_dur.setValue(c.thresholds.head.duration_s)

        self.sp_ear_closed.setValue(c.thresholds.fatigue.ear_closed)
        self.sp_closed_alarm.setValue(c.thresholds.fatigue.closed_alarm_s)
        self.sp_perclos_win.setValue(c.thresholds.fatigue.perclos_window_s)
        self.sp_perclos_alarm.setValue(c.thresholds.fatigue.perclos_alarm)

        self.sp_sm_dur.setValue(c.thresholds.smoking.duration_s)
        self.sp_sm_dist.setValue(c.thresholds.smoking.hand_mouth_dist)
        self.sp_ph_dur.setValue(c.thresholds.phone.duration_s)
        self.sp_ph_ear.setValue(c.thresholds.phone.ear_phone_dist)

        self.txt_rec_dir.setText(c.recording.dir)
        self.sp_seg.setValue(c.recording.segment_minutes)
        self.sp_keep.setValue(c.recording.max_days)
        self.sp_maxgb.setValue(c.recording.max_total_gb)

        wi = self.cmb_curve_win.findData(c.ui.curve_window_s)
        self.cmb_curve_win.setCurrentIndex(wi if wi >= 0 else 1)
        self.sp_refresh.setValue(c.ui.curve_refresh_hz)
        self.chk_landmarks.setChecked(c.ui.show_landmarks)
        self.chk_boxes.setChecked(c.ui.show_boxes)
        self.chk_axis.setChecked(c.ui.show_axis)
        self.chk_all_landmarks.setChecked(c.ui.show_all_landmarks)
        self.chk_decision_points.setChecked(c.ui.show_decision_points)
        self.chk_fps.setChecked(c.ui.show_fps)

        # 训练参数默认值（不写入配置文件，仅本次运行的启动参数）
        self.sp_tr_epochs.setValue(80)
        self.sp_tr_batch.setValue(8)
        di2 = self.cmb_tr_device.findData(c.models.device)
        self.cmb_tr_device.setCurrentIndex(di2 if di2 >= 0 else 0)

    # ------------------------------------------------------------------
    # 训练面板（由主窗口驱动）
    # ------------------------------------------------------------------
    def train_config(self) -> dict:
        """收集训练启动参数。"""
        return {
            "data": "data/dataset/data.yaml",
            "model": "models/yolo26n.pt",
            "epochs": int(self.sp_tr_epochs.value()),
            "batch": int(self.sp_tr_batch.value()),
            "device": str(self.cmb_tr_device.currentData() or "auto"),
            "project": "data/runs",
            "name": "cigarette",
        }

    def set_train_running(self, running: bool) -> None:
        self.btn_train_start.setEnabled(not running)
        self.btn_train_stop.setEnabled(running)

    def set_train_log(self, lines: list[str]) -> None:
        self._train_lines = list(lines)

    def update_train_progress(self, job) -> None:
        """由主窗口定时器调用，刷新训练进度显示。"""
        if job is None:
            self.lbl_train.setText("未开始训练")
            self.lbl_train.setStyleSheet(f"color:{TEXT_DIM}; font-size:11.5px;")
            return
        self.prg_train.setValue(int(job.progress * 100))
        color = OK if job.state == "finished" else (BAD if job.state == "failed" else ACCENT)
        self.lbl_train.setText(job.summary())
        self.lbl_train.setStyleSheet(f"color:{color}; font-size:11.5px;")
        lines = self._train_lines
        self.txt_train_log.setPlainText("\n".join(lines[-8:]))
        sb = self.txt_train_log.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _update_cig_state(self) -> None:
        w = self.txt_cig.text().strip()
        if w and Path(w).exists():
            self.lbl_cig_state.setText("已配置权重文件")
            self.lbl_cig_state.setStyleSheet(f"color:{OK}; font-size:11px;")
        else:
            self.lbl_cig_state.setText("未就绪：COCO 无香烟类别，需用训练模块产出权重")
            self.lbl_cig_state.setStyleSheet(f"color:{WARN}; font-size:11px;")

    def collect(self) -> AppConfig:
        """把界面上的值写回配置对象。"""
        c = deepcopy(self.cfg)
        c.camera.index = int(self.cmb_cam.currentData() or 0)
        w, h = self.cmb_res.currentData() or (1280, 720)
        c.camera.width, c.camera.height = int(w), int(h)
        c.camera.fps = int(self.sp_fps.value())
        c.camera.backend = str(self.cmb_backend.currentData() or "auto")
        c.camera.mirror = self.chk_mirror.isChecked()

        c.models.face_landmarker = self.txt_face.text().strip()
        c.models.hand_landmarker = self.txt_hand.text().strip()
        c.models.yolo_weights = self.txt_yolo.text().strip()
        c.models.cigarette_weights = self.txt_cig.text().strip()
        c.models.device = str(self.cmb_device.currentData() or "auto")
        c.models.imgsz = int(self.sp_imgsz.value())
        c.models.conf = float(self.sp_conf.value())

        c.thresholds.head.yaw_limit = self.sp_yaw.value()
        c.thresholds.head.pitch_up_limit = self.sp_pitch_up.value()
        c.thresholds.head.pitch_down_limit = self.sp_pitch_down.value()
        c.thresholds.head.roll_limit = self.sp_roll.value()
        c.thresholds.head.duration_s = self.sp_head_dur.value()

        c.thresholds.fatigue.ear_closed = self.sp_ear_closed.value()
        c.thresholds.fatigue.ear_open = max(self.sp_ear_closed.value() * 1.25, self.sp_ear_closed.value() + 0.02)
        c.thresholds.fatigue.closed_alarm_s = self.sp_closed_alarm.value()
        c.thresholds.fatigue.perclos_window_s = self.sp_perclos_win.value()
        c.thresholds.fatigue.perclos_alarm = self.sp_perclos_alarm.value()

        c.thresholds.smoking.duration_s = self.sp_sm_dur.value()
        c.thresholds.smoking.hand_mouth_dist = self.sp_sm_dist.value()
        c.thresholds.phone.duration_s = self.sp_ph_dur.value()
        c.thresholds.phone.ear_phone_dist = self.sp_ph_ear.value()

        c.recording.dir = self.txt_rec_dir.text().strip()
        c.recording.segment_minutes = int(self.sp_seg.value())
        c.recording.max_days = int(self.sp_keep.value())
        c.recording.max_total_gb = float(self.sp_maxgb.value())

        c.ui.curve_window_s = int(self.cmb_curve_win.currentData() or 60)
        c.ui.curve_refresh_hz = float(self.sp_refresh.value())
        c.ui.show_landmarks = self.chk_landmarks.isChecked()
        c.ui.show_boxes = self.chk_boxes.isChecked()
        c.ui.show_axis = self.chk_axis.isChecked()
        c.ui.show_all_landmarks = self.chk_all_landmarks.isChecked()
        c.ui.show_decision_points = self.chk_decision_points.isChecked()
        c.ui.show_fps = self.chk_fps.isChecked()
        return c

    def apply(self) -> None:
        cfg = self.collect()
        self.cfg = deepcopy(cfg)
        self._update_cig_state()
        self.lbl_status.setText("已应用（检测阈值下一帧生效；摄像头/模型改动需重启监测；录像配置下次录像生效）")
        self.applied.emit(cfg)

    def save(self) -> None:
        cfg = self.collect()
        self.cfg = deepcopy(cfg)
        try:
            p = save_config(cfg)
            self.lbl_status.setText(f"已保存到 {p.name}")
        except Exception as exc:  # noqa: BLE001
            self.lbl_status.setText(f"保存失败: {exc}")
            self.lbl_status.setStyleSheet(f"color:{BAD}; font-size:11.5px;")


def _dspin(form: QFormLayout, label: str, lo: float, hi: float, step: float = 1.0) -> QDoubleSpinBox:
    sp = QDoubleSpinBox()
    sp.setRange(lo, hi)
    sp.setSingleStep(step)
    sp.setDecimals(3 if step < 0.1 else 1)
    form.addRow(label, sp)
    return sp


def _file_row(form: QFormLayout, label: str, cb, directory: bool = False) -> QLabel:
    row = QHBoxLayout()
    lb = QLabel("--")
    lb.setStyleSheet(f"color:{TEXT_DIM}; font-size:11px;")
    lb.setTextInteractionFlags(Qt.TextSelectableByMouse)
    btn = QPushButton("…")
    btn.setFixedWidth(30)
    # 覆盖全局 padding，否则 30px 宽装不下文字
    btn.setStyleSheet("padding: 0px; font-size: 13px;")
    btn.setToolTip("浏览…")
    btn.clicked.connect(cb)
    row.addWidget(lb, 1)
    row.addWidget(btn)
    form.addRow(label, row)
    return lb


__all__ = ["SettingsPage"]

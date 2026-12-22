"""相机标定页面：实时棋盘格检测 -> 采集 -> 内参标定 -> 保存/加载 -> 零位校正。

界面分三块：
- 左：实时画面(叠加检测到的角点)
- 右上：棋盘格参数、采集/标定按钮、样本计数
- 右下：内参矩阵、畸变系数、重投影误差、每视图误差条
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ...calib.intrinsics import BoardSpec, Intrinsics, ZeroPose, calibrate_intrinsics, detect_corners
from ...core.logging_setup import get_logger
from ..theme import ACCENT, BAD, BORDER, OK, PANEL, TEXT, TEXT_DIM, WARN
from ..widgets.cards import Badge
from ..widgets.video_view import VideoView
from ..widgets.parameter_inputs import (
    ParameterComboBox as QComboBox,
    ParameterDoubleSpinBox as QDoubleSpinBox,
    ParameterSpinBox as QSpinBox,
)

log = get_logger("ui.calibration")


class CalibrationPage(QWidget):
    """标定页。摄像头由主窗口的采集源提供，这里只处理图像。"""

    start_preview = Signal()
    stop_preview = Signal()
    calibration_done = Signal(object)     # Intrinsics
    zero_pose_requested = Signal()
    zero_pose_done = Signal(object)       # ZeroPose
    MIN_ZERO_SAMPLES = 5

    def __init__(self, calib_path: str = "data/calibration.json",
                 zero_path: str = "data/zero_pose.json",
                 board: BoardSpec | None = None, parent=None):
        super().__init__(parent)
        self.calib_path = Path(calib_path)
        self.zero_path = Path(zero_path)
        self.spec = board or BoardSpec()
        self.views: list[np.ndarray] = []
        self.intrinsics: Intrinsics | None = None
        self.zero_pose: ZeroPose = ZeroPose()
        self._last_corners = None
        self._last_image_size: tuple[int, int] = (1280, 720)
        self._pose_samples: list[tuple[float, float, float]] = []
        self._ear_samples: list[float] = []
        self._zero_active = False
        self._build()
        self._load_existing()

    # ------------------------------------------------------------------
    def _build(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 8)
        root.setSpacing(10)

        # ---------- 左：预览 ----------
        left = QVBoxLayout()
        left.setSpacing(6)
        t = QLabel("相机标定")
        t.setObjectName("SectionTitle")
        left.addWidget(t)
        self.view = VideoView("点击「开始预览」显示摄像头画面")
        self.view.setMinimumSize(520, 300)
        left.addWidget(self.view, 1)

        row = QHBoxLayout()
        self.btn_preview = QPushButton("开始预览")
        self.btn_preview.setObjectName("Primary")
        self.btn_preview.clicked.connect(self._toggle_preview)
        row.addWidget(self.btn_preview)
        self.lbl_detect = QLabel("未检测到标定板")
        self.lbl_detect.setStyleSheet(f"color:{TEXT_DIM}; font-size:12px;")
        row.addWidget(self.lbl_detect, 1)
        left.addLayout(row)
        root.addLayout(left, 3)

        # ---------- 右：参数与控制 ----------
        right = QVBoxLayout()
        right.setSpacing(8)

        gb_board = QGroupBox("标定板参数")
        g = QGridLayout(gb_board)
        g.addWidget(QLabel("内角点列数"), 0, 0)
        self.sp_cols = QSpinBox(); self.sp_cols.setRange(3, 20); self.sp_cols.setValue(self.spec.cols)
        g.addWidget(self.sp_cols, 0, 1)
        g.addWidget(QLabel("内角点行数"), 1, 0)
        self.sp_rows = QSpinBox(); self.sp_rows.setRange(3, 20); self.sp_rows.setValue(self.spec.rows)
        g.addWidget(self.sp_rows, 1, 1)
        g.addWidget(QLabel("方格边长(mm)"), 2, 0)
        self.sp_sq = QDoubleSpinBox(); self.sp_sq.setRange(1.0, 200.0); self.sp_sq.setDecimals(1)
        self.sp_sq.setValue(self.spec.square_mm)
        g.addWidget(self.sp_sq, 2, 1)
        for w in (self.sp_cols, self.sp_rows, self.sp_sq):
            w.valueChanged.connect(self._on_board_changed)
        right.addWidget(gb_board)

        gb_cap = QGroupBox("采集与标定")
        c = QVBoxLayout(gb_cap)
        self.lbl_count = QLabel("已采集 0 张（建议 12~20 张，覆盖四角、多角度倾斜）")
        self.lbl_count.setWordWrap(True)
        self.lbl_count.setStyleSheet(f"color:{TEXT_DIM}; font-size:11.5px;")
        c.addWidget(self.lbl_count)
        rowb = QHBoxLayout()
        self.btn_capture = QPushButton("采集样本")
        self.btn_capture.clicked.connect(self.capture_sample)
        rowb.addWidget(self.btn_capture)
        self.btn_clear = QPushButton("清空")
        self.btn_clear.clicked.connect(self.clear_samples)
        rowb.addWidget(self.btn_clear)
        c.addLayout(rowb)
        self.btn_calibrate = QPushButton("执行标定")
        self.btn_calibrate.setObjectName("Primary")
        self.btn_calibrate.clicked.connect(self.run_calibration)
        c.addWidget(self.btn_calibrate)
        right.addWidget(gb_cap)

        gb_res = QGroupBox("标定结果")
        r = QVBoxLayout(gb_res)
        self.lbl_rms = QLabel("尚未标定")
        self.lbl_rms.setStyleSheet(f"color:{TEXT_DIM}; font-size:12px; font-weight:600;")
        r.addWidget(self.lbl_rms)
        self.txt_result = QTextEdit()
        self.txt_result.setReadOnly(True)
        self.txt_result.setFont(QFont("Consolas", 9))
        self.txt_result.setMinimumHeight(150)
        self.txt_result.setStyleSheet(
            f"background:{PANEL}; border:1px solid {BORDER}; border-radius:6px; color:{TEXT};"
        )
        r.addWidget(self.txt_result, 1)
        row2 = QHBoxLayout()
        self.btn_save = QPushButton("保存标定")
        self.btn_save.clicked.connect(self.save_calibration)
        row2.addWidget(self.btn_save)
        self.btn_load = QPushButton("加载标定")
        self.btn_load.clicked.connect(self._choose_load)
        row2.addWidget(self.btn_load)
        r.addLayout(row2)
        right.addWidget(gb_res, 1)

        gb_zero = QGroupBox("头部姿态零位校正")
        z = QVBoxLayout(gb_zero)
        hint = QLabel(
            "让驾驶员正视前方，点击按钮记录零位与睁眼基线（用于角度归零和 EAR 阈值）。\n"
            "采集期间会自动开启人脸检测并在下方显示画面，请保持面部在画面中央。"
        )
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color:{TEXT_DIM}; font-size:11px;")
        z.addWidget(hint)
        self.btn_zero = QPushButton("记录零位（3 秒）")
        self.btn_zero.clicked.connect(self.zero_pose_requested)
        z.addWidget(self.btn_zero)

        # 零位采集期间的小画面：让用户确认人脸已被识别到
        self.zero_preview = QLabel("采集期间在此显示画面")
        self.zero_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.zero_preview.setMinimumHeight(120)
        self.zero_preview.setStyleSheet(
            f"background:#101418; color:{TEXT_DIM}; border:1px solid #2a3138; font-size:11px;"
        )
        self.zero_preview.setVisible(False)
        z.addWidget(self.zero_preview)

        self.lbl_zero = QLabel("未校正")
        self.lbl_zero.setStyleSheet(f"color:{TEXT_DIM}; font-size:11.5px;")
        self.lbl_zero.setWordWrap(True)
        z.addWidget(self.lbl_zero)
        right.addWidget(gb_zero)

        # 零位采集计时器（真实 3 秒窗口，到点必定结束并给出结论）
        self._zero_timer = QTimer(self)
        self._zero_timer.setInterval(100)
        self._zero_timer.timeout.connect(self._on_zero_tick)
        self._zero_elapsed = 0.0
        self._zero_duration_s = 3.0

        rw = QWidget()
        rw.setLayout(right)
        rw.setFixedWidth(400)
        root.addWidget(rw)

    # ------------------------------------------------------------------
    # 预览
    # ------------------------------------------------------------------
    def _toggle_preview(self) -> None:
        if self.btn_preview.text() == "开始预览":
            self.btn_preview.setText("停止预览")
            self.start_preview.emit()
        else:
            self.btn_preview.setText("开始预览")
            self.stop_preview.emit()

    def set_preview_state(self, on: bool) -> None:
        self.btn_preview.setText("停止预览" if on else "开始预览")

    def _on_board_changed(self) -> None:
        self.spec = BoardSpec(self.sp_cols.value(), self.sp_rows.value(), float(self.sp_sq.value()))
        self.views.clear()
        self._update_count()

    def _update_count(self) -> None:
        self.lbl_count.setText(
            f"已采集 {len(self.views)} 张（建议 12~20 张，覆盖四角、多角度倾斜）"
        )

    # ------------------------------------------------------------------
    # 每帧更新(由主窗口调用)
    # ------------------------------------------------------------------
    def update_frame(self, bgr: np.ndarray) -> None:
        if bgr is None:
            return
        self._last_image_size = (bgr.shape[1], bgr.shape[0])
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        corners, method = detect_corners(gray, self.spec)
        vis = bgr.copy()
        if corners is not None:
            self._last_corners = corners
            cv2.drawChessboardCorners(vis, self.spec.pattern_size, corners, True)
            self.lbl_detect.setText(
                f"✓ 检测到标定板（{method}，{len(corners)} 个角点）"
            )
            self.lbl_detect.setStyleSheet(f"color:{OK}; font-size:12px; font-weight:600;")
        else:
            self._last_corners = None
            self.lbl_detect.setText("未检测到标定板，请让整个棋盘格进入画面")
            self.lbl_detect.setStyleSheet(f"color:{WARN}; font-size:12px;")
        self.view.set_image(vis)

    def capture_sample(self) -> bool:
        if self._last_corners is None:
            self.lbl_detect.setText("当前画面没有检测到标定板，无法采集")
            self.lbl_detect.setStyleSheet(f"color:{BAD}; font-size:12px; font-weight:600;")
            return False
        self.views.append(self._last_corners.copy())
        self._update_count()
        return True

    def clear_samples(self) -> None:
        self.views.clear()
        self._update_count()

    # ------------------------------------------------------------------
    # 标定
    # ------------------------------------------------------------------
    def run_calibration(self) -> None:
        if len(self.views) < 3:
            self.lbl_rms.setText(f"样本不足：至少 3 张，当前 {len(self.views)} 张")
            self.lbl_rms.setStyleSheet(f"color:{BAD}; font-size:12px; font-weight:600;")
            return
        try:
            cal = calibrate_intrinsics(self.views, self.spec, self._last_image_size, source="GUI 标定")
        except Exception as exc:  # noqa: BLE001
            self.lbl_rms.setText(f"标定失败: {exc}")
            self.lbl_rms.setStyleSheet(f"color:{BAD}; font-size:12px; font-weight:600;")
            log.error("标定失败: %s", exc)
            return
        self.intrinsics = cal
        self._show_result(cal)
        self.calibration_done.emit(cal)

    def _show_result(self, cal: Intrinsics) -> None:
        good = cal.rms < 0.5
        self.lbl_rms.setText(f"重投影 RMS = {cal.rms:.4f} px  ({'优秀' if good else '偏高，建议增加样本'})")
        self.lbl_rms.setStyleSheet(f"color:{OK if good else WARN}; font-size:12px; font-weight:600;")

        K = cal.K
        d = cal.dist.ravel()
        lines = [
            f"图像尺寸 : {cal.image_size[0]} x {cal.image_size[1]}",
            f"样本数量 : {cal.n_views}",
            "",
            "内参矩阵 K:",
            f"  [{K[0,0]:9.3f}  {K[0,1]:8.3f}  {K[0,2]:9.3f}]",
            f"  [{K[1,0]:9.3f}  {K[1,1]:8.3f}  {K[1,2]:9.3f}]",
            f"  [{K[2,0]:9.3f}  {K[2,1]:8.3f}  {K[2,2]:9.3f}]",
            "",
            "畸变系数:",
            f"  k1={d[0]:+.6f}  k2={d[1]:+.6f}",
            f"  p1={d[2]:+.6f}  p2={d[3]:+.6f}",
            f"  k3={d[4] if len(d)>4 else 0:+.6f}",
            "",
            "每视图重投影误差(px):",
            "  " + "  ".join(f"{v:.3f}" for v in cal.per_view_rms[:8]),
        ]
        if len(cal.per_view_rms) > 8:
            lines.append("  " + "  ".join(f"{v:.3f}" for v in cal.per_view_rms[8:16]))
        self.txt_result.setPlainText("\n".join(lines))

    def save_calibration(self) -> None:
        if self.intrinsics is None:
            self.lbl_rms.setText("还没有标定结果可保存")
            return
        self.calib_path.parent.mkdir(parents=True, exist_ok=True)
        self.intrinsics.save(self.calib_path)
        self.lbl_rms.setText(f"已保存到 {self.calib_path}")

    def _choose_load(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择标定文件", str(self.calib_path.parent), "JSON (*.json)")
        if not path:
            return
        try:
            self.intrinsics = Intrinsics.load(path)
            self._show_result(self.intrinsics)
            self.calib_path = Path(path)
            self.calibration_done.emit(self.intrinsics)
        except Exception as exc:  # noqa: BLE001
            self.lbl_rms.setText(f"加载失败: {exc}")

    def _load_existing(self) -> None:
        if self.calib_path.exists():
            try:
                self.intrinsics = Intrinsics.load(self.calib_path)
                self._show_result(self.intrinsics)
                self.lbl_rms.setText(f"已加载已有标定: RMS {self.intrinsics.rms:.4f}px")
            except Exception:  # noqa: BLE001
                pass
        if self.zero_path.exists():
            try:
                self.zero_pose = ZeroPose.load(self.zero_path)
                if self.zero_pose.coordinate_space == "camera":
                    self._update_zero_label()
                else:
                    self.zero_pose = ZeroPose()
                    self.lbl_zero.setText("旧版镜像零位已停用，请正视前方重新记录零位（原文件保留）")
            except Exception:  # noqa: BLE001
                pass

    # ------------------------------------------------------------------
    # 零位校正
    # ------------------------------------------------------------------
    @property
    def zero_active(self) -> bool:
        return self._zero_active

    def prepare_zero_capture(self) -> None:
        self.btn_zero.setEnabled(False)
        self.btn_zero.setText("正在准备…")
        self.zero_preview.setText("正在启动摄像头和人脸检测…")
        self.zero_preview.setVisible(True)
        self.lbl_zero.setText("准备就绪后开始 3 秒采集")
        self.lbl_zero.setStyleSheet(f"color:{ACCENT}; font-size:11.5px;")

    def start_zero_capture(self) -> None:
        """开始零位采集：真实 3 秒窗口，到点必定结束并给出明确结论。"""
        self._pose_samples.clear()
        self._ear_samples.clear()
        self._zero_frames_seen = 0
        self._zero_faces_seen = 0
        self._zero_elapsed = 0.0
        self._zero_started_at = time.monotonic()
        self._zero_active = True
        self.btn_zero.setEnabled(False)
        self.btn_zero.setText("采集中…")
        self.zero_preview.setVisible(True)
        self.zero_preview.setText("等待画面…")
        self.lbl_zero.setText("正在采集…请正视前方并保持面部在画面中")
        self.lbl_zero.setStyleSheet(f"color:{ACCENT}; font-size:11.5px;")
        self._zero_timer.start()

    def _on_zero_tick(self) -> None:
        self._zero_elapsed = time.monotonic() - self._zero_started_at
        remain = max(0.0, self._zero_duration_s - self._zero_elapsed)
        n_pose = len(self._pose_samples)
        if n_pose:
            status = f"已采集 {n_pose} 帧有效姿态"
        elif not self._zero_frames_seen:
            status = "等待分析画面"
        elif not self._zero_faces_seen:
            status = "尚未检测到人脸，请保持面部在画面中央"
        else:
            status = "已检测到人脸，等待有效姿态"
        self.lbl_zero.setText(f"采集中… 剩余 {remain:.1f}s — {status}")
        if self._zero_elapsed >= self._zero_duration_s:
            self.finish_zero_capture()

    def update_zero_preview(self, image) -> None:
        """零位采集期间显示实时画面(已缩放到预览区大小)。"""
        if not self._zero_active:
            return
        try:
            h, w = image.shape[:2]
            tw = max(self.zero_preview.width() - 4, 160)
            th = int(tw * h / max(w, 1))
            th = min(max(th, 80), 160)
            small = cv2.resize(image, (tw, th), interpolation=cv2.INTER_AREA)
            from PySide6.QtGui import QImage

            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            qimg = QImage(
                rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format.Format_RGB888
            ).copy()
            from PySide6.QtGui import QPixmap

            self.zero_preview.setPixmap(QPixmap.fromImage(qimg))
        except Exception:  # noqa: BLE001 - 预览失败不应影响采集
            pass

    def feed_zero_sample(self, yaw: float, pitch: float, roll: float, ear: float | None) -> bool:
        """接收采集窗口内的原始有效姿态。"""
        if (
            not self._zero_active
            or time.monotonic() - self._zero_started_at >= self._zero_duration_s
            or not np.isfinite([yaw, pitch, roll]).all()
        ):
            return False
        self._pose_samples.append((yaw, pitch, roll))
        if ear is not None and np.isfinite(ear) and ear > 0:
            self._ear_samples.append(ear)
        return True

    def note_zero_health(self, frames: int, faces: int) -> None:
        """记录分析画面数和检测到人脸的不同推理帧数。"""
        self._zero_frames_seen = frames
        self._zero_faces_seen = faces

    def abort_zero_capture(self, reason: str = "") -> None:
        """中止采集(例如流水线启动失败)。"""
        self._zero_active = False
        self._zero_timer.stop()
        self.btn_zero.setEnabled(True)
        self.btn_zero.setText("记录零位（3 秒）")
        self.zero_preview.setVisible(False)
        if reason:
            self.lbl_zero.setText(f"采集失败：{reason}")
            self.lbl_zero.setStyleSheet(f"color:{BAD}; font-size:11.5px;")

    def _zero_failure_reason(self) -> str:
        """根据分阶段计数判断失败发生在哪一环。"""
        f = self._zero_frames_seen
        face = self._zero_faces_seen
        ok = len(self._pose_samples)
        if f == 0:
            return (
                "采集失败：3 秒内没有收到任何画面帧。\n"
                "说明流水线没有在出图——请确认监测已启动、摄像头未被其它程序占用"
                "（可在「系统设置」或 tools/diag_camera.py 中排查）。"
            )
        if face == 0:
            return (
                f"采集失败：收到 {f} 帧画面，但一帧都没检测到人脸。\n"
                "请确认：① 面部完整在画面内且不太远 ② 光照充足、不要逆光 "
                "③ 没有口罩/手遮挡 ④ 摄像头对焦正常。"
            )
        if ok == 0:
            return (
                f"采集失败：{face} 帧检测到人脸，但姿态估计全部被判为无效。\n"
                "通常是头部角度过大(接近侧脸/仰头过低)或关键点抖动严重。\n"
                "请正对镜头、保持头部自然直立后重试，确认面部关键点清晰，"
                "并在正视前方时重新记录零位。"
            )
        return (
            f"采集失败：只收到 {ok} 帧有效姿态，至少需要 {self.MIN_ZERO_SAMPLES} 帧。"
            "请重试并保持面部稳定。"
        )

    def finish_zero_capture(self) -> None:
        self._zero_active = False
        self._zero_timer.stop()
        self.btn_zero.setEnabled(True)
        self.btn_zero.setText("记录零位（3 秒）")
        self.zero_preview.setVisible(False)

        if len(self._pose_samples) < self.MIN_ZERO_SAMPLES:
            self.lbl_zero.setText(self._zero_failure_reason())
            self.lbl_zero.setStyleSheet(f"color:{BAD}; font-size:11.5px;")
            return

        zp = ZeroPose.average(self._pose_samples)
        zp_ear = float(np.median(self._ear_samples)) if self._ear_samples else 0.0
        try:
            zp.save(self.zero_path, ear_open=zp_ear)
        except OSError as exc:
            self.abort_zero_capture(f"无法保存零位文件：{exc}")
            log.exception("无法保存零位")
            return
        self.zero_pose = zp
        self._update_zero_label(zp_ear)
        self.zero_pose_done.emit(zp)

    def _update_zero_label(self, ear_open: float | None = None) -> None:
        z = self.zero_pose
        txt = f"零位: Yaw {z.yaw:+.1f}°  Pitch {z.pitch:+.1f}°  Roll {z.roll:+.1f}°"
        if ear_open:
            txt += f"   睁眼基线 EAR {ear_open:.3f}"
        if z.samples:
            txt += f"\n(基于 {z.samples} 帧中位数)"
        self.lbl_zero.setText(txt)
        self.lbl_zero.setStyleSheet(f"color:{OK}; font-size:11.5px;")

    def load_zero_pose(self) -> ZeroPose:
        return self.zero_pose


__all__ = ["CalibrationPage"]

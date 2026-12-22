"""多线程推理流水线：采集 -> 推理 -> (GUI / 数据库 / 录像)。

线程模型
--------
::

    [CaptureThread] --frame_queue(丢最旧)--> [AnalyzeThread] --result_queue--> GUI 定时取
            |                                    |
            |---> [VideoRecorder 线程]            |---> [DbWriterThread] 批量写采样
                                                 |---> 事件回调 -> GUI/DB

- **采集**独占一个线程，保证摄像头读取节奏稳定(约 30fps)。
- **推理**线程里人脸每帧跑，手部/目标检测按各自频率跑并复用上次结果，
  避免 YOLO(CPU 约 40ms)阻塞整体。
- 所有队列有界：GUI 卡顿时丢旧结果，而不是无限堆积。
- 时间戳统一用 ``Frame.ts``(会话内单调秒)，贯穿视频/曲线/事件。
"""

from __future__ import annotations

import threading
import time
from copy import deepcopy
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import Callable


from ..behavior.engine import BehaviorEngine, EngineConfig
from ..behavior.detectors import FatigueConfig, HeadConfig, PhoneConfig, SmokingConfig
from ..calib.intrinsics import Intrinsics, ZeroPose
from ..capture.source import VideoSource
from ..config import AppConfig
from ..core.buffers import DropOldestQueue, FpsMeter, RateLimiter
from ..core.logging_setup import get_logger
from ..core.types import (
    AlertEvent,
    EyeState,
    FaceInfo,
    Frame,
    FrameAnalysis,
    HeadPose,
    ModuleStatus,
    ObjectDetections,
    PhoneState,
    SmokingState,
)
from ..perception.eyes import EyeAnalyzer, EyeThresholds
from ..perception.face import FaceAnalyzer, HandAnalyzer
from ..perception.headpose import HeadPoseEstimator, PoseConfig
from ..perception.objects import ObjectAnalyzer
from ..storage.db import Database
from ..storage.recorder import VideoRecorder

log = get_logger("pipeline")


@dataclass
class PipelineConfig:
    """流水线运行参数(由 AppConfig 映射而来)。"""

    face_hz: float = 30.0
    hand_hz: float = 12.0
    yolo_hz: float = 10.0
    max_queue: int = 4
    sample_hz: float = 2.0
    ema_alpha: float = 0.35
    # 478 关键点行为分类器（可选）：模型不存在时保持未就绪，不参与判定
    behavior_model: str = ""
    use_behavior: bool = False
    # 阈值
    head: HeadConfig = field(default_factory=HeadConfig)
    fatigue: FatigueConfig = field(default_factory=FatigueConfig)
    smoking: SmokingConfig = field(default_factory=SmokingConfig)
    phone: PhoneConfig = field(default_factory=PhoneConfig)
    eye: EyeThresholds = field(default_factory=EyeThresholds)
    use_hands: bool = True
    max_detection_age_s: float = 0.30  # 限频缓存最多复用 300ms（从采集时刻算）
    max_result_age_s: float = 0.50  # 队列/计算/显示合计超过 500ms 即失效

    @classmethod
    def from_app(cls, cfg: AppConfig) -> PipelineConfig:
        """启动和热更新共用完整映射，避免两个入口的阈值逐渐不一致。"""
        th = cfg.thresholds
        return cls(
            face_hz=cfg.inference.face_hz,
            hand_hz=cfg.inference.hand_hz,
            yolo_hz=cfg.inference.yolo_hz,
            max_queue=cfg.inference.max_queue,
            sample_hz=cfg.storage.sample_hz,
            ema_alpha=th.head.ema_alpha,
            behavior_model=cfg.models.behavior_weights,
            use_behavior=cfg.models.use_behavior,
            head=HeadConfig(**vars(th.head)),
            fatigue=FatigueConfig(
                closed_alarm_s=th.fatigue.closed_alarm_s,
                perclos_alarm=th.fatigue.perclos_alarm,
            ),
            smoking=SmokingConfig(**vars(th.smoking)),
            phone=PhoneConfig(
                conf=th.phone.conf,
                hand_phone_dist=th.phone.hand_phone_dist,
                ear_phone_dist=th.phone.ear_phone_dist,
                duration_s=th.phone.duration_s,
                view_pitch=th.phone.view_angle_pitch,
            ),
            eye=EyeThresholds(**vars(th.fatigue)),
        )


@dataclass
class PipelineStats:
    capture_fps: float = 0.0
    analyze_fps: float = 0.0
    face_ms: float = 0.0
    hand_ms: float = 0.0
    yolo_ms: float = 0.0
    total_ms: float = 0.0
    dropped_frames: int = 0
    cpu_percent: float = 0.0
    mem_mb: float = 0.0
    recording: bool = False
    behavior_ms: float = 0.0


class Pipeline:
    """采集-推理-存储流水线。GUI 通过回调拿到结果。"""

    def __init__(
        self,
        source: VideoSource,
        intrinsics: Intrinsics | None,
        zero_pose: ZeroPose | None,
        cfg: PipelineConfig,
        db: Database | None = None,
        recorder: VideoRecorder | None = None,
        face: FaceAnalyzer | None = None,
        hands: HandAnalyzer | None = None,
        objects: ObjectAnalyzer | None = None,
    ):
        self.source = source
        self.intrinsics = intrinsics
        self.zero_pose = zero_pose or ZeroPose()
        self.cfg = cfg
        self.db = db
        self.recorder = recorder

        # psutil 的 cpu_percent(interval=None) 首次调用必然返回 0.0(无基线)，
        # 这里先预热一次，保证界面上第一次读数就是真实值。
        try:
            import psutil

            psutil.cpu_percent(interval=None)
        except Exception:  # noqa: BLE001
            pass

        self._face = face or FaceAnalyzer()
        self._hands = (
            hands if hands is not None else (HandAnalyzer() if cfg.use_hands else None)
        )
        self._objects = objects

        self._engine = BehaviorEngine(
            EngineConfig(
                head=cfg.head,
                fatigue=cfg.fatigue,
                smoking=cfg.smoking,
                phone=cfg.phone,
                smoking_ready=bool(objects and objects.cigarette_ready),
                phone_ready=bool(objects and objects.phone_ready),
            )
        )
        self._eyes = EyeAnalyzer(cfg.eye)
        self._pose = HeadPoseEstimator(
            intrinsics, (1280, 720), PoseConfig(ema_alpha=cfg.ema_alpha)
        )

        # 478 关键点行为分类器（可选）：没有模型时保持未就绪，
        # 界面上显示"未就绪"，绝不用几何规则冒充模型输出。
        self._behavior = None
        self._behavior_ext = None
        self._behavior_ready = False
        if cfg.use_behavior and cfg.behavior_model:
            try:
                from ..behavior.classifier import BehaviorClassifier
                from ..behavior.landmarks import FeatureConfig, LandmarkFeatureExtractor

                clf = BehaviorClassifier()
                if clf.load(cfg.behavior_model):
                    self._behavior = clf
                    self._behavior_ext = LandmarkFeatureExtractor(FeatureConfig())
                    self._behavior_ready = True
                    log.info(
                        "行为分类器已加载: %s (%s)",
                        cfg.behavior_model,
                        clf.state_text(),
                    )
                else:
                    log.warning("行为分类模型未就绪: %s", clf.last_error)
            except Exception as exc:  # noqa: BLE001
                log.error("行为分类器加载异常: %s", exc)

        # 队列
        self._frames: DropOldestQueue[Frame] = DropOldestQueue(cfg.max_queue)
        self._results: DropOldestQueue[FrameAnalysis] = DropOldestQueue(cfg.max_queue)
        self._sample_buf: list[tuple] = []
        self._sample_lock = threading.Lock()

        # 线程与状态
        self._cap_thread: threading.Thread | None = None
        self._ana_thread: threading.Thread | None = None
        self._db_thread: threading.Thread | None = None
        self._running = threading.Event()
        self._stop = threading.Event()
        self._shutdown_thread: threading.Thread | None = None
        self._closed = False
        self._settings_lock = threading.Lock()
        self._pending_settings = None
        self.settings_revision = 0
        self.applied_settings_revision = 0
        self.module_errors: dict[str, str] = {}

        # 统计
        self._cap_fps = FpsMeter()
        self._ana_fps = FpsMeter()
        self._face_meter = FpsMeter()
        self._hand_meter = FpsMeter()
        self._yolo_meter = FpsMeter()
        self.stats = PipelineStats()

        # 回调
        self.on_result: Callable[[FrameAnalysis], None] | None = None
        self.on_event: Callable[[AlertEvent], None] | None = None
        self.on_error: Callable[[str], None] | None = None
        self.on_trace: Callable[[str, int, float, int], None] | None = None
        self.every_frame = False

        self.session_id: int | None = None
        self._last_pose: HeadPose | None = None
        self._frame_size = (1280, 720)
        # GUI 取画面用：采集线程写入最新一帧(不经过结果队列，避免拷贝)
        self.latest_frame: Frame | None = None
        self._started_monotonic = time.monotonic()
        self._last_result_monotonic: float | None = None
        self._last_result_ts = 0.0
        self._observations_expired = False
        self._last_eye_state = EyeState.UNKNOWN

        self._engine.set_event_sink(self._handle_event)

    # ------------------------------------------------------------------
    # 事件
    # ------------------------------------------------------------------
    def _handle_event(self, ev: AlertEvent) -> None:
        if self.db and self.session_id is not None:
            try:
                self.db.add_event(self.session_id, ev)
            except Exception as exc:  # noqa: BLE001
                log.error("事件入库失败: %s", exc)
        if self.on_event:
            try:
                self.on_event(ev)
            except Exception as exc:  # noqa: BLE001
                log.error("事件回调失败: %s", exc)

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------
    def start(self, session_note: str = "") -> bool:
        if self._closed or self._shutdown_thread is not None:
            return False
        if self._running.is_set():
            return True
        self._stop.clear()
        self._apply_pending_settings()
        self._engine.reset()
        self._eyes.reset()
        self._pose.reset()
        self._frames.clear()
        self._results.clear()
        self.latest_frame = None
        self._started_monotonic = time.monotonic()
        self._last_result_monotonic = None
        self._last_result_ts = 0.0
        self._observations_expired = False
        self._last_eye_state = EyeState.UNKNOWN

        if self.db:
            try:
                self.session_id = self.db.start_session(
                    camera=getattr(self.source, "info", ""),
                    calib=str(self.intrinsics.created_at)
                    if self.intrinsics
                    else "none",
                    note=session_note,
                    time_origin=(
                        datetime.now() - timedelta(seconds=self.source.ts)
                    ).isoformat(timespec="milliseconds"),
                )
            except Exception as exc:  # noqa: BLE001
                log.error("创建会话失败: %s", exc)
                self.session_id = None

        self._running.set()
        self._cap_thread = threading.Thread(
            target=self._capture_loop, name="Capture", daemon=True
        )
        self._ana_thread = threading.Thread(
            target=self._analyze_loop, name="Analyze", daemon=True
        )
        self._cap_thread.start()
        self._ana_thread.start()
        if self.db:
            self._db_thread = threading.Thread(
                target=self._db_loop, name="DbWriter", daemon=True
            )
            self._db_thread.start()
        log.info("流水线已启动 (session=%s)", self.session_id)
        return True

    @property
    def stopping(self) -> bool:
        return self._shutdown_thread is not None and self._shutdown_thread.is_alive()

    def stop(self, timeout: float | None = 2.5) -> bool:
        """请求退出并等待确认；超时保留所有句柄，调用者可用 timeout=0 轮询。"""
        if self._shutdown_thread is None:
            self._running.clear()
            self._stop.set()
            self._shutdown_thread = threading.Thread(
                target=self._finish_stop, name="PipelineShutdown", daemon=True
            )
            self._shutdown_thread.start()
        self._shutdown_thread.join(timeout=timeout)
        return not self._shutdown_thread.is_alive()

    def _finish_stop(self) -> None:
        # 生产者全部退出后才结束事件、冲刷采样、关闭录像和会话。
        for t in (self._cap_thread, self._ana_thread):
            if t is not None:
                t.join()

        # 关闭仍在进行的行为事件，避免丢事件
        try:
            self._engine.close_open_events(self._last_result_ts)
        except Exception:  # noqa: BLE001
            pass

        if self._db_thread is not None:
            self._db_thread.join()
        self._flush_samples()
        if self.recorder:
            self.recorder.stop(timeout=None)
        if self.db and self.session_id is not None:
            try:
                self.db.end_session(self.session_id)
            except Exception:  # noqa: BLE001
                pass
        log.info("流水线已停止")

    def _last_ts(self) -> float:
        return getattr(self, "_last_frame_ts", 0.0)

    # ------------------------------------------------------------------
    # 采集线程
    # ------------------------------------------------------------------
    def _capture_loop(self) -> None:
        fail = 0
        while not self._stop.is_set():
            try:
                frame = self.source.read()
            except Exception as exc:  # noqa: BLE001
                log.error("采集异常: %s", exc)
                frame = None
            if self._stop.is_set():
                break
            if frame is None:
                if self.source.exhausted:
                    break
                fail += 1
                if fail == 30 and self.on_error:
                    self.on_error("视频源无数据(摄像头可能被占用或已断开)")
                time.sleep(0.01)
                continue
            fail = 0
            self._last_frame_ts = frame.ts
            self._frame_size = frame.shape
            self.latest_frame = frame
            self._cap_fps.tick()
            if self.recorder and self.recorder.recording:
                self.recorder.submit(frame)
            depth = self._frames.put(frame)
            if self.on_trace:
                self._trace("capture", frame.index, depth)
        log.debug("采集线程退出")

    # ------------------------------------------------------------------
    # 推理线程
    # ------------------------------------------------------------------
    def _trace(
        self, stage: str, index: int, depth: int = 0, now: float | None = None
    ) -> None:
        if self.on_trace:
            self.on_trace(stage, index, time.monotonic() if now is None else now, depth)

    def _analyze_loop(
        self, next_frame: Callable[[], Frame | None] | None = None
    ) -> None:
        take_frame = next_frame or self._frames.get
        hand_limiter = RateLimiter(self.cfg.hand_hz)
        yolo_limiter = RateLimiter(self.cfg.yolo_hz)
        face_limiter = RateLimiter(self.cfg.face_hz)

        last_hands: list = []
        last_objs = ObjectDetections()
        last_face: FaceInfo | None = None
        last_pose: HeadPose | None = None
        last_face_frame_index: int | None = None
        last_raw_pose: HeadPose | None = None
        last_behavior: tuple[str, float] | None = None
        face_mono = hand_mono = object_mono = float("-inf")
        hand_frame_index = object_frame_index = None
        sample_period = 1.0 / max(0.1, self.cfg.sample_hz)
        next_sample_ts = 0.0

        while not self._stop.is_set():
            self._apply_pending_settings()
            frame = take_frame()
            if frame is None:
                if self.results_expired():
                    self._invalidate_observations()
                if self.source.exhausted and (
                    next_frame is not None
                    or (
                        self._cap_thread is not None and not self._cap_thread.is_alive()
                    )
                ):
                    break
                time.sleep(0.002)
                continue
            if time.monotonic() > frame.monotonic + self.cfg.max_result_age_s:
                self._trace("expired_before", frame.index)
                if self.results_expired():
                    self._invalidate_observations()
                continue
            t_frame = time.perf_counter()
            self._trace("analysis_start", frame.index)
            w, h = frame.shape
            self._frame_size = (w, h)
            if self._pose.image_size != (w, h):
                self._pose.set_intrinsics(self.intrinsics, (w, h))
                face_mono = hand_mono = object_mono = float("-inf")

            # ---- 人脸(每帧，按 face_hz 限制) ----
            face_ms = 0.0
            if self.every_frame or face_limiter.ready():
                self._trace("face", frame.index)
                (face, face_ms), face_ok = self._infer_safely(
                    "face",
                    lambda: self._face.analyze(
                        frame.image, frame.ts, self._eyes.threshold_closed
                    ),
                    (None, 0.0),
                    ready=self._face.ready,
                )
                face_mono = frame.monotonic if face_ok else float("-inf")
                last_face = face
                last_face_frame_index = frame.index
                last_raw_pose = None
                last_pose = None
                if face is not None:
                    # 优先用 MediaPipe 面部变换矩阵(稳定)，退化时才用 6 点 solvePnP
                    pose, _ = self._infer_safely(
                        "pose",
                        lambda: self._pose.estimate_from_face(face, (w, h)),
                        None,
                    )
                    last_raw_pose = pose
                    if pose is not None:
                        # 应用零位校正
                        yaw, pitch, roll = self.zero_pose.apply(
                            pose.yaw, pose.pitch, pose.roll
                        )
                        last_pose = HeadPose(
                            yaw,
                            pitch,
                            roll,
                            pose.rvec,
                            pose.tvec,
                            pose.reproj_error,
                            pose.valid,
                            pose.method,
                        )
                self._face_meter.tick(face_ms)

                # ---- 478 关键点行为分类（模型就绪时才计算）----
                if (
                    self._behavior_ready
                    and face is not None
                    and self._behavior_ext is not None
                ):
                    t_b = time.perf_counter()
                    feat = self._behavior_ext.extract(
                        face.landmarks,
                        ear=face.ear,
                        mar=face.mouth_open,
                        yaw=last_pose.yaw if last_pose else 0.0,
                        pitch=last_pose.pitch if last_pose else 0.0,
                        roll=last_pose.roll if last_pose else 0.0,
                    )
                    if feat is not None:
                        last_behavior, _ = self._infer_safely(
                            "behavior", lambda: self._behavior.predict(feat), None
                        )
                    self.stats.behavior_ms = (time.perf_counter() - t_b) * 1000.0
                elif face is None:
                    last_behavior = None

            # ---- 手部(低频) ----
            hand_ms = 0.0
            if self._hands is not None and (self.every_frame or hand_limiter.ready()):
                self._trace("hands", frame.index)
                (last_hands, hand_ms), hand_ok = self._infer_safely(
                    "hands",
                    lambda: self._hands.analyze(frame.image, frame.ts),
                    ([], 0.0),
                    ready=self._hands.ready,
                )
                hand_mono = frame.monotonic if hand_ok else float("-inf")
                hand_frame_index = frame.index
                self._hand_meter.tick(hand_ms)

            # ---- 目标检测(低频) ----
            yolo_ms = 0.0
            if self._objects is not None and (self.every_frame or yolo_limiter.ready()):
                self._trace("objects", frame.index)
                last_objs, _ = self._infer_safely(
                    "objects",
                    lambda: self._objects.detect_all(frame.image, frame.ts),
                    ObjectDetections(
                        ts=frame.ts,
                        statuses={
                            "phone": ModuleStatus.ERROR,
                            "cigarette": ModuleStatus.ERROR,
                        },
                    ),
                )
                for module in ("phone", "cigarette"):
                    self._report_health(module, last_objs.errors.get(module, ""))
                object_mono = frame.monotonic
                object_frame_index = frame.index
                yolo_ms = last_objs.latency_ms
                self._yolo_meter.tick(yolo_ms)

            if self._stop.is_set():
                break

            # ---- 眼部指标 ----
            now = time.monotonic()
            if now > frame.monotonic + self.cfg.max_result_age_s:
                self._trace("expired_after", frame.index)
                self._invalidate_observations()
                continue
            # A fresh frame can arrive while the worker was blocked, before its idle
            # branch had a chance to observe the gap.
            if self.results_expired():
                self._invalidate_observations()
            self._trace("fusion", frame.index, now=now)
            validity = {
                "face": now <= face_mono + self.cfg.max_detection_age_s,
                "hands": self._hands is None
                or now <= hand_mono + self.cfg.max_detection_age_s,
                "objects": self._objects is not None
                and now <= object_mono + self.cfg.max_detection_age_s,
            }
            validity["phone"] = validity["objects"] and last_objs.valid_for("phone")
            validity["cigarette"] = validity["objects"] and last_objs.valid_for(
                "cigarette"
            )
            current_face = last_face if validity["face"] else None
            current_pose = last_pose if validity["face"] else None
            current_hands = last_hands if validity["hands"] else []
            current_objs = last_objs if validity["objects"] else None
            if current_face is None:
                self._engine.invalidate(frame.ts, ("head", "fatigue"))
            elif current_pose is None or not current_pose.valid:
                self._engine.invalidate(frame.ts, ("head",))
            visible = current_face is not None
            ear = current_face.ear if current_face else None
            eye_m = self._eyes.update(frame.ts, ear, visible)

            # ---- 行为 ----
            fa = self._engine.update(
                frame.ts,
                frame.index,
                current_face,
                current_pose,
                current_hands,
                current_objs,
                eye_m,
                (w, h),
                validity=validity,
            )
            fa.eye_state = eye_m.state
            fa.ear = eye_m.ear
            fa.perclos = eye_m.perclos
            fa.closed_duration = eye_m.closed_duration
            fa.fatigue_score = eye_m.fatigue_score
            fa.hands = current_hands
            fa.face_frame_index = last_face_frame_index if validity["face"] else None
            fa.raw_pose = last_raw_pose if validity["face"] else None
            fa.hand_frame_index = hand_frame_index if validity["hands"] else None
            fa.object_frame_index = object_frame_index if validity["objects"] else None
            fa.validity = validity
            fa.frame = frame
            # 行为分类结果：模型未就绪时保持 None，界面据此显示"未就绪"
            fa.behavior = (
                last_behavior if self._behavior_ready and validity["face"] else None
            )
            total_ms = (time.perf_counter() - t_frame) * 1000.0
            fa.infer_ms = {
                "face": face_ms,
                "hand": hand_ms,
                "yolo": yolo_ms,
                "total": total_ms,
            }

            self._last_pose = current_pose
            self._ana_fps.tick(total_ms)
            self._last_result_monotonic = frame.monotonic
            self._last_result_ts = frame.ts
            self._observations_expired = False
            self._trace("published", frame.index)
            self._results.put(fa)

            # ---- 采样入库(限频) ----
            visibility_lost = (
                self._last_eye_state is not EyeState.UNKNOWN
                and fa.eye_state is EyeState.UNKNOWN
            )
            self._last_eye_state = fa.eye_state
            if self.db and (frame.ts >= next_sample_ts or visibility_lost):
                next_sample_ts = frame.ts + sample_period
                self._buffer_sample(fa)

            if self.on_result:
                try:
                    self.on_result(fa)
                except Exception as exc:  # noqa: BLE001
                    log.error("结果回调失败: %s", exc)

        log.debug("推理线程退出")

    # ------------------------------------------------------------------
    # 数据库线程
    # ------------------------------------------------------------------
    def _buffer_sample(self, analysis: FrameAnalysis) -> None:
        with self._sample_lock:
            self._sample_buf.append(Database.analysis_to_sample(analysis))
            if len(self._sample_buf) < 64:
                return
            rows, self._sample_buf = self._sample_buf, []
        self._write_samples(rows)

    def _write_samples(self, rows: list[tuple]) -> None:
        if not self.db or self.session_id is None or not rows:
            return
        try:
            self.db.add_samples(self.session_id, rows)
        except Exception as exc:  # noqa: BLE001
            log.error("采样入库失败: %s", exc)

    def _flush_samples(self) -> None:
        with self._sample_lock:
            buf, self._sample_buf = self._sample_buf, []
        if buf:
            self._write_samples(buf)

    def _db_loop(self) -> None:
        while not self._stop.wait(0.5):
            with self._sample_lock:
                buf, self._sample_buf = self._sample_buf, []
            if buf:
                self._write_samples(buf)

    # ------------------------------------------------------------------
    # GUI 取数据
    # ------------------------------------------------------------------
    def results_expired(self) -> bool:
        reference = self._last_result_monotonic
        if reference is None:
            reference = self._started_monotonic
        return (
            self._running.is_set()
            and time.monotonic() > reference + self.cfg.max_result_age_s
        )

    def _invalidate_observations(self) -> None:
        # Called only by the analysis worker; GUI never mutates its state machines.
        if not self._observations_expired:
            self._engine.invalidate(self._last_result_ts)
            self._eyes.update(self._last_result_ts, None, False)
            self._pose.reset()
            if self.db and self._last_result_monotonic is not None:
                self._buffer_sample(
                    FrameAnalysis(
                        ts=self._last_result_ts,
                        frame_index=-1,
                        smoking_state=SmokingState.UNKNOWN,
                        phone_state=PhoneState.UNKNOWN,
                    )
                )
            self._last_eye_state = EyeState.UNKNOWN
            self._observations_expired = True

    def poll_result(self) -> FrameAnalysis | None:
        """取最新分析结果(没有则返回 None)。"""
        latest = None
        while True:
            r = self._results.get()
            if r is None:
                break
            if r.frame is not None and self.frame_is_fresh(r.frame):
                if latest is not None:
                    self._trace("poll_skipped", latest.frame_index)
                latest = r
            else:
                self._trace("poll_expired", r.frame_index)
        return latest

    def frame_is_fresh(self, frame: Frame) -> bool:
        return time.monotonic() <= frame.monotonic + self.cfg.max_result_age_s

    def update_stats(self) -> PipelineStats:
        s = self.stats
        s.capture_fps = self._cap_fps.fps
        s.analyze_fps = self._ana_fps.fps
        if (
            self.latest_frame is None
            or time.monotonic() - self.latest_frame.monotonic
            > self.cfg.max_result_age_s
        ):
            s.capture_fps = 0.0
        if self.results_expired():
            s.analyze_fps = 0.0
        s.face_ms = self._face_meter.latency_ms
        s.hand_ms = self._hand_meter.latency_ms
        s.yolo_ms = self._yolo_meter.latency_ms
        s.total_ms = self._ana_fps.latency_ms
        s.dropped_frames = self._frames.dropped
        s.recording = bool(self.recorder and self.recorder.recording)
        try:
            import psutil

            s.cpu_percent = psutil.cpu_percent(interval=None)
            s.mem_mb = psutil.Process().memory_info().rss / (1024 * 1024)
        except Exception:  # noqa: BLE001
            pass
        return s

    # ------------------------------------------------------------------
    # 运行时调整
    # ------------------------------------------------------------------
    def set_thresholds(
        self,
        head: HeadConfig,
        fatigue: FatigueConfig,
        smoking: SmokingConfig,
        phone: PhoneConfig,
        eye: EyeThresholds | None = None,
    ) -> int:
        """提交独立快照，由分析线程在下一帧之前原子应用，避免 GUI 改写正在用的 FSM。"""
        with self._settings_lock:
            self.settings_revision += 1
            self._pending_settings = deepcopy(
                (
                    head,
                    fatigue,
                    smoking,
                    phone,
                    eye or self.cfg.eye,
                    self.settings_revision,
                )
            )
            return self.settings_revision

    def _apply_pending_settings(self) -> None:
        with self._settings_lock:
            pending, self._pending_settings = self._pending_settings, None
        if pending is None:
            return
        head, fatigue, smoking, phone, eye, revision = pending
        # 变更判据后重新累计候选状态；历史事件在旧判据的最后有效时刻结束。
        for name, value in (
            ("head", head),
            ("fatigue", fatigue),
            ("smoking", smoking),
            ("phone", phone),
        ):
            if getattr(self.cfg, name) != value or (
                name == "fatigue" and self.cfg.eye != eye
            ):
                self._engine.invalidate(self._last_result_ts, (name,))
        if self.cfg.eye != eye:
            self._eyes.reset()
        self.cfg.head = head
        self.cfg.fatigue = fatigue
        self.cfg.smoking = smoking
        self.cfg.phone = phone
        self._engine.cfg.head = head
        self._engine.cfg.fatigue = fatigue
        self._engine.cfg.smoking = smoking
        self._engine.cfg.phone = phone
        self._engine.head.cfg = head
        self._engine.fatigue.cfg = fatigue
        self._engine.smoking.cfg = smoking
        self._engine.phone.cfg = phone
        self._engine.head.fsm.min_on_s = head.duration_s
        self._engine.fatigue.fsm.min_on_s = fatigue.duration_s
        self._engine.smoking.fsm.min_on_s = smoking.duration_s
        self._engine.phone.fsm.min_on_s = phone.duration_s
        for behavior in (
            self._engine.head,
            self._engine.fatigue,
            self._engine.smoking,
            self._engine.phone,
        ):
            behavior.fsm.min_off_s = behavior.cfg.release_s
            if hasattr(behavior.cfg, "score_smooth"):
                behavior.fsm.score_smooth = behavior.cfg.score_smooth
        self.cfg.eye = eye
        self._eyes.th = eye
        self._pose.cfg.ema_alpha = self.cfg.head.ema_alpha
        for e in self._pose._ema:
            e.alpha = self.cfg.head.ema_alpha
        self.applied_settings_revision = revision

    def _report_health(self, name: str, error: str) -> None:
        previous = self.module_errors.get(name, "")
        if error:
            self.module_errors[name] = error
        else:
            self.module_errors.pop(name, None)
        if error != previous and self.on_error:
            label = {
                "face": "人脸",
                "hands": "手部",
                "pose": "姿态",
                "phone": "手机",
                "cigarette": "香烟",
                "behavior": "行为分类",
            }.get(name, name)
            self.on_error(
                f"{label}：{error}，相关判断不可用" if error else f"{label}推理已恢复"
            )

    def _infer_safely(self, name, operation, fallback, ready=True):
        try:
            if not ready:
                raise RuntimeError("模型未就绪")
            result = operation()
        except Exception as exc:
            self._report_health(name, f"推理失败: {exc}")
            return fallback, False
        self._report_health(name, "")
        return result, True

    def set_module_status(self, smoking_ready: bool, phone_ready: bool) -> None:
        self._engine.set_module_status(smoking_ready, phone_ready)

    def set_baseline(self, zero: ZeroPose, ear_open: float | None = None) -> None:
        self.zero_pose = zero
        if ear_open:
            self._eyes.set_baseline(ear_open)

    def close(self, timeout: float | None = 2.5) -> bool:
        if self._closed:
            return True
        if not self.stop(timeout=timeout):
            return False
        if self._face:
            self._face.close()
        if self._hands:
            self._hands.close()
        self._closed = True
        return True


__all__ = ["Pipeline", "PipelineConfig", "PipelineStats"]

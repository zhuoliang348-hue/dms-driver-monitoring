"""Deterministic offline checks and an optional integration check on native Qt."""

from __future__ import annotations

import argparse
import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2

from benchmark_pipeline import (
    ROOT,
    ScheduledSource,
    SyntheticFace,
    SyntheticHands,
    SyntheticObjects,
)
from dms.app import pipeline as runtime
from dms.app.pipeline import Pipeline, PipelineConfig
from dms.behavior.engine import BehaviorEngine, EngineConfig
from dms.capture.source import VideoFileSource
from dms.config import load_config
from dms.core.buffers import DropOldestQueue
from dms.core.types import (
    EyeState,
    Frame,
    FrameAnalysis,
    ModuleStatus,
    ObjectDetections,
    PhoneState,
    SmokingState,
)
from dms.perception.eyes import EyeAnalyzer, EyeThresholds
from dms.storage.db import Database
from dms.storage.statistics import eye_summary


class Clock:
    now = 100.0

    def read(self):
        return self.now

    def api(self):
        return SimpleNamespace(monotonic=self.read, perf_counter=self.read)


def pipeline(db=None):
    source = ScheduledSource(None, 4, 30)
    cfg = PipelineConfig(hand_hz=1, yolo_hz=1, face_hz=1, sample_hz=10)
    return Pipeline(
        source,
        None,
        None,
        cfg,
        db=db,
        face=SyntheticFace(),
        hands=SyntheticHands(),
        objects=SyntheticObjects(),
    )


def analyze_timeline(p, timeline, clock):
    results = []
    p.on_result = results.append
    p._started_monotonic = clock.now + timeline[0][1]
    p._running.set()
    frames = iter(timeline)

    def feed():
        item = next(frames, None)
        if item is None:
            p.source.ended = True
            return None
        index, ts, age = item
        clock.now = 100 + ts
        return Frame(index, ts - age, p.source.image, clock.now - age)

    with patch.object(runtime, "time", clock.api()):
        p._analyze_loop(feed)
    return results


class PipelineChecks(unittest.TestCase):
    def test_queue_preserves_last_four(self):
        q = DropOldestQueue(4)
        peak = max(q.put(i) for i in range(1, 7))
        self.assertEqual(peak, 4)
        self.assertEqual(q.dropped, 2)
        self.assertEqual([q.get() for _ in range(5)], [3, 4, 5, 6, None])

    def test_detection_cache_age_boundaries(self):
        p = pipeline()
        try:
            fa = analyze_timeline(
                p, [(1, 0, 0), (2, 0.299, 0), (3, 0.300, 0), (4, 0.301, 0)], Clock()
            )
            self.assertEqual(
                [f.validity["phone"] for f in fa], [True, True, True, False]
            )
            self.assertEqual([f.face_frame_index for f in fa], [1, 1, 1, None])
            self.assertEqual(fa[-1].eye_state, EyeState.UNKNOWN)
        finally:
            self.assertTrue(p.close())

    def test_result_age_boundaries(self):
        p = pipeline()
        clock = Clock()
        p._running.set()
        p._last_result_monotonic = 100
        try:
            with patch.object(runtime, "time", clock.api()):
                for dt, valid in ((0.499, True), (0.500, True), (0.501, False)):
                    clock.now = 100 + dt
                    p._results.put(
                        FrameAnalysis(0, 1, frame=Frame(1, 0, p.source.image, 100))
                    )
                    self.assertEqual(p.poll_result() is not None, valid)
                    self.assertEqual(p.results_expired(), not valid)
        finally:
            self.assertTrue(p.close())

    def test_slow_inference_and_fresh_recovery(self):
        p = pipeline()
        clock = Clock()
        original = p._face.analyze
        traces = []
        p.every_frame = True

        def delay(image, ts, threshold):
            clock.now += (0.1, 0.3, 0.6, 0)[int(ts)]
            return original(image, ts, threshold)

        p._face.analyze = delay
        p.on_trace = lambda stage, index, *_: traces.append((stage, index))
        try:
            fa = analyze_timeline(
                p, [(1, 0, 0), (2, 1, 0), (3, 2, 0), (4, 3, 0), (5, 4, 0.501)], clock
            )
            self.assertEqual([f.frame_index for f in fa], [1, 2, 4])
            self.assertTrue(fa[0].validity["face"])
            self.assertIn(("expired_after", 3), traces)
            self.assertIn(("expired_before", 5), traces)
            self.assertEqual(fa[-1].closed_duration, 0)
        finally:
            self.assertTrue(p.close())

    def test_gap_excluded_from_perclos(self):
        eye = EyeAnalyzer(EyeThresholds(perclos_min_window_s=0.01))
        eye.update(1.0, 0.25)
        eye.update(1.1, 0.25)
        self.assertEqual(eye.update(1.2, None, False).state, EyeState.UNKNOWN)
        resumed = eye.update(1.8, 0.05)
        self.assertEqual(resumed.closed_total, 0)
        self.assertEqual(resumed.perclos, 0)
        self.assertEqual(resumed.closed_duration, 0)

    def test_history_does_not_bridge_a_subsecond_outage(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "benchmark_runs") as tmp:
            db = Database(Path(tmp) / "isolated.sqlite3")
            p = pipeline(db)
            p.every_frame = True
            p.session_id = db.start_session()
            try:
                results = analyze_timeline(
                    p, [(1, 0, 0), (2, 0.15, 0), (3, 0.87, 0), (4, 1, 0)], Clock()
                )
                self.assertEqual(len(results), 4)
                p._flush_samples()
                self.assertAlmostEqual(eye_summary(db)["valid_s"], 0.28)
            finally:
                self.assertTrue(p.close())
                db.close()

    def test_module_failure_and_recovery_are_independent(self):
        e = BehaviorEngine(EngineConfig(phone_ready=True, smoking_ready=True))
        bad = ObjectDetections(statuses={"phone": ModuleStatus.ERROR})
        fail = e.update(0, 1, None, None, [], bad)
        okay = e.update(0.1, 2, None, None, [], ObjectDetections())
        self.assertEqual(
            (fail.phone_state, fail.smoking_state),
            (PhoneState.UNKNOWN, SmokingState.ABSENT),
        )
        self.assertEqual(okay.phone_state, PhoneState.ABSENT)

    def test_occlusion_resets_fatigue_hysteresis(self):
        p = pipeline()
        p.every_frame = True
        p._face.exercise = True
        p._engine.fatigue.fsm.state.on = True
        try:
            fa = analyze_timeline(p, [(1, 6.1, 0)], Clock())
            self.assertEqual(fa[0].eye_state, EyeState.UNKNOWN)
            self.assertFalse(p._engine.fatigue.fsm.state.on)
            self.assertFalse(fa[-1].alerts)
        finally:
            self.assertTrue(p.close())

    def test_file_has_distinct_eof(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "benchmark_runs") as tmp:
            path = Path(tmp) / "test.avi"
            video = cv2.VideoWriter(
                str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (640, 360)
            )
            self.assertTrue(video.isOpened())
            try:
                for _ in range(3):
                    video.write(pipeline_image())
            finally:
                video.release()
            src = VideoFileSource(path, realtime=False)
            try:
                self.assertTrue(all(src.read() is not None for _ in range(3)))
                self.assertIsNone(src.read())
                self.assertTrue(src.exhausted)
            finally:
                src.close()


def pipeline_image():
    return ScheduledSource(None, 1, 30).image


def check_gui(out):
    """Exercise actual MainWindow/VideoView with deterministic models and a real time source."""
    from PySide6.QtWidgets import QApplication
    from dms.ui import main_window as ui
    from dms.ui.theme import apply_theme

    app = QApplication([])
    app.setQuitOnLastWindowClosed(False)
    apply_theme(app)
    cfg = load_config()
    cfg.storage.db = str(out / "gui.sqlite3")
    cfg.storage.export_dir = str(out / "exports")
    cfg.recording.dir = str(out / "recordings")
    cfg.models.cigarette_weights = ""
    window = ui.MainWindow(cfg)
    window._exit_confirmed = True
    window._ensure_models = lambda: True
    window._update_module_badges = lambda: None
    window._face = SyntheticFace(exercise=True)
    window._hands = SyntheticHands()
    window._objects = SyntheticObjects(0, True)
    src = ScheduledSource(None, 12, 30, exercise=True)
    window._make_source = lambda: src
    records = {
        "frames": [],
        "changes": [],
        "geometry_checks": 0,
        "cached_overlays_suppressed": 0,
    }
    view = window.page_monitor.video
    original = ui.annotate
    submit = view.set_image
    pending = None
    current_index = None
    paint = view.paintEvent
    painted = set()
    mismatches = []
    slow_overlay_frames = set()
    window.show()

    def verify_geometry(image, fa, **kwargs):
        nonlocal pending
        records["geometry_checks"] += 1
        pending = fa
        for overlay, index in (
            (fa.face, fa.face_frame_index),
            (fa.hands, fa.hand_frame_index),
            (fa.objects, fa.object_frame_index),
        ):
            present = bool(overlay)
            if present and fa.frame_index != index:
                mismatches.append(fa.frame_index)
            if index is not None and index != fa.frame_index and not present:
                records["cached_overlays_suppressed"] += 1
        if 7.5 < src.ts < 7.8 and not slow_overlay_frames:
            slow_overlay_frames.add(fa.frame_index)
            time.sleep(0.505)
        return original(image, fa, **kwargs)

    def collect_submission(image):
        nonlocal current_index
        current_index = pending.frame_index
        now = time.monotonic()
        records["frames"].append(
            {
                "index": current_index,
                "submit_s": now - src._t0,
                "age_ms": (now - pending.frame.monotonic) * 1000,
            }
        )
        submit(image)

    def collect_paint(event):
        paint(event)
        if view._pixmap is not None and current_index is not None:
            painted.add(current_index)

    view.set_image = collect_submission
    view.paintEvent = collect_paint

    def pump_until(test, deadline):
        while not test() and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.004)
        assert test(), "Qt integration deadline exceeded"

    try:
        with patch.object(ui, "annotate", verify_geometry):
            src._t0 = time.monotonic()
            window.start_monitoring()
            p = window.pipeline
            assert p is not None
            last = None
            while src.ts < 11.7:
                app.processEvents()
                now = src.ts
                unavailable = window._result_unavailable
                if unavailable != last:
                    records["changes"].append(
                        {
                            "s": now,
                            "unknown": unavailable,
                            "cleared": view._pixmap is None,
                        }
                    )
                    last = unavailable
                time.sleep(0.004)
            assert not mismatches, mismatches
            assert records["cached_overlays_suppressed"] > 0
            assert any(
                4.35 < r["s"] < 5.2 and r["unknown"] and r["cleared"]
                for r in records["changes"]
            )
            assert any(
                5.2 <= r["s"] < 5.7 and not r["unknown"] for r in records["changes"]
            )
            assert all(r["age_ms"] <= 500 + 2 for r in records["frames"])
            assert slow_overlay_frames and not slow_overlay_frames.intersection(painted)
            records["expired_during_overlay"] = list(slow_overlay_frames)
            assert len(painted) > 0
            records["unique_painted"] = len(painted)
            records["qt_platform"] = app.platformName()
            print(
                f"Qt {app.platformName()}: {len(painted)} unique frames painted and {records['geometry_checks']} geometry submissions"
            )
            window.stop_monitoring()
            pump_until(lambda: window.pipeline is None, time.monotonic() + 6)
            assert not any(
                t.is_alive() for t in (p._cap_thread, p._ana_thread, p._db_thread)
            )
    finally:
        window.close()
        pump_until(lambda: not window.isVisible(), time.monotonic() + 10)
        (out / "gui.json").write_text(json.dumps(records, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "benchmark_runs/gui")
    args = parser.parse_args()
    parent = ROOT / "benchmark_runs"
    if parent.resolve() != parent:
        parser.error("benchmark_runs must be a local project directory")
    parent.mkdir(exist_ok=True)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(PipelineChecks)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if args.gui:
        output = args.output.resolve()
        if output == parent or not output.is_relative_to(parent):
            parser.error("output must be a new directory in benchmark_runs")
        output.mkdir(parents=True)
        check_gui(output)
    return int(not result.wasSuccessful())


if __name__ == "__main__":
    raise SystemExit(main())

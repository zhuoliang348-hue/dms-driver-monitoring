"""Local DMS benchmark. Writes timing metadata only, with no camera or production DB."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dms.app.pipeline import Pipeline, PipelineConfig
from dms.calib.intrinsics import Intrinsics, ZeroPose
from dms.capture.source import VideoFileSource, VideoSource
from dms.config import DEFAULT_CONFIG_PATH, load_config, resolve_path
from dms.core.types import Box, EyeState, FaceInfo, Frame, ObjectDetections
from dms.perception.face import FaceAnalyzer, HandAnalyzer
from dms.perception.objects import ObjectAnalyzer

MODES = ("serial", "threaded", "split")
STAGES = ("face", "hands", "objects")


def file_hash(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class ScheduledSource(VideoSource):
    """Same nominal CFR timeline for every mode, including frames serial cannot reach."""

    def __init__(self, video, seconds, fps, exercise=False):
        super().__init__()
        self.file = VideoFileSource(video, realtime=False) if video else None
        self.fps = self.file._fps if self.file else fps
        self.count = max(1, math.floor(seconds * self.fps))
        if self.file and self.file._n:
            self.count = min(self.count, self.file._n)
        self.exercise = exercise
        self.image = np.zeros((360, 640, 3), dtype=np.uint8)
        self.slot = 0
        self.ended = False
        self.records = {}
        self.read_errors = []
        self.cutoff = float("inf")

    @property
    def info(self):
        return "benchmark"

    @property
    def exhausted(self):
        return self.ended

    def _read_frame(self):
        if self.file is None:
            return self.image
        frame = self.file.read()
        return frame.image if frame is not None else None

    def read(self):
        if self.slot >= self.count or time.monotonic() >= self.cutoff:
            self.ended = True
            return None
        self.slot += 1
        ts = (self.slot - 1) / self.fps
        due = self._t0 + ts
        if (wait := due - time.monotonic()) > 0:
            time.sleep(wait)
        row = self.records.setdefault(self.slot, {"planned_s": ts})
        if self.exercise and (2.0 <= ts < 2.13 or 4.0 <= ts < 5.2):
            row["missing"] = 1
            return None
        try:
            image = self._read_frame()
        except cv2.error as exc:
            self.read_errors.append(type(exc).__name__)
            image = None
        if image is None:
            self.ended = True
            row["missing"] = 1
            if self.file and not self.file.exhausted:
                self.read_errors.append("decode ended before the expected frame count")
            return None
        now = time.monotonic()
        row["captured_s"] = now - self._t0
        return Frame(self.slot, ts, image, now)

    def release(self):
        if self.file:
            self.file.close()


class SyntheticFace:
    ready = True

    def __init__(self, delay_ms=0, exercise=False):
        self.delay_ms = delay_ms
        self.exercise = exercise
        self.landmarks = np.full((478, 2), 0.5)
        self.transform = np.eye(4)

    def analyze(self, image, ts, threshold):
        start = time.perf_counter()
        delay = self.delay_ms
        if self.exercise and 8 <= ts < 11:
            delay = (100, 300, 600)[int(ts) - 8]
        if delay:
            time.sleep(delay / 1000)
        elapsed = (time.perf_counter() - start) * 1000
        if self.exercise and 6 <= ts < 7:
            return None, elapsed
        ear = 0.06 if 3 <= ts < 5.9 else 0.27
        return FaceInfo(
            (0, 0, 100, 100),
            self.landmarks,
            ear,
            ear,
            ear,
            EyeState.CLOSED if ear < threshold else EyeState.OPEN,
            transform=self.transform,
        ), elapsed

    def close(self):
        pass


class SyntheticHands:
    ready = True

    def analyze(self, image, ts):
        return [], 0.0

    def close(self):
        pass


class SyntheticObjects:
    phone_ready = cigarette_ready = True

    def __init__(self, delay_ms=0, exercise=False, target_start=1.05):
        self.delay_ms = delay_ms
        self.exercise = exercise
        self.target_start = target_start

    def detect_all(self, image, ts):
        start = time.perf_counter()
        if self.delay_ms:
            time.sleep(self.delay_ms / 1000)
        if self.exercise and 7 <= ts < 7.5:
            raise RuntimeError("controlled detector failure")
        boxes = (
            [Box(20, 20, 40, 80, 0.9, 0, "phone")]
            if self.target_start <= ts < self.target_start + 0.07
            else []
        )
        return ObjectDetections(boxes, (time.perf_counter() - start) * 1000, ts)


def time_stats(values):
    if not values:
        return {"p50": None, "p95": None, "n": 0}
    p50, p95 = np.percentile(values, [50, 95])
    return {"p50": round(float(p50), 3), "p95": round(float(p95), 3), "n": len(values)}


def rss_cpu(process):
    return {
        "cpu_pct": process.cpu_percent(),
        "rss_mib": round(process.memory_info().rss / 2**20, 2),
        "os_threads": process.num_threads(),
    }


def gpu_snapshot():
    name = shutil.which("nvidia-smi")
    if name is None:
        return None
    query = "--query-gpu=name,utilization.gpu,memory.used,memory.total"
    try:
        p = subprocess.run(
            [name, query, "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=3,
            check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return p.stdout.strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        return None


def make_pipeline(args, source, mode):
    config = load_config()
    cfg = PipelineConfig.from_app(config)
    if not source.file:
        face = SyntheticFace(args.face_ms, args.exercise)
        hands = SyntheticHands()
        objects = SyntheticObjects(args.yolo_ms, args.exercise, args.warmup + 1.05)
        cfg.use_behavior = False
        intrinsics = zero = None
        devices = {
            "face": "mock",
            "hands": "mock",
            "phone": "mock",
            "cigarette": "mock",
        }
    else:
        model = config.models
        face = FaceAnalyzer(resolve_path(model.face_landmarker))
        hands = HandAnalyzer(resolve_path(model.hand_landmarker))
        try:
            if not face.ready or not hands.ready:
                raise RuntimeError("face or hand model failed to load")
            objects = ObjectAnalyzer(
                yolo_weights=str(resolve_path(model.yolo_weights)),
                cigarette_weights=str(resolve_path(model.cigarette_weights))
                if model.cigarette_weights
                else "",
                device=args.device,
                imgsz=model.imgsz,
                conf=model.conf,
                iou=model.iou,
                half=model.half,
                lazy_cigarette=False,
            )
            if not objects.phone_ready or (
                model.cigarette_weights and not objects.cigarette_ready
            ):
                raise RuntimeError(
                    f"configured YOLO model failed to load: {objects.device_summary()}"
                )
            devices = {
                "face": "cpu",
                "hands": "cpu",
                "phone": objects.phone.device,
                "cigarette": objects._cig.device if objects.cigarette_ready else None,
                "half": objects.half_active,
                "requested": args.device,
            }
            if args.device == "cuda" and not objects.phone.device.startswith("cuda"):
                raise RuntimeError(
                    "CUDA requested but actual YOLO device fell back to CPU"
                )
            intrinsics_path = resolve_path(config.calib.file)
            zero_path = resolve_path(config.calib.zero_pose_file)
            intrinsics = (
                Intrinsics.load(intrinsics_path) if intrinsics_path.is_file() else None
            )
            zero = ZeroPose.load(zero_path) if zero_path.is_file() else None
        except BaseException:
            face.close()
            hands.close()
            raise
    p = Pipeline(source, intrinsics, zero, cfg, face=face, hands=hands, objects=objects)
    if source.file and zero_path.is_file():
        p._eyes.set_baseline(
            json.loads(zero_path.read_text(encoding="utf-8")).get("ear_open", 0)
        )
    p.every_frame = mode != "split"
    return p, devices


def calculate(source, pipeline, rows, start, end, resources):
    window = end - start
    planned = [r for r in rows if start <= r["planned_s"] < end]
    counts = {
        stage: sum(start <= r.get(f"{stage}_s", -1) < end for r in rows)
        for stage in (
            "captured",
            "published",
            "consumed",
            *STAGES,
            "analysis_start",
            "expired_after",
        )
    }
    outcomes = Counter()
    for row in planned:
        if row.get("missing"):
            tag = "source_missing"
        elif "captured_s" not in row:
            tag = "not_read"
        elif "expired_before_s" in row:
            tag = "expired_before"
        elif "analysis_start_s" not in row:
            tag = "input_evicted"
        elif "expired_after_s" in row:
            tag = "expired_after"
        elif "published_s" not in row:
            tag = "unfinished"
        elif "poll_expired_s" in row:
            tag = "poll_expired"
        elif "poll_skipped_s" in row:
            tag = "poll_latest_only"
        elif "consumed_s" not in row:
            tag = "result_evicted"
        else:
            tag = "consumed"
        outcomes[tag] += 1
        row["outcome"] = tag
    consumed = [r for r in rows if start <= r.get("consumed_s", -1) < end]
    gaps = [start, *sorted(r["consumed_s"] for r in consumed), end]
    durations = {}
    pairs = {
        "plan_to_capture": ("planned_s", "captured_s"),
        "input_queue": ("captured_s", "analysis_start_s"),
        "work": ("analysis_start_s", "work_end_s"),
        "capture_to_consume": ("captured_s", "consumed_s"),
        "plan_to_consume": ("planned_s", "consumed_s"),
    }
    for name, (left, right) in pairs.items():
        durations[name] = time_stats(
            [
                (r[right] - r[left]) * 1000
                for r in rows
                if left in r and start <= r.get(right, -1) < end
            ]
        )
    reuse = {}
    for module in STAGES:
        available = [r for r in consumed if f"{module}_age_ms" in r]
        reuse[module] = {
            "age_ms": time_stats([r[f"{module}_age_ms"] for r in available]),
            "reused": sum(r[f"{module}_source"] != r["frame"] for r in available),
            "over_age": sum(
                r[f"{module}_age_ms"] > pipeline.cfg.max_detection_age_s * 1000 + 1e-6
                for r in available
            ),
        }
    return {
        "window_s": [start, end],
        "planned": len(planned),
        "fps": {
            k: round(counts[k] / window, 3)
            for k in ("captured", "published", "consumed")
        },
        "calls": {k: counts[k] for k in STAGES},
        "frame_outcomes": dict(outcomes),
        "consumed_coverage_pct": round(
            100
            * len({r["frame"] for r in consumed if start <= r["planned_s"] < end})
            / max(1, len(planned)),
            2,
        ),
        "longest_no_consumption_s": round(
            max(b - a for a, b in zip(gaps, gaps[1:])), 3
        ),
        "timings_ms": durations,
        "cache": reuse,
        "queue_peak": max((r.get("queue", 0) for r in rows), default=0),
        "queue_totals": {
            "input_evicted": pipeline._frames.dropped,
            "result_evicted": pipeline._results.dropped,
        },
        "rss_mib": {
            "first": resources[0]["rss_mib"],
            "last": resources[-1]["rss_mib"],
            "peak": max(r["rss_mib"] for r in resources),
        },
        "cpu_pct": time_stats([r["cpu_pct"] for r in resources[1:]]),
        "faces_consumed": sum(r.get("face_visible", 0) for r in consumed),
        "phone_positive_consumed": sum(
            r.get("phone") in ("present", "holding", "viewing", "calling")
            for r in consumed
        ),
        "source_read_errors": source.read_errors,
    }


def run(args, mode, index, out):
    initiated = time.monotonic()
    source = ScheduledSource(
        args.video, args.warmup + args.seconds, args.fps, args.exercise
    )
    try:
        p, devices = make_pipeline(args, source, mode)
    except BaseException:
        source.close()
        raise
    cold = time.monotonic() - initiated
    backend = source.file._cap.getBackendName() if source.file else None
    length = source.count / source.fps
    if args.warmup >= length:
        p.close(timeout=None)
        source.close()
        raise ValueError("video is shorter than the warmup window")
    process = psutil.Process()
    records = source.records
    resources = []
    observation_changes = []
    errors = []
    events = []
    readiness = None
    next_resource = 0.0
    gpu_samples = []
    finish_gpu_poll = threading.Event()
    source._t0 = time.monotonic()
    source.cutoff = source._t0 + length

    def sample_gpu():
        while not finish_gpu_poll.is_set():
            current = gpu_snapshot()
            if current is not None:
                gpu_samples.append(
                    {"s": time.monotonic() - source._t0, "devices": current}
                )
            if finish_gpu_poll.wait(3):
                break

    gpu_thread = (
        threading.Thread(target=sample_gpu, name="BenchmarkGPU", daemon=True)
        if source.file
        else None
    )
    if gpu_thread:
        gpu_thread.start()

    def trace(stage, frame, now, depth):
        row = records.setdefault(frame, {})
        row[f"{stage}_s"] = now - source._t0
        if stage == "capture":
            row["queue"] = depth
        if stage in ("expired_after", "published"):
            row["work_end_s"] = now - source._t0

    def consumption():
        nonlocal readiness, next_resource
        result = p.poll_result()
        now = time.monotonic() - source._t0
        if now >= next_resource:
            resources.append({"s": now, **rss_cpu(process)})
            next_resource = now + 1.0
        if result is None:
            if p.results_expired() and readiness != "unknown":
                readiness = "unknown"
                observation_changes.append({"s": now, "state": readiness})
            return
        row = records[result.frame_index]
        row.update(
            consumed_s=now,
            eye=result.eye_state.value,
            phone=result.phone_state.value,
            smoking=result.smoking_state.value,
            face_visible=int(result.face is not None),
            frame_mismatch=int(
                result.frame is None or result.frame.index != result.frame_index
            ),
            alerts="|".join(result.alerts),
        )
        for name, frame in (
            ("face", result.face_frame_index),
            ("hands", result.hand_frame_index),
            ("objects", result.object_frame_index),
        ):
            if frame is not None:
                row[f"{name}_source"] = frame
                row[f"{name}_age_ms"] = (
                    row["fusion_s"] - records[frame]["captured_s"]
                ) * 1000
        if readiness != "fresh":
            readiness = "fresh"
            observation_changes.append(
                {"s": now, "state": readiness, "frame": result.frame_index}
            )

    p.on_trace = trace
    p.on_error = lambda message: errors.append(
        {"s": time.monotonic() - source._t0, "status": message}
    )
    p.on_event = lambda event: events.append(
        {
            "type": event.event_type.value,
            "start_s": event.start_ts,
            "end_s": event.end_ts,
            "detail": event.detail,
        }
    )
    try:
        if mode == "serial":
            p._running.set()
            p._started_monotonic = source._t0
            p.on_result = lambda _: consumption()
            p._analyze_loop(next_frame=source.read)
            consumption()
        else:
            p.start()
            drain_deadline = source.cutoff + 3
            next_poll = time.monotonic()
            while time.monotonic() < drain_deadline:
                consumption()
                if not p._cap_thread.is_alive() and not p._ana_thread.is_alive():
                    break
                next_poll += 1 / 30
                now = time.monotonic()
                if next_poll < now:
                    next_poll = now
                time.sleep(max(0, next_poll - now))
            if time.monotonic() >= drain_deadline:
                raise RuntimeError("benchmark drain exceeded 3 s")
            consumption()
    finally:
        finish_gpu_poll.set()
        # Only close the source after the owning worker exits.
        if p.close(timeout=20):
            source.close()
        else:
            raise RuntimeError("pipeline did not confirm shutdown")
        if gpu_thread:
            gpu_thread.join()
    joined = [
        t
        for t in (p._cap_thread, p._ana_thread, p._db_thread, p._shutdown_thread)
        if t and t.is_alive()
    ]
    if joined:
        raise RuntimeError("monitoring worker remained alive")
    resources.append({"s": time.monotonic() - source._t0, **rss_cpu(process)})
    name = f"{index:02d}-{mode}"
    rows = [
        {
            "run_id": name,
            "frame": n,
            "planned_s": (n - 1) / source.fps,
            **records.get(n, {}),
        }
        for n in range(1, source.count + 1)
    ]
    summary = calculate(source, p, rows, args.warmup, length, resources)
    summary.update(
        mode=mode,
        index=index,
        cold_s=round(cold, 3),
        source_fps=source.fps,
        captured_size=list(p._frame_size),
        worker_leaks=len(joined),
        devices=devices,
        config=asdict(p.cfg),
        every_frame=p.every_frame,
        alerts=events,
        errors=errors,
        observation_changes=observation_changes,
        frame_mismatches=sum(r.get("frame_mismatch", 0) for r in rows),
        eye_baseline=p._eyes.baseline,
        gpu_samples=gpu_samples,
        input_backend=backend,
    )
    if not source.file:
        first_positive = next((r for r in rows if r.get("phone") == "present"), None)
        summary["synthetic_phone_target"] = {
            "start_s": p._objects.target_start,
            "duration_s": 0.07,
            "first_consumed": first_positive,
        }
    if source.read_errors:
        summary["failed"] = True
    fields = list(
        dict.fromkeys(itertools.chain.from_iterable(row.keys() for row in rows))
    )
    with (out / f"{name}-frames.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    write_json(out / f"{name}.json", summary)
    write_json(out / f"{name}-resources.json", resources)
    print(name, summary["fps"], summary["calls"], summary["frame_outcomes"], flush=True)
    return summary


def write_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenario", choices=("synthetic", "replay"), default="synthetic"
    )
    parser.add_argument("--mode", choices=("all", *MODES), default="all")
    parser.add_argument("--video", type=Path, help="Authorized local CFR input video")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    parser.add_argument("--warmup", type=float, default=2)
    parser.add_argument("--seconds", type=float, default=12)
    parser.add_argument("--fps", type=float, default=30)
    parser.add_argument("--face-ms", type=float, default=0)
    parser.add_argument("--yolo-ms", type=float, default=45)
    parser.add_argument(
        "--exercise",
        action="store_true",
        help="Synthetic short/long gaps, occlusion, errors and slow inference",
    )
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument(
        "--output", type=Path, help="New directory inside project benchmark_runs"
    )
    args = parser.parse_args()
    if (args.scenario == "replay") != bool(args.video) or (
        args.video and args.exercise
    ):
        parser.error("replay requires --video, exercise uses synthetic frames")
    if not all(
        math.isfinite(x)
        for x in (args.fps, args.seconds, args.warmup, args.face_ms, args.yolo_ms)
    ):
        parser.error("timing values must be finite")
    if (
        min(args.fps, args.seconds, args.repeat) <= 0
        or min(args.warmup, args.face_ms, args.yolo_ms) < 0
    ):
        parser.error("invalid duration, frequency, timing or repeat")
    if args.exercise and args.warmup + args.seconds < 11.5:
        parser.error("exercise needs at least 11.5 s including warmup")
    if args.video and not args.video.is_file():
        parser.error("local video is missing")
    parent = (ROOT / "benchmark_runs").resolve()
    if not parent.is_relative_to(ROOT):
        parser.error("benchmark_runs must resolve within the project")
    out = (
        args.output or parent / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    ).resolve()
    if out == parent or not out.is_relative_to(parent):
        parser.error("output must be inside project benchmark_runs")
    out.mkdir(parents=True)
    os.environ["YOLO_CONFIG_DIR"] = str(out / "ultralytics")
    os.environ["YOLO_OFFLINE"] = "1"
    # The benchmarks use existing local assets. No camera, recorder or database is constructed.
    cfg = load_config()
    model_paths = [
        cfg.models.face_landmarker,
        cfg.models.hand_landmarker,
        cfg.models.yolo_weights,
        cfg.models.cigarette_weights,
        cfg.calib.file,
        cfg.calib.zero_pose_file,
    ]
    if cfg.models.use_behavior:
        model_paths.append(cfg.models.behavior_weights)
    write_json(
        out / "manifest.json",
        {
            "args": {
                k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
            },
            "python": sys.version,
            "platform": platform.platform(),
            "opencv": cv2.__version__,
            "psutil": psutil.__version__,
            "process_id": os.getpid(),
            "config_sha256": file_hash(DEFAULT_CONFIG_PATH),
            "video_sha256": file_hash(args.video) if args.video else None,
            "asset_sha256": {
                str(p): file_hash(resolve_path(p))
                for p in model_paths
                if args.video and p and resolve_path(p).is_file()
            },
            "app_config": asdict(cfg),
        },
    )
    summaries = []
    failures = []
    for trial in range(args.repeat):
        modes = (
            MODES[trial % 3 :] + MODES[: trial % 3]
            if args.mode == "all"
            else (args.mode,)
        )
        for mode in modes:
            index = len(summaries) + len(failures) + 1
            try:
                summaries.append(run(args, mode, index, out))
            except Exception as exc:
                failures.append(
                    {
                        "mode": mode,
                        "index": index,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                print(failures[-1], file=sys.stderr, flush=True)
                break
        if failures:
            break
    write_json(out / "summary.json", {"runs": summaries, "failures": failures})
    print(f"Report directory: {out}", flush=True)
    return int(bool(failures or any(s.get("failed") for s in summaries)))


if __name__ == "__main__":
    raise SystemExit(main())

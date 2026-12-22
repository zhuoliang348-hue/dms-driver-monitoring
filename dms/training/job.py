"""后台训练任务管理：在**独立子进程**里跑 GPU 训练，不阻塞实时监测。

为什么要独立进程
----------------
YOLO 训练会长时间占满 GPU 并持有 GIL，若与推理同进程：
- 推理帧率会崩到个位数，监测实际不可用；
- CUDA 上下文共享容易触发显存不足或驱动层超时。

放到子进程后，训练有自己的 CUDA 上下文与 GIL，主进程的采集/推理线程不受影响，
从而实现「一边 GPU 训练、一边实时识别」。

与主进程的通信
--------------
子进程把结构化进度写到 stdout，格式为单行标记（见 ``worker.py``）：

    @@EPOCH 12/80
    @@RESULT {"weights": "...", "map50": 0.83}
    @@ERROR 数据集配置不存在: ...

本模块解析这些标记，其余输出原样落到日志文件，供界面查看。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from ..core.logging_setup import get_logger

log = get_logger("training.job")

ROOT = Path(__file__).resolve().parent.parent.parent


def _venv_python() -> Path | None:
    """项目 venv 的解释器（含 CUDA 版 torch）。"""
    for name in ("python.exe", "python"):
        p = ROOT / ".venv" / "Scripts" / name
        if p.is_file():
            return p
    return None


@dataclass
class TrainingJob:
    """一次后台训练的运行时状态。"""

    job_id: str
    log_path: Path
    started_at: float = field(default_factory=time.time)
    state: str = "starting"        # starting / running / finished / failed / stopped
    epoch: int = 0
    total_epochs: int = 0
    result: dict | None = None
    error: str = ""
    pid: int | None = None

    @property
    def running(self) -> bool:
        return self.state in ("starting", "running")

    @property
    def progress(self) -> float:
        """0~1 的粗略进度。"""
        if self.state == "finished":
            return 1.0
        if self.total_epochs <= 0:
            return 0.0
        return max(0.0, min(1.0, self.epoch / self.total_epochs))

    def summary(self) -> str:
        if self.state == "running" or self.state == "starting":
            return f"训练中 {self.epoch}/{self.total_epochs} epoch"
        if self.state == "finished":
            m = (self.result or {}).get("map50")
            return "训练完成" + (f" (mAP50 {m:.3f})" if isinstance(m, (int, float)) else "")
        if self.state == "stopped":
            return "训练已停止"
        return f"训练失败: {self.error}" if self.error else "训练失败"


class TrainingManager:
    """管理至多一个后台训练任务。"""

    def __init__(self, log_dir: str | Path = "data/train_logs"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.job: TrainingJob | None = None
        self._proc: subprocess.Popen | None = None
        self._cfg_path: Path | None = None
        self._tail_cache: list[str] = []
        # 读线程把子进程输出搬进这个缓冲区；poll() 只做非阻塞的本地读取，
        # 绝不能直接 readline()——子进程沉默时那会阻塞调用它的 GUI 线程。
        self._lines: list[str] = []
        self._lock = threading.Lock()
        self._reader: threading.Thread | None = None
        self._eof = threading.Event()

    # ------------------------------------------------------------------
    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def status(self) -> TrainingJob | None:
        return self.job

    def tail(self, n: int = 20) -> list[str]:
        """返回最近的输出行（来自读线程捕获的管道内容）。"""
        with self._lock:
            if self._lines:
                return list(self._lines[-n:])
        if self.job is not None and self.job.log_path.exists():
            try:
                text = self.job.log_path.read_text(encoding="utf-8", errors="replace")
                return [ln for ln in text.splitlines() if ln.strip()][-n:]
            except OSError:
                pass
        return list(self._tail_cache[-n:])

    # ------------------------------------------------------------------
    def _build_cmd(self, cfg_path: Path, log_path: Path) -> list[str]:
        """构造子进程命令行。抽成方法便于测试替换为假 worker。"""
        py = _venv_python() or Path(sys.executable)
        return [
            str(py), "-m", "dms.training.worker",
            "--cfg", str(cfg_path), "--log", str(log_path),
        ]

    def start(self, cfg: dict) -> TrainingJob:
        """启动后台训练。``cfg`` 为 TrainConfig 的字典形式。"""
        if self.running:
            raise RuntimeError("已有训练任务在运行，请先停止")

        job_id = time.strftime("%Y%m%d_%H%M%S")
        log_path = self.log_dir / f"train_{job_id}.log"
        cfg_path = self.log_dir / f"train_{job_id}.json"
        cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

        cmd = self._build_cmd(cfg_path, log_path)

        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"
        # 让子进程能 import dms（工作目录为项目根，同时兜底加 PYTHONPATH）
        env["PYTHONPATH"] = str(ROOT) + (
            os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
        )

        self.job = TrainingJob(job_id=job_id, log_path=log_path, total_epochs=int(cfg.get("epochs", 0)))
        self._cfg_path = cfg_path
        self._tail_cache = []

        log.info("启动后台训练: %s", " ".join(cmd))
        try:
            self._proc = subprocess.Popen(
                cmd,
                cwd=str(ROOT),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
        except OSError as exc:
            self.job.state = "failed"
            self.job.error = f"无法启动训练进程: {exc}"
            log.error(self.job.error)
            return self.job

        self.job.pid = self._proc.pid
        self.job.state = "running"
        self._eof.clear()
        with self._lock:
            self._lines.clear()
        self._reader = threading.Thread(
            target=self._read_loop, args=(self._proc, self.job),
            name="TrainLogReader", daemon=True,
        )
        self._reader.start()
        return self.job

    def _read_loop(self, proc: subprocess.Popen, job: TrainingJob) -> None:
        """后台线程：持续读子进程输出，避免阻塞界面。"""
        try:
            if proc.stdout is not None:
                for raw in proc.stdout:
                    line = raw.rstrip("\r\n")
                    with self._lock:
                        self._lines.append(line)
                        if len(self._lines) > 800:
                            del self._lines[:200]
                    self._consume(line, job)
        except (OSError, ValueError):
            pass
        finally:
            self._eof.set()

    # ------------------------------------------------------------------
    def poll(self) -> TrainingJob | None:
        """更新任务状态（非阻塞，可安全地在界面定时器里高频调用）。"""
        job = self.job
        if job is None:
            return None

        proc = self._proc
        if proc is not None and proc.poll() is not None:
            # 进程已退出：等读线程把剩余输出取完（很短），再判定最终状态
            self._eof.wait(timeout=2.0)
            code = proc.returncode
            if job.state == "running":
                job.state = "finished" if code == 0 else "failed"
                if code != 0 and not job.error:
                    job.error = f"训练进程退出码 {code}"
            self._proc = None
        return job

    def _consume(self, line: str, job: TrainingJob) -> None:
        """解析一行子进程输出（在读线程里调用）。"""
        self._tail_cache.append(line)
        if len(self._tail_cache) > 400:
            self._tail_cache = self._tail_cache[-400:]

        if line.startswith("@@EPOCH "):
            try:
                cur, total = line[8:].strip().split("/")
                job.epoch = int(cur)
                job.total_epochs = int(total)
            except (ValueError, IndexError):
                pass
        elif line.startswith("@@RESULT "):
            try:
                job.result = json.loads(line[9:])
                job.state = "finished"
            except json.JSONDecodeError:
                pass
        elif line.startswith("@@ERROR "):
            job.error = line[8:].strip()
            job.state = "failed"

    # ------------------------------------------------------------------
    def stop(self, timeout: float = 8.0) -> None:
        """停止训练（先温和终止，超时再强杀）。"""
        if self._proc is None:
            return
        job = self.job
        log.info("停止训练进程 pid=%s", self._proc.pid)
        try:
            self._proc.terminate()
            self._proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            log.warning("训练进程未响应，强制结束")
            self._proc.kill()
            try:
                self._proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                pass
        except OSError as exc:
            log.error("停止训练失败: %s", exc)
        self._proc = None
        # 关闭管道让读线程自然退出，避免残留线程
        try:
            if self._reader is not None:
                self._reader.join(timeout=2.0)
        except RuntimeError:
            pass
        self._reader = None
        if job is not None and job.state in ("running", "starting"):
            job.state = "stopped"

    def cleanup(self) -> None:
        """退出时调用：确保子进程不残留。"""
        if self.running:
            self.stop()


__all__ = ["TrainingJob", "TrainingManager"]

"""日志配置：控制台 + 轮转文件。"""

from __future__ import annotations

import logging
import logging.handlers
import sys
from pathlib import Path

_CONFIGURED = False
FMT = "%(asctime)s | %(levelname)-7s | %(name)-22s | %(message)s"


def setup_logging(log_dir: str | Path = "data/logs", level: str = "INFO", console: bool = True) -> logging.Logger:
    """初始化根 logger。重复调用是安全的。"""
    global _CONFIGURED
    root = logging.getLogger("dms")
    if _CONFIGURED:
        return root

    root.setLevel(getattr(logging, str(level).upper(), logging.INFO))
    root.propagate = False

    fmt = logging.Formatter(FMT, datefmt="%H:%M:%S")

    if console:
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(fmt)
        ch.setLevel(root.level)
        root.addHandler(ch)

    try:
        d = Path(log_dir)
        d.mkdir(parents=True, exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(
            d / "dms.log", maxBytes=8 * 1024 * 1024, backupCount=5, encoding="utf-8"
        )
        fh.setFormatter(logging.Formatter(FMT))
        fh.setLevel(root.level)
        root.addHandler(fh)
    except OSError:
        pass  # 日志目录不可写时只保留控制台输出

    # 降低第三方库噪声
    for noisy in ("mediapipe", "ultralytics", "PIL", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _CONFIGURED = True
    return root


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"dms.{name}")


__all__ = ["setup_logging", "get_logger"]

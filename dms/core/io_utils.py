"""Unicode 安全的文件 I/O 辅助。

Windows 上 OpenCV 的 ``imread``/``imwrite`` 用 ANSI 接口打开文件，
路径含中文时直接失败(返回 None / 写不出文件)。本项目位于中文目录，
因此统一走"读字节 -> imdecode / imencode -> 写字节"的方式。

另外 MediaPipe 的 C++ 层同样无法打开中文路径，这里提供
:func:`read_bytes` 配合 ``model_asset_buffer`` 参数加载模型，
避免复制临时文件。
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np


def imread(path: str | Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    """读取图片，支持中文路径。失败返回 None。"""
    p = Path(path)
    try:
        buf = np.fromfile(str(p), dtype=np.uint8)
    except OSError:
        return None
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, flags)


def imwrite(path: str | Path, image: np.ndarray, params: list[int] | None = None) -> bool:
    """写入图片，支持中文路径。"""
    p = Path(path)
    ext = p.suffix or ".jpg"
    try:
        ok, buf = cv2.imencode(ext, image, params or [])
    except cv2.error:
        return False
    if not ok:
        return False
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        buf.tofile(str(p))
    except OSError:
        return False
    return True


def read_bytes(path: str | Path) -> bytes:
    """读取文件全部字节(Python 层，Unicode 安全)。"""
    return Path(path).read_bytes()


def is_ascii_path(path: str | Path) -> bool:
    try:
        str(path).encode("ascii")
        return True
    except UnicodeEncodeError:
        return False


def video_io_ok(path: str | Path) -> bool:
    """OpenCV 的 VideoCapture/VideoWriter 在 Windows 上支持 UTF-8 路径。

    保留此函数以便将来在发现问题时集中降级处理。
    """
    return True


__all__ = ["imread", "imwrite", "read_bytes", "is_ascii_path", "video_io_ok"]

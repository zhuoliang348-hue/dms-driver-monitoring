"""为 ultralytics 准备**项目内**的配置与字体目录。

为什么必须做这件事
------------------
ultralytics 首次训练会把字体下载到 ``%APPDATA%\\Ultralytics``（Medium 完整性目录）。
本项目进程运行在 Low 完整性下（工作区限制），写入该目录会被拒绝：

    PermissionError: ... 'C:\\Users\\<user>\\AppData\\Roaming\\Ultralytics\\.Arial.ttf...part'
    -> RuntimeError: Dataset '...' error Download failure for https://ultralytics.com/assets/Arial.ttf

结果就是**训练根本无法开始**，与数据集和 GPU 都无关。
因此把 ``YOLO_CONFIG_DIR`` 指到项目内可写目录，并预先放好字体，避免联网下载。

必须在 ``import ultralytics`` **之前**调用 :func:`prepare_ultralytics_env`，
因为 ultralytics 在导入时就确定了 USER_CONFIG_DIR。
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from ..core.logging_setup import get_logger

log = get_logger("training.env")

ROOT = Path(__file__).resolve().parent.parent.parent
CONFIG_DIR = ROOT / "data" / "ultralytics"

# 候选字体来源（Windows 常见路径）
_FONT_SOURCES = (
    Path(r"C:\Windows\Fonts\arial.ttf"),
    Path(r"C:\Windows\Fonts\segoeui.ttf"),
    Path(r"C:\Windows\Fonts\tahoma.ttf"),
)
_UNICODE_FONT_SOURCES = (
    Path(r"C:\Windows\Fonts\msyh.ttc"),
    Path(r"C:\Windows\Fonts\msyh.ttf"),
    Path(r"C:\Windows\Fonts\simsun.ttc"),
)

_prepared = False


def _copy_font(dest: Path, sources) -> bool:
    if dest.is_file() and dest.stat().st_size > 0:
        return True
    for src in sources:
        try:
            if src.is_file():
                shutil.copyfile(src, dest)
                log.info("字体就绪: %s <- %s", dest.name, src)
                return True
        except OSError as exc:
            log.warning("复制字体失败 %s: %s", src, exc)
    return False


def prepare_ultralytics_env(force: bool = False) -> Path:
    """设置 YOLO_CONFIG_DIR 并放好字体，返回配置目录。"""
    global _prepared
    if _prepared and not force:
        return CONFIG_DIR

    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    # ultralytics 通过该环境变量决定 settings.json 与字体存放位置
    os.environ["YOLO_CONFIG_DIR"] = str(CONFIG_DIR)
    # 关掉它自动联网上报/检查的干扰（离线环境下更稳）
    os.environ.setdefault("YOLO_VERBOSE", "false")

    ok_ascii = _copy_font(CONFIG_DIR / "Arial.ttf", _FONT_SOURCES)
    # 类别名含中文时会用到 Unicode 字体；缺失时用同名字体兜底，
    # 宁可字体不完美也不要因联网失败而训练中止。
    if not _copy_font(CONFIG_DIR / "Arial.Unicode.ttf", _UNICODE_FONT_SOURCES):
        if ok_ascii:
            try:
                shutil.copyfile(CONFIG_DIR / "Arial.ttf", CONFIG_DIR / "Arial.Unicode.ttf")
                log.info("Unicode 字体以 Arial.ttf 兜底")
            except OSError:
                pass

    if not ok_ascii:
        log.warning("未找到可用字体，ultralytics 可能仍尝试联网下载")
    _prepared = True
    return CONFIG_DIR


__all__ = ["CONFIG_DIR", "prepare_ultralytics_env"]

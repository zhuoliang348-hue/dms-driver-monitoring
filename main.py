"""DMS 入口。

用法::

    python main.py                      # 打开界面
    python main.py --config config/default.yaml
    python main.py --camera 1           # 指定摄像头序号
    python main.py --video path.mp4     # 用视频文件(离线调试)
    python main.py --list-cameras
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dms.config import DEFAULT_CONFIG_PATH, ensure_dirs, load_config, resolve_path, save_config
from dms.core.logging_setup import get_logger, setup_logging


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="DMS 驾驶员状态监测系统(实验性原型)")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="配置文件路径")
    ap.add_argument("--camera", type=int, default=None, help="摄像头序号(覆盖配置)")
    ap.add_argument("--video", default=None, help="用视频文件代替摄像头(离线调试)")
    ap.add_argument("--list-cameras", action="store_true", help="列出摄像头后退出")
    ap.add_argument("--save-default-config", action="store_true", help="写出默认配置文件后退出")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    setup_logging(resolve_path(cfg.log_dir), cfg.log_level)
    log = get_logger("main")

    if args.save_default_config:
        p = save_config(cfg, args.config)
        print(f"已写出默认配置: {p}")
        return 0

    if args.list_cameras:
        from dms.capture.source import list_cameras

        cams = list_cameras(probe=True)
        if not cams:
            print("未检测到可用摄像头")
            return 1
        print("可用摄像头:")
        for c in cams:
            size = c.get("size")
            print(f"  #{c['index']} [{c['backend']}]" + (f" {size[0]}x{size[1]}" if size else ""))
        return 0

    if args.camera is not None:
        cfg.camera.index = args.camera
    ensure_dirs(cfg)

    from PySide6.QtWidgets import QApplication

    from dms.ui.main_window import MainWindow
    from dms.ui.theme import apply_theme

    app = QApplication(sys.argv[:1])
    app.setApplicationName("DMS")
    apply_theme(app)

    win = MainWindow(cfg)
    if args.video:
        win.set_video_file(args.video)
    win.show()
    log.info("界面已启动")
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())

"""本地数据清理工具（隐私保护）。

DMS 会录制驾驶员视频与行为数据，全部保存在本机 ``data/`` 目录。
本工具用于按需删除，支持先预览再执行。

用法::

    python tools/cleanup_data.py --dry-run              # 预览将要删除的内容
    python tools/cleanup_data.py --days 7               # 删除 7 天前的会话与录像
    python tools/cleanup_data.py --session 12           # 删除指定会话
    python tools/cleanup_data.py --all                  # 删除全部录像与数据库记录
    python tools/cleanup_data.py --all --yes            # 不确认直接删除

注意：删除不可恢复。执行前请确认路径。
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dms.config import load_config, resolve_path
from dms.storage.db import Database


def human(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}"
        n /= 1024.0
    return f"{n:.1f} GB"


def dir_size(p: Path) -> int:
    if not p.exists():
        return 0
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def remove_files(files: list[str], dry: bool) -> tuple[int, int]:
    """删除数据库返回的待删文件列表。返回 (删除数, 释放字节)。"""
    n, freed = 0, 0
    for f in files:
        p = Path(f)
        try:
            if p.exists() and p.is_file():
                size = p.stat().st_size
                if not dry:
                    p.unlink()
                n += 1
                freed += size
        except OSError as exc:
            print(f"  [跳过] {p}: {exc}")
    return n, freed


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="DMS 本地数据清理")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--days", type=int, help="删除 N 天前的会话与录像")
    g.add_argument("--session", type=int, help="删除指定会话 id")
    g.add_argument("--all", action="store_true", help="删除全部数据")
    ap.add_argument("--dry-run", action="store_true", help="只预览，不删除")
    ap.add_argument("--yes", action="store_true", help="跳过确认")
    ap.add_argument("--include-logs", action="store_true", help="同时清空日志文件")
    args = ap.parse_args(argv)

    cfg = load_config()
    db_path = resolve_path(cfg.storage.db)
    rec_dir = resolve_path(cfg.recording.dir)
    log_dir = resolve_path(cfg.log_dir)

    print("=" * 60)
    print("DMS 本地数据清理")
    print("=" * 60)
    print(f"数据库   : {db_path}  ({human(db_path.stat().st_size) if db_path.exists() else '不存在'})")
    print(f"录像目录 : {rec_dir}  ({human(dir_size(rec_dir))})")
    if args.include_logs:
        print(f"日志目录 : {log_dir}  ({human(dir_size(log_dir))})")
    print()

    if not db_path.exists():
        print("数据库不存在，仅清理录像目录中的孤儿文件。")
        orphans = [str(p) for p in rec_dir.rglob("*.mp4")] if rec_dir.exists() else []
        n, freed = remove_files(orphans, args.dry_run)
        print(f"{'将删除' if args.dry_run else '已删除'} {n} 个录像文件，释放 {human(freed)}")
        return 0

    db = Database(db_path)
    try:
        # 先只"算出"要删哪些会话，绝不在预览阶段动数据库。
        if args.all:
            target_ids = [int(s["id"]) for s in db.list_sessions(limit=100000)]
        elif args.days is not None:
            from datetime import datetime, timedelta

            cutoff = (datetime.now() - timedelta(days=max(0, args.days))).date().isoformat()
            target_ids = [
                int(s["id"])
                for s in db.list_sessions(limit=100000)
                if (s.get("started_at") or "")[:10] < cutoff
            ]
        else:
            target_ids = [int(args.session)]

        # 这些会话对应的录像文件(仅用于预览展示)
        recs = db.list_recordings()
        files: list[str] = [r.path for r in recs if r.session_id in target_ids]

        # 录像目录里可能残留数据库未记录的孤儿文件
        orphans: list[str] = []
        if args.all and rec_dir.exists():
            orphans = [str(p) for p in rec_dir.rglob("*.mp4")]

        total = files + [o for o in orphans if o not in files]
        print(f"待清理会话: {len(target_ids)} 个，待删除文件: {len(total)} 个")
        for f in total[:10]:
            print(f"  - {f}")
        if len(total) > 10:
            print(f"  ... 其余 {len(total) - 10} 个")

        if args.dry_run:
            print("\n[预览模式] 未删除任何文件，也未修改数据库。去掉 --dry-run 执行。")
            return 0

        if not args.yes:
            ans = input("\n确认删除以上文件？不可恢复 [y/N]: ").strip().lower()
            if ans not in ("y", "yes"):
                print("已取消。")
                return 1

        # 确认之后才真正删数据库记录
        for sid in target_ids:
            db.delete_session(sid)
        if args.all:
            db.vacuum()

        n, freed = remove_files(total, dry=False)
        print(f"\n已删除 {n} 个文件，释放 {human(freed)}")

        if args.include_logs and log_dir.exists():
            ln, lf = 0, 0
            for p in log_dir.glob("*.log*"):
                try:
                    lf += p.stat().st_size
                    p.unlink()
                    ln += 1
                except OSError:
                    pass
            print(f"已清理 {ln} 个日志文件，释放 {human(lf)}")
    finally:
        db.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

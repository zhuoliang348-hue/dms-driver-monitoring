"""CSV 导出：事件、采样、统计结果。"""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

from ..core.logging_setup import get_logger
from ..core.types import EVENT_LABELS, EventType
from .db import Database

log = get_logger("storage.export")


def _ts_path(out_dir: Path, prefix: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"


def export_events(db: Database, out_dir: str | Path, **filters) -> Path:
    # Explicit limits remain supported; the default exports every page.
    limit = filters.pop("limit", None)
    if limit is not None and limit < 0:
        limit = None
    path = _ts_path(Path(out_dir), "events")
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "会话ID",
                "事件类型",
                "类型说明",
                "开始(s)",
                "结束(s)",
                "持续(s)",
                "得分",
                "详情",
            ]
        )
        offset = 0
        while limit is None or offset < limit:
            rows = db.history_events(
                limit=min(1000, limit - offset) if limit is not None else 1000,
                offset=offset,
                **filters,
            )["rows"]
            if not rows:
                break
            for r in rows:
                label = (
                    EVENT_LABELS.get(EventType(r["type"]), r["type"])
                    if r["type"] in EventType._value2member_map_
                    else r["type"]
                )
                w.writerow(
                    [
                        r["session_id"],
                        r["type"],
                        label,
                        f"{r['start_ts']:.3f}",
                        f"{r['end_ts']:.3f}",
                        f"{max(0, r['end_ts'] - r['start_ts']):.3f}",
                        f"{r['score']:.3f}",
                        r["detail"] or "",
                    ]
                )
            offset += len(rows)
    log.info("导出事件 CSV: %s (%d 行)", path, offset)
    return path


def export_samples(
    db: Database, out_dir: str | Path, session_id: int | None = None
) -> Path:
    rows = db.query_samples(session_id=session_id)
    path = _ts_path(Path(out_dir), "samples")
    cols = [
        "session_id",
        "ts",
        "head_yaw",
        "head_pitch",
        "head_roll",
        "head_state",
        "ear",
        "perclos",
        "eye_state",
        "closed_s",
        "fatigue_score",
        "smoking_state",
        "smoking_score",
        "phone_state",
        "phone_score",
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "会话ID",
                "时间(s)",
                "Yaw",
                "Pitch",
                "Roll",
                "头部状态",
                "EAR",
                "PERCLOS",
                "眼状态",
                "闭眼时长(s)",
                "疲劳得分",
                "吸烟状态",
                "吸烟得分",
                "电话状态",
                "电话得分",
            ]
        )
        for r in rows:
            w.writerow([r.get(c, "") for c in cols])
    log.info("导出采样 CSV: %s (%d 行)", path, len(rows))
    return path


def export_stats(db: Database, out_dir: str | Path, **filters) -> Path:
    from .statistics import build_statistics, export_statistics

    with db._lock:
        bounds = db._conn.execute(
            "SELECT MIN(substr(started_at,1,10)),MAX(substr(started_at,1,10)) FROM sessions"
        ).fetchone()
        today = datetime.now().date().isoformat()
        report = build_statistics(
            db,
            filters.get("date_from") or bounds[0] or today,
            filters.get("date_to") or bounds[1] or today,
        )
    path = _ts_path(Path(out_dir), "stats")
    export_statistics(db, path, report)
    log.info("导出统计 CSV: %s", path)
    return path


__all__ = ["export_events", "export_samples", "export_stats"]

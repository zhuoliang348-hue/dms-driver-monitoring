"""Read-only, snapshot-consistent statistics. Dates refer to session start dates.

Sample intervals over one second or with an unknown endpoint are not bridged.
Closed time uses trapezoidal integration of the two observed eye states; it is
an estimate, never the sum of the running continuous-closure counters.
"""

from __future__ import annotations

import csv
import math
import os
import tempfile
from datetime import date, datetime, timedelta
from pathlib import Path

from ..core.types import EVENT_LABELS, EventType

KINDS = tuple(kind.value for kind in EventType)
MAX_SAMPLE_GAP = 1.0


def date_where(date_from=None, date_to=None, alias="s"):
    parts, args = ["1=1"], []
    if date_from:
        date.fromisoformat(date_from)
        parts.append(f"substr({alias}.started_at,1,10)>=?")
        args.append(date_from)
    if date_to:
        date.fromisoformat(date_to)
        parts.append(f"substr({alias}.started_at,1,10)<=?")
        args.append(date_to)
    if date_from and date_to and date_from > date_to:
        raise ValueError("开始日期不能晚于结束日期")
    return " AND ".join(parts), args


def _finite(value, default=0.0):
    return float(value) if value is not None and math.isfinite(value) else default


def eye_groups(db, date_from=None, date_to=None):
    where, args = date_where(date_from, date_to)
    # Window functions execute inside SQLite, rather than looping over every
    # sample under Python's GIL. The GUI receives per-session aggregates only.
    sql = (
        """
        WITH previous AS (
            SELECT m.*,
              LAG(ts) OVER w AS previous_ts,
              LAG(eye_state) OVER w AS previous_eye,
              LAG(perclos) OVER w AS previous_perclos,
              LAG(ear) OVER w AS previous_ear
            FROM samples m JOIN sessions s ON s.id=m.session_id
            WHERE """
        + where
        + """
            WINDOW w AS (PARTITION BY m.session_id ORDER BY ts,m.id)
        ), intervals AS (
            SELECT *, CASE WHEN ts>previous_ts AND ts-previous_ts<=?
                           THEN ts-previous_ts ELSE 0 END AS dt
            FROM previous
        ), valid AS (
            SELECT *, CASE WHEN eye_state IN ('open','closed')
                          AND previous_eye IN ('open','closed') THEN dt ELSE 0 END AS valid_dt
            FROM intervals
        )
        SELECT session_id,COUNT(*) AS n,MIN(ts) AS first_ts,MAX(ts) AS last_ts,
          SUM(dt) AS sampled_s,SUM(valid_dt) AS valid_s,
          SUM(valid_dt*((eye_state='closed')+(previous_eye='closed'))/2.0) AS closed_s,
          SUM(CASE WHEN perclos BETWEEN 0 AND 1 AND previous_perclos BETWEEN 0 AND 1
                   THEN valid_dt ELSE 0 END) AS perclos_weight,
          SUM(CASE WHEN perclos BETWEEN 0 AND 1 AND previous_perclos BETWEEN 0 AND 1
                   THEN valid_dt*(perclos+previous_perclos)/2.0 ELSE 0 END) AS perclos_integral,
          MAX(CASE WHEN eye_state IN ('open','closed') AND perclos BETWEEN 0 AND 1 THEN perclos END) AS perclos_max,
          SUM(CASE WHEN ear>=0 AND previous_ear>=0 THEN valid_dt ELSE 0 END) AS ear_weight,
          SUM(CASE WHEN ear>=0 AND previous_ear>=0 THEN valid_dt*(ear+previous_ear)/2.0 ELSE 0 END) AS ear_integral,
          MAX(CASE WHEN eye_state='closed' AND closed_s>=0 THEN closed_s END) AS longest_closed_sample
        FROM valid GROUP BY session_id
    """
    )
    result = {}
    for row in db._conn.execute(sql, [*args, MAX_SAMPLE_GAP]):
        item = dict(row)
        item["closed_s"] = _finite(item["closed_s"])
        item["perclos_avg"] = (
            item["perclos_integral"] / item["perclos_weight"]
            if item["perclos_weight"]
            else None
        )
        item["ear_avg"] = (
            item["ear_integral"] / item["ear_weight"] if item["ear_weight"] else None
        )
        result[row["session_id"]] = item
    return result


def combine_eyes(groups):
    items = list(groups)
    weight = sum(_finite(r.get("perclos_weight")) for r in items)
    ear_weight = sum(_finite(r.get("ear_weight")) for r in items)
    peaks = [r["perclos_max"] for r in items if r.get("perclos_max") is not None]
    return {
        "n": sum(r.get("n", 0) for r in items),
        "sampled_s": sum(_finite(r.get("sampled_s")) for r in items),
        "valid_s": sum(_finite(r.get("valid_s")) for r in items),
        "closed_sum": sum(_finite(r.get("closed_s")) for r in items),
        "perclos_avg": sum(_finite(r.get("perclos_integral")) for r in items) / weight
        if weight
        else None,
        "perclos_max": max(peaks) if peaks else None,
        "ear_avg": sum(_finite(r.get("ear_integral")) for r in items) / ear_weight
        if ear_weight
        else None,
        "longest_closed_sample": max(
            [_finite(r.get("longest_closed_sample")) for r in items], default=0.0
        ),
    }


def eye_summary(db, date_from=None, date_to=None):
    return combine_eyes(eye_groups(db, date_from, date_to).values())


def _date_bins(start, end):
    first, last = date.fromisoformat(start), date.fromisoformat(end)
    days = (last - first).days + 1
    granularity = "日" if days <= 60 else "7天" if days <= 730 else "月"
    while first <= last:
        if granularity == "月":
            next_date = (
                date(first.year + int(first.month == 12), first.month % 12 + 1, 1)
                if first.year < 9999 or first.month < 12
                else date.max
            )
        else:
            next_date = first + timedelta(
                days=min(1 if granularity == "日" else 7, (date.max - first).days)
            )
        upper = min(last, next_date - timedelta(days=1)) if next_date > first else last
        yield first.isoformat(), upper.isoformat(), granularity
        if upper >= last:
            break
        first = upper + timedelta(days=1)


def build_statistics(db, date_from, date_to, cancelled=lambda: False):
    where, args = date_where(date_from, date_to)
    own_transaction = not db._conn.in_transaction
    if own_transaction:
        db._conn.execute("BEGIN")
    try:
        rows = db._conn.execute(
            """
            SELECT s.*,
              (SELECT COUNT(*) FROM recordings r WHERE r.session_id=s.id) AS recording_count,
              (SELECT MAX(start_ts+duration_s) FROM recordings r WHERE r.session_id=s.id) AS recording_end
            FROM sessions s WHERE """
            + where
            + " ORDER BY s.started_at DESC,s.id DESC",
            args,
        ).fetchall()
        if cancelled():
            raise RuntimeError("统计已取消")
        grouped = db._conn.execute(
            """
            SELECT e.session_id,e.type,COUNT(*) AS count,
              SUM(MAX(0,end_ts-start_ts)) AS total_s,MAX(end_ts) AS last_ts,
              MAX(e.id) AS last_id,MAX(score) AS max_score
            FROM events e JOIN sessions s ON s.id=e.session_id WHERE """
            + where
            + " GROUP BY e.session_id,e.type",
            args,
        ).fetchall()
        # Each interval contributes only the portion beyond all preceding ends.
        unions = db._conn.execute(
            """
            WITH ordered AS (
              SELECT e.session_id,start_ts,end_ts,
                MAX(end_ts) OVER (PARTITION BY e.session_id ORDER BY start_ts,end_ts,e.id
                  ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS previous_end
              FROM events e JOIN sessions s ON s.id=e.session_id WHERE """
            + where
            + """
            ) SELECT session_id,SUM(MAX(0,end_ts-MAX(start_ts,COALESCE(previous_end,start_ts)))) AS covered
            FROM ordered GROUP BY session_id
        """,
            args,
        ).fetchall()
        union = {r["session_id"]: _finite(r["covered"]) for r in unions}
        by_session = {}
        by_type = {
            kind: {"type": kind, "count": 0, "total_s": 0.0, "max_score": None}
            for kind in KINDS
        }
        max_event_id = 0
        for row in grouped:
            info = dict(row)
            by_session.setdefault(info["session_id"], {})[info["type"]] = info
            total = by_type.setdefault(
                info["type"],
                {"type": info["type"], "count": 0, "total_s": 0.0, "max_score": None},
            )
            total["count"] += info["count"]
            total["total_s"] += _finite(info["total_s"])
            score = info["max_score"]
            if score is not None:
                total["max_score"] = max(
                    total["max_score"] if total["max_score"] is not None else score,
                    score,
                )
            max_event_id = max(max_event_id, info["last_id"])
        if cancelled():
            raise RuntimeError("统计已取消")
        eyes = eye_groups(db, date_from, date_to)
        sessions = []
        daily = {}
        for raw in rows:
            item = dict(raw)
            sid = item["id"]
            event_groups = by_session.get(sid, {})
            eye = eyes.get(
                sid,
                {
                    "n": 0,
                    "sampled_s": 0.0,
                    "valid_s": 0.0,
                    "closed_s": 0.0,
                    "perclos_avg": None,
                    "perclos_max": None,
                },
            )
            duration = max(
                0.0,
                _finite(item["recording_end"]),
                _finite(eye.get("last_ts")),
                max(
                    [_finite(r["last_ts"]) for r in event_groups.values()], default=0.0
                ),
            )
            if item["ended_at"]:
                try:
                    duration = max(
                        duration,
                        (
                            datetime.fromisoformat(item["ended_at"])
                            - datetime.fromisoformat(
                                item["time_origin"] or item["started_at"]
                            )
                        ).total_seconds(),
                    )
                except ValueError:
                    pass
            item.update(
                duration_s=duration,
                counts={k: r["count"] for k, r in event_groups.items()},
                total_events=sum(r["count"] for r in event_groups.values()),
                covered_s=union.get(sid, 0.0),
                eye=eye,
            )
            sessions.append(item)
            day = daily.setdefault(
                item["started_at"][:10],
                {
                    "sessions": 0,
                    "counts": {},
                    "durations": {},
                    "monitor_s": 0.0,
                    "valid_s": 0.0,
                },
            )
            day["sessions"] += 1
            day["monitor_s"] += duration
            day["valid_s"] += eye["valid_s"]
            for kind, group in event_groups.items():
                day["counts"][kind] = day["counts"].get(kind, 0) + group["count"]
                day["durations"][kind] = day["durations"].get(kind, 0) + _finite(
                    group["total_s"]
                )
        trend = []
        for lo, hi, granularity in _date_bins(date_from, date_to):
            matched = [value for day, value in daily.items() if lo <= day <= hi]
            trend.append(
                {
                    "start": lo,
                    "end": hi,
                    "sessions": sum(r["sessions"] for r in matched),
                    "counts": {
                        k: sum(r["counts"].get(k, 0) for r in matched) for k in by_type
                    },
                    "durations": {
                        k: sum(r["durations"].get(k, 0.0) for r in matched)
                        for k in by_type
                    },
                    "monitor_s": sum(r["monitor_s"] for r in matched),
                    "valid_s": sum(r["valid_s"] for r in matched),
                }
            )
        for item in by_type.values():
            item["avg_s"] = item["total_s"] / item["count"] if item["count"] else None
        eye = combine_eyes(eyes.values())
        monitor_s = sum(r["duration_s"] for r in sessions)
        return {
            "filters": {"date_from": date_from, "date_to": date_to},
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "summary": {
                "sessions": len(sessions),
                "monitor_s": monitor_s,
                "events": sum(r["count"] for r in by_type.values()),
                "affected_sessions": sum(r["total_events"] > 0 for r in sessions),
                "covered_s": sum(union.values()),
                "eye_valid_ratio": min(1.0, eye["valid_s"] / monitor_s)
                if monitor_s
                else None,
            },
            "by_type": list(by_type.values()),
            "sessions": sessions,
            "trend": trend,
            "granularity": granularity,
            "eye": eye,
            "max_event_id": max_event_id,
            "max_session_id": max([r["id"] for r in sessions], default=0),
        }
    finally:
        if own_transaction:
            db._conn.rollback()


def _label(kind):
    try:
        return EVENT_LABELS[EventType(kind)]
    except (ValueError, KeyError):
        return kind


def _csv_value(value):
    if value is None:
        return ""
    return (
        "'" + value
        if isinstance(value, str) and value.startswith(("=", "+", "-", "@"))
        else value
    )


def export_statistics(
    db, path, report, kind="summary", sessions=None, cancelled=lambda: False
):
    """Export the displayed snapshot; event exports honor its ID high-water mark."""
    path = Path(path)
    descriptor, name = tempfile.mkstemp(
        dir=path.parent, prefix="." + path.name + ".", suffix=".part"
    )
    os.close(descriptor)
    temporary = Path(name)
    count = 0
    try:
        with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)

            def write(values):
                writer.writerow([_csv_value(v) for v in values])

            if kind == "summary":
                write(["统计项", "数值"])
                write(["监测开始日期从", report["filters"]["date_from"]])
                write(["监测开始日期至", report["filters"]["date_to"]])
                write(["统计快照时间", report["updated_at"]])
                summary = report["summary"]
                eye = report["eye"]
                for title, key in [
                    ("监测会话数", "sessions"),
                    ("监测时长(秒)", "monitor_s"),
                    ("异常事件数", "events"),
                    ("涉及异常的会话数", "affected_sessions"),
                    ("异常覆盖时长(去重秒)", "covered_s"),
                    ("有效眼部观测占监测时长比例", "eye_valid_ratio"),
                ]:
                    write([title, summary[key]])
                for title, key in [
                    ("采样覆盖时长(秒)", "sampled_s"),
                    ("有效眼部观测(秒)", "valid_s"),
                    ("估算闭眼时长(秒)", "closed_sum"),
                    ("PERCLOS时间加权均值", "perclos_avg"),
                    ("PERCLOS采样峰值", "perclos_max"),
                ]:
                    write(
                        [
                            title,
                            eye[key] if key != "closed_sum" or eye["valid_s"] else None,
                        ]
                    )
                write(
                    [
                        "说明",
                        "间隔超过1秒或眼部状态未知的采样不连接；闭眼时长为估算；PERCLOS为历史采样窗口指标，不代表疲劳评级。",
                    ]
                )
                write([])
                write(
                    ["异常类型", "次数", "累计时长(秒)", "平均时长(秒)", "最高规则得分"]
                )
                for row in report["by_type"]:
                    write(
                        [
                            _label(row["type"]),
                            row["count"],
                            row["total_s"],
                            row["avg_s"],
                            row["max_score"],
                        ]
                    )
                    count += 1
            elif kind == "sessions":
                write(
                    [
                        "会话ID",
                        "监测开始",
                        "结束",
                        "监测时长(秒)",
                        "异常事件数",
                        "异常覆盖时长(去重秒)",
                        *[_label(k) + "次数" for k in KINDS],
                        "有效眼部观测(秒)",
                        "估算闭眼时长(秒)",
                        "PERCLOS均值",
                        "PERCLOS峰值",
                        "备注",
                    ]
                )
                for row in sessions if sessions is not None else report["sessions"]:
                    if cancelled():
                        raise RuntimeError("导出已取消")
                    eye = row["eye"]
                    write(
                        [
                            row["id"],
                            row["started_at"],
                            row["ended_at"],
                            row["duration_s"],
                            row["total_events"],
                            row["covered_s"],
                            *[row["counts"].get(k, 0) for k in KINDS],
                            eye["valid_s"],
                            eye["closed_s"] if eye["valid_s"] else None,
                            eye["perclos_avg"],
                            eye["perclos_max"],
                            row["note"],
                        ]
                    )
                    count += 1
            elif kind == "events":
                where, args = date_where(**report["filters"])
                write(
                    [
                        "会话ID",
                        "事件ID",
                        "发生时间",
                        "异常类型",
                        "开始秒",
                        "结束秒",
                        "持续秒",
                        "规则得分",
                        "详情",
                    ]
                )
                cursor = db._conn.execute(
                    "SELECT e.*,COALESCE(s.time_origin,s.started_at) AS origin FROM events e JOIN sessions s ON s.id=e.session_id WHERE "
                    + where
                    + " AND e.id<=? AND s.id<=? ORDER BY s.started_at DESC,e.start_ts,e.id",
                    [*args, report["max_event_id"], report["max_session_id"]],
                )
                while True:
                    if cancelled():
                        raise RuntimeError("导出已取消")
                    batch = cursor.fetchmany(1000)
                    if not batch:
                        break
                    for row in batch:
                        stamp = (
                            datetime.fromisoformat(row["origin"])
                            + timedelta(seconds=row["start_ts"])
                        ).isoformat(sep=" ", timespec="seconds")
                        write(
                            [
                                row["session_id"],
                                row["id"],
                                stamp,
                                _label(row["type"]),
                                row["start_ts"],
                                row["end_ts"],
                                max(0, row["end_ts"] - row["start_ts"]),
                                row["score"],
                                row["detail"],
                            ]
                        )
                        count += 1
                if count != report["summary"]["events"]:
                    raise ValueError("历史记录在统计后发生变化，请重新统计再导出")
            else:
                raise ValueError("未知导出类型")
        if cancelled():
            raise RuntimeError("导出已取消")
        os.replace(temporary, path)
        return count
    finally:
        if temporary.exists():
            temporary.unlink()

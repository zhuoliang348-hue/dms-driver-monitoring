"""SQLite 存储：会话、录像索引、状态采样、异常事件。

线程安全策略
------------
GUI 线程写事件、推理线程写采样、录像线程写录像索引，因此：
- 连接用 ``check_same_thread=False``
- 所有写操作用同一把可重入锁串行化
- 开启 WAL 提升并发读性能

时间约定：``ts`` 都是**会话内相对秒数**(与视频、曲线一致)，
另外用 ``started_at``(ISO 时间)记录会话的绝对开始时间，便于按日期查询。
"""

from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable, Sequence

from ..core.types import now_iso

from ..core.logging_setup import get_logger
from ..core.types import AlertEvent, EventType, FrameAnalysis

log = get_logger("storage.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at  TEXT NOT NULL,
    ended_at    TEXT,
    camera      TEXT,
    calib       TEXT,
    note        TEXT,
    time_origin TEXT
);

CREATE TABLE IF NOT EXISTS recordings (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  INTEGER NOT NULL,
    path        TEXT NOT NULL,
    started_at  TEXT NOT NULL,
    ended_at    TEXT,
    start_ts    REAL NOT NULL DEFAULT 0,
    duration_s  REAL NOT NULL DEFAULT 0,
    fps         REAL NOT NULL DEFAULT 20,
    width       INTEGER NOT NULL DEFAULT 0,
    height      INTEGER NOT NULL DEFAULT 0,
    frames      INTEGER NOT NULL DEFAULT 0,
    timebase    TEXT NOT NULL DEFAULT 'legacy',
    FOREIGN KEY(session_id) REFERENCES sessions(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  INTEGER NOT NULL,
    type        TEXT NOT NULL,
    start_ts    REAL NOT NULL,
    end_ts      REAL NOT NULL,
    duration_s  REAL NOT NULL,
    score       REAL NOT NULL DEFAULT 0,
    detail      TEXT,
    FOREIGN KEY(session_id) REFERENCES sessions(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS samples (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  INTEGER NOT NULL,
    ts          REAL NOT NULL,
    head_yaw    REAL, head_pitch REAL, head_roll REAL,
    head_state  TEXT,
    ear         REAL, perclos REAL, eye_state TEXT, closed_s REAL, fatigue_score REAL,
    smoking_state TEXT, smoking_score REAL,
    phone_state TEXT, phone_score REAL,
    FOREIGN KEY(session_id) REFERENCES sessions(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_events_session ON events(session_id);
CREATE INDEX IF NOT EXISTS idx_events_type ON events(type);
CREATE INDEX IF NOT EXISTS idx_events_start ON events(start_ts);
CREATE INDEX IF NOT EXISTS idx_samples_session_ts ON samples(session_id, ts);
CREATE INDEX IF NOT EXISTS idx_rec_session ON recordings(session_id);
CREATE INDEX IF NOT EXISTS idx_sessions_started ON sessions(started_at);
"""


@dataclass
class RecordingRow:
    id: int
    session_id: int
    path: str
    started_at: str
    ended_at: str | None
    start_ts: float
    duration_s: float
    fps: float
    width: int
    height: int
    frames: int
    timebase: str = "legacy"


@dataclass
class EventRow:
    id: int
    session_id: int
    type: str
    start_ts: float
    end_ts: float
    duration_s: float
    score: float
    detail: str

    @property
    def label(self) -> str:
        try:
            return EventType(self.type).value
        except ValueError:
            return self.type


class Database:
    """所有持久化操作的唯一入口。"""

    def __init__(self, path: str | Path = "data/dms.sqlite3"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.executescript(SCHEMA)
            columns = {
                r[1] for r in self._conn.execute("PRAGMA table_info(recordings)")
            }
            session_columns = {
                r[1] for r in self._conn.execute("PRAGMA table_info(sessions)")
            }
            if "timebase" not in columns or "time_origin" not in session_columns:
                # SQLite backup includes WAL pages; never copy a live database file.
                backup = self.path.with_name(
                    self.path.name
                    + datetime.now().strftime(".pre-history-%Y%m%d-%H%M%S.bak")
                )
                with sqlite3.connect(str(backup)) as target:
                    self._conn.backup(target)
                if "timebase" not in columns:
                    self._conn.execute(
                        "ALTER TABLE recordings ADD COLUMN timebase TEXT NOT NULL DEFAULT 'legacy'"
                    )
                if "time_origin" not in session_columns:
                    self._conn.execute(
                        "ALTER TABLE sessions ADD COLUMN time_origin TEXT"
                    )
            self._conn.commit()

    @classmethod
    def open_reader(cls, path: str | Path) -> "Database":
        """Independent read-only connection, owned and closed by a query worker."""
        obj = cls.__new__(cls)
        obj.path = Path(path).resolve()
        obj._lock = threading.RLock()
        obj._conn = sqlite3.connect(obj.path.as_uri() + "?mode=ro", uri=True)
        obj._conn.row_factory = sqlite3.Row
        obj._conn.execute("PRAGMA busy_timeout=2000")
        return obj

    # ------------------------------------------------------------------
    # 会话
    # ------------------------------------------------------------------
    def start_session(
        self,
        camera: str = "",
        calib: str = "",
        note: str = "",
        time_origin: str | None = None,
    ) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO sessions(started_at, camera, calib, note,time_origin) VALUES (?,?,?,?,?)",
                (now_iso(), camera, calib, note, time_origin),
            )
            self._conn.commit()
            sid = int(cur.lastrowid)
        log.info("新建会话 #%s", sid)
        return sid

    def end_session(self, session_id: int) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE sessions SET ended_at=? WHERE id=? AND ended_at IS NULL",
                (now_iso(), session_id),
            )
            self._conn.commit()

    def session(self, session_id: int) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM sessions WHERE id=?", (session_id,)
            ).fetchone()
        return dict(row) if row else None

    def list_sessions(self, limit: int = 200) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT s.*, "
                "(SELECT COUNT(*) FROM events e WHERE e.session_id=s.id) AS event_count, "
                "(SELECT COALESCE(SUM(duration_s),0) FROM events e WHERE e.session_id=s.id) AS event_total_s "
                "FROM sessions s ORDER BY s.id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # 录像
    # ------------------------------------------------------------------
    def add_recording(
        self,
        session_id: int,
        path: str,
        start_ts: float,
        fps: float,
        width: int,
        height: int,
        duration_s: float = 0.0,
        frames: int = 0,
        timebase: str = "legacy",
    ) -> int:
        with self._lock:
            anchor = self._conn.execute(
                "SELECT COALESCE(time_origin,started_at) FROM sessions WHERE id=?",
                (session_id,),
            ).fetchone()
            started_at = (
                (
                    datetime.fromisoformat(anchor[0]) + timedelta(seconds=start_ts)
                ).isoformat(timespec="milliseconds")
                if anchor and timebase == "session_cfr"
                else now_iso()
            )
            cur = self._conn.execute(
                "INSERT INTO recordings(session_id,path,started_at,start_ts,duration_s,fps,width,height,frames,timebase)"
                " VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    session_id,
                    str(path),
                    started_at,
                    float(start_ts),
                    float(duration_s),
                    float(fps),
                    int(width),
                    int(height),
                    int(frames),
                    timebase,
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def finish_recording(self, rec_id: int, duration_s: float, frames: int) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE recordings SET ended_at=?, duration_s=?, frames=? WHERE id=?",
                (now_iso(), float(duration_s), int(frames), rec_id),
            )
            self._conn.commit()

    def list_recordings(
        self, date_from: str | None = None, date_to: str | None = None
    ) -> list[RecordingRow]:
        sql = "SELECT * FROM recordings WHERE 1=1"
        args: list = []
        if date_from:
            sql += " AND substr(started_at,1,10) >= ?"
            args.append(date_from[:10])
        if date_to:
            sql += " AND substr(started_at,1,10) <= ?"
            args.append(date_to[:10])
        sql += " ORDER BY id DESC"
        with self._lock:
            rows = self._conn.execute(sql, args).fetchall()
        return [RecordingRow(**dict(r)) for r in rows]

    # ------------------------------------------------------------------
    # 事件
    # ------------------------------------------------------------------
    @staticmethod
    def _history_where(
        date_from=None, date_to=None, types=None, has_recording=None, search=""
    ):
        parts, args = ["1=1"], []
        if date_from:
            parts.append("substr(s.started_at,1,10)>=?")
            args.append(date_from[:10])
        if date_to:
            parts.append("substr(s.started_at,1,10)<=?")
            args.append(date_to[:10])
        if types:
            parts.append(
                "EXISTS(SELECT 1 FROM events f WHERE f.session_id=s.id AND f.type IN ("
                + ",".join("?" for _ in types)
                + "))"
            )
            args.extend(types)
        if has_recording is not None:
            parts.append(
                ("" if has_recording else "NOT ")
                + "EXISTS(SELECT 1 FROM recordings r WHERE r.session_id=s.id)"
            )
        if search.strip():
            parts.append(
                "(CAST(s.id AS TEXT) LIKE ? OR COALESCE(s.note,'') LIKE ? OR COALESCE(s.camera,'') LIKE ? OR EXISTS(SELECT 1 FROM recordings r WHERE r.session_id=s.id AND r.path LIKE ?))"
            )
            args.extend(["%" + search.strip() + "%"] * 4)
        return " AND ".join(parts), args

    def history_sessions(self, *, limit=50, offset=0, session_id=None, **filters):
        where, args = self._history_where(**filters)
        if session_id is not None:
            where += " AND s.id=?"
            args.append(session_id)
        with self._lock:
            rows = self._conn.execute(
                "SELECT s.*, (SELECT COUNT(*) FROM events e WHERE e.session_id=s.id) AS event_count, "
                "(SELECT GROUP_CONCAT(DISTINCT e.type) FROM events e WHERE e.session_id=s.id) AS event_types, "
                "(SELECT MAX(ts) FROM samples sm WHERE sm.session_id=s.id) AS last_sample_ts, "
                "(SELECT COUNT(*) FROM recordings r WHERE r.session_id=s.id) AS recording_count, "
                "(SELECT COALESCE(SUM(duration_s),0) FROM recordings r WHERE r.session_id=s.id) AS recording_s "
                "FROM sessions s WHERE "
                + where
                + " ORDER BY s.started_at DESC,s.id DESC LIMIT ? OFFSET ?",
                [*args, limit, offset],
            ).fetchall()
            total = self._conn.execute(
                "SELECT COUNT(*) FROM sessions s WHERE " + where, args
            ).fetchone()[0]
        return {"rows": [dict(r) for r in rows], "total": total}

    def history_summary(self, **filters):
        where, args = self._history_where(**filters)
        event_where = ""
        event_args = []
        if filters.get("types"):
            event_where = (
                " AND e.type IN (" + ",".join("?" for _ in filters["types"]) + ")"
            )
            event_args = list(filters["types"])
        with self._lock:
            sessions = self._conn.execute(
                "SELECT COUNT(*) FROM sessions s WHERE " + where, args
            ).fetchone()[0]
            video = self._conn.execute(
                "SELECT COUNT(*),COALESCE(SUM(r.duration_s),0) FROM recordings r JOIN sessions s ON s.id=r.session_id WHERE "
                + where,
                args,
            ).fetchone()
            events = self._conn.execute(
                "SELECT COUNT(*) FROM events e JOIN sessions s ON s.id=e.session_id WHERE "
                + where
                + event_where,
                [*args, *event_args],
            ).fetchone()[0]
        return {
            "sessions": sessions,
            "recordings": video[0],
            "recording_s": video[1],
            "events": events,
        }

    def history_events(
        self,
        *,
        session_id=None,
        limit=100,
        offset=0,
        ts_from=None,
        ts_to=None,
        **filters,
    ):
        where, args = self._history_where(**filters)
        if session_id is not None:
            where += " AND s.id=?"
            args.append(session_id)
        if filters.get("types"):
            where += " AND e.type IN (" + ",".join("?" for _ in filters["types"]) + ")"
            args.extend(filters["types"])
        if ts_from is not None:
            where += " AND e.end_ts>=?"
            args.append(ts_from)
        if ts_to is not None:
            where += " AND e.start_ts<=?"
            args.append(ts_to)
        with self._lock:
            total = self._conn.execute(
                "SELECT COUNT(*) FROM events e JOIN sessions s ON s.id=e.session_id WHERE "
                + where,
                args,
            ).fetchone()[0]
            rows = self._conn.execute(
                "SELECT e.*,COALESCE(s.time_origin,s.started_at) AS session_started_at,s.note AS session_note FROM events e JOIN sessions s ON s.id=e.session_id WHERE "
                + where
                + " ORDER BY s.started_at DESC,e.start_ts,e.id LIMIT ? OFFSET ?",
                [*args, limit, offset],
            ).fetchall()
        return {"rows": [dict(r) for r in rows], "total": total}

    def recordings_for_session(self, session_id):
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM recordings WHERE session_id=? ORDER BY start_ts,id",
                (session_id,),
            ).fetchall()
        return [RecordingRow(**dict(r)) for r in rows]

    def history_session_bounds(self, session_id):
        with self._lock:
            sample = self._conn.execute(
                "SELECT MIN(ts),MAX(ts) FROM samples WHERE session_id=?", (session_id,)
            ).fetchone()
            event = self._conn.execute(
                "SELECT MAX(end_ts) FROM events WHERE session_id=?", (session_id,)
            ).fetchone()
        return {"sample_from": sample[0], "sample_to": sample[1], "event_to": event[0]}

    def relocate_recording(self, recording_id, path):
        with self._lock:
            self._conn.execute(
                "UPDATE recordings SET path=? WHERE id=?", (str(path), recording_id)
            )
            self._conn.commit()

    def add_event(self, session_id: int, ev: AlertEvent) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO events(session_id,type,start_ts,end_ts,duration_s,score,detail)"
                " VALUES (?,?,?,?,?,?,?)",
                (
                    session_id,
                    ev.event_type.value,
                    float(ev.start_ts),
                    float(ev.end_ts),
                    float(ev.duration),
                    float(ev.score),
                    ev.detail,
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def query_events(
        self,
        date_from: str | None = None,
        date_to: str | None = None,
        types: Sequence[str] | None = None,
        session_id: int | None = None,
        limit: int = 2000,
    ) -> list[EventRow]:
        sql = "SELECT e.* FROM events e JOIN sessions s ON s.id=e.session_id WHERE 1=1"
        args: list = []
        if session_id is not None:
            sql += " AND e.session_id=?"
            args.append(session_id)
        if date_from:
            sql += " AND substr(s.started_at,1,10) >= ?"
            args.append(date_from[:10])
        if date_to:
            sql += " AND substr(s.started_at,1,10) <= ?"
            args.append(date_to[:10])
        if types:
            sql += f" AND e.type IN ({','.join('?' * len(types))})"
            args.extend(types)
        sql += " ORDER BY e.start_ts ASC LIMIT ?"
        args.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, args).fetchall()
        return [EventRow(**dict(r)) for r in rows]

    # ------------------------------------------------------------------
    # 采样
    # ------------------------------------------------------------------
    def add_samples(self, session_id: int, samples: Iterable[tuple]) -> None:
        """批量写入。元组顺序见 :meth:`analysis_to_sample`。"""
        rows = [(session_id, *s) for s in samples]
        if not rows:
            return
        with self._lock:
            self._conn.executemany(
                "INSERT INTO samples(session_id,ts,head_yaw,head_pitch,head_roll,head_state,"
                "ear,perclos,eye_state,closed_s,fatigue_score,smoking_state,smoking_score,"
                "phone_state,phone_score) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                rows,
            )
            self._conn.commit()

    @staticmethod
    def analysis_to_sample(fa: FrameAnalysis) -> tuple:
        pose = fa.pose
        return (
            float(fa.ts),
            float(pose.yaw) if pose else None,
            float(pose.pitch) if pose else None,
            float(pose.roll) if pose else None,
            fa.head_state.value,
            float(fa.ear),
            float(fa.perclos),
            fa.eye_state.value,
            float(fa.closed_duration),
            float(fa.fatigue_score),
            fa.smoking_state.value,
            float(fa.smoking_score),
            fa.phone_state.value,
            float(fa.phone_score),
        )

    def query_samples(
        self,
        session_id: int | None = None,
        ts_from: float | None = None,
        ts_to: float | None = None,
        limit: int = 200000,
        offset: int = 0,
    ) -> list[dict]:
        sql = "SELECT * FROM samples WHERE 1=1"
        args: list = []
        if session_id is not None:
            sql += " AND session_id=?"
            args.append(session_id)
        if ts_from is not None:
            sql += " AND ts>=?"
            args.append(float(ts_from))
        if ts_to is not None:
            sql += " AND ts<=?"
            args.append(float(ts_to))
        sql += " ORDER BY ts ASC, id ASC LIMIT ? OFFSET ?"
        args.extend((limit, offset))
        with self._lock:
            rows = self._conn.execute(sql, args).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # 统计
    # ------------------------------------------------------------------
    def stats_by_type(
        self, date_from: str | None = None, date_to: str | None = None
    ) -> list[dict]:
        sql = (
            "SELECT e.type AS type, COUNT(*) AS count, COALESCE(SUM(e.duration_s),0) AS total_s,"
            " COALESCE(AVG(e.duration_s),0) AS avg_s, COALESCE(MAX(e.score),0) AS max_score"
            " FROM events e JOIN sessions s ON s.id=e.session_id WHERE 1=1"
        )
        args: list = []
        if date_from:
            sql += " AND substr(s.started_at,1,10) >= ?"
            args.append(date_from[:10])
        if date_to:
            sql += " AND substr(s.started_at,1,10) <= ?"
            args.append(date_to[:10])
        sql += " GROUP BY e.type ORDER BY count DESC"
        with self._lock:
            rows = self._conn.execute(sql, args).fetchall()
        return [dict(r) for r in rows]

    def stats_by_day(self, days: int = 14) -> list[dict]:
        since = (datetime.now() - timedelta(days=days)).date().isoformat()
        sql = (
            "SELECT substr(s.started_at,1,10) AS day, e.type AS type, COUNT(*) AS count,"
            " COALESCE(SUM(e.duration_s),0) AS total_s"
            " FROM events e JOIN sessions s ON s.id=e.session_id"
            " WHERE substr(s.started_at,1,10) >= ? GROUP BY day, e.type ORDER BY day ASC"
        )
        with self._lock:
            rows = self._conn.execute(sql, (since,)).fetchall()
        return [dict(r) for r in rows]

    def eye_summary(
        self, date_from: str | None = None, date_to: str | None = None
    ) -> dict:
        """有效采样的时间加权统计；闭眼时长为估算，缺少有效观测时均值为 None。"""
        from .statistics import eye_summary

        with self._lock:
            return eye_summary(self, date_from, date_to)

    # ------------------------------------------------------------------
    # 维护
    # ------------------------------------------------------------------
    def delete_session(self, session_id: int) -> list[str]:
        """删除会话及其关联数据，返回需要删除的录像文件路径。"""
        with self._lock:
            rows = self._conn.execute(
                "SELECT path FROM recordings WHERE session_id=?", (session_id,)
            ).fetchall()
            paths = [str(r["path"]) for r in rows]
            self._conn.execute("DELETE FROM sessions WHERE id=?", (session_id,))
            self._conn.commit()
        log.info("删除会话 #%s 及其 %d 个录像", session_id, len(paths))
        return paths

    def purge_before(self, days: int) -> list[str]:
        """清理早于 N 天的会话，返回待删除的录像路径。"""
        cutoff = (datetime.now() - timedelta(days=max(0, days))).date().isoformat()
        with self._lock:
            rows = self._conn.execute(
                "SELECT id FROM sessions WHERE substr(started_at,1,10) < ?", (cutoff,)
            ).fetchall()
            ids = [int(r["id"]) for r in rows]
        paths: list[str] = []
        for sid in ids:
            paths.extend(self.delete_session(sid))
        return paths

    def vacuum(self) -> None:
        with self._lock:
            self._conn.execute("VACUUM")
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:  # noqa: BLE001
                pass


__all__ = ["Database", "EventRow", "RecordingRow"]

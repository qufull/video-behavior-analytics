# =============================================================================
# utils/logger.py — Логгер событий + SQLite Ситуационного центра:
# - Таблица incidents (со статусами реагирования ГБР и Active Learning)
# - Таблица users (RBAC: admin / operator / viewer)
# - Таблица audit_log (журнал действий операторов)
# - Экспорт CSV и печатного отчёта смены (HTML)
# =============================================================================

import csv
import html
import io
import json
import os
import shutil
import sqlite3
import threading
import time
from datetime import datetime, timedelta, timezone
from werkzeug.security import generate_password_hash, check_password_hash
from config import LOG_INTERVAL_SECONDS, DB_RETENTION_DAYS, DB_MAX_INCIDENTS, MIN_DISK_FREE_MB


class IncidentDB:
    """
    Потокобезопасная SQLite-база данных (WAL-режим) системы видеонаблюдения.
    """

    def __init__(self, output_dir: str):
        os.makedirs(output_dir, exist_ok=True)
        self.db_path = os.path.join(output_dir, "surveillance.db")
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False, timeout=10.0)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._init_schema()
        self._seed_default_users()

    def _init_schema(self):
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS incidents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    stream_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    frame INTEGER NOT NULL,
                    people_count INTEGER NOT NULL,
                    density TEXT,
                    severity TEXT,
                    alert_type TEXT,
                    message TEXT,
                    conditions_json TEXT,
                    behavior_json TEXT,
                    clip_file TEXT,
                    thumb_file TEXT,
                    feedback TEXT DEFAULT 'unreviewed',
                    dispatch_status TEXT DEFAULT 'new',
                    assigned_unit TEXT DEFAULT '',
                    operator_note TEXT DEFAULT '',
                    handled_by TEXT DEFAULT ''
                )
                """
            )
            cols = [r[1] for r in self._conn.execute("PRAGMA table_info(incidents)").fetchall()]
            for col_name, col_def in [
                ("feedback", "TEXT DEFAULT 'unreviewed'"),
                ("dispatch_status", "TEXT DEFAULT 'new'"),
                ("assigned_unit", "TEXT DEFAULT ''"),
                ("operator_note", "TEXT DEFAULT ''"),
                ("handled_by", "TEXT DEFAULT ''"),
            ]:
                if col_name not in cols:
                    self._conn.execute(f"ALTER TABLE incidents ADD COLUMN {col_name} {col_def}")

            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    full_name TEXT NOT NULL,
                    role TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    username TEXT NOT NULL,
                    role TEXT NOT NULL,
                    action TEXT NOT NULL,
                    details TEXT DEFAULT ''
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS streams_config (
                    stream_id TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    sector TEXT DEFAULT '',
                    priority TEXT DEFAULT 'high',
                    map_pos_json TEXT DEFAULT '[30, 45]',
                    settings_json TEXT DEFAULT '{}',
                    zones_json TEXT DEFAULT '{}',
                    loop_file INTEGER DEFAULT 1,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._conn.commit()

    def _seed_default_users(self):
        with self._lock:
            cnt = self._conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
            if cnt == 0:
                defaults = [
                    ("admin", generate_password_hash("admin123"), "Начальник смены (Админ)", "admin"),
                    ("operator", generate_password_hash("oper123"), "Дежурный оператор #1", "operator"),
                    ("viewer", generate_password_hash("view123"), "Наблюдатель ЕДДС", "viewer"),
                ]
                self._conn.executemany(
                    "INSERT INTO users (username, password_hash, full_name, role) VALUES (?, ?, ?, ?)",
                    defaults,
                )
                self._conn.commit()

    def authenticate(self, username: str, password: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
        if not row:
            return None
        if check_password_hash(row["password_hash"], password):
            return {
                "username": row["username"],
                "full_name": row["full_name"],
                "role": row["role"],
            }
        return None

    def log_audit(self, username: str, role: str, action: str, details: str = "") -> None:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
        with self._lock:
            self._conn.execute(
                "INSERT INTO audit_log (timestamp, username, role, action, details) VALUES (?, ?, ?, ?, ?)",
                (ts, username, role, action, details),
            )
            self._conn.commit()

    def query_audit(self, limit: int = 80) -> list[dict]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def add_incident(
        self,
        stream_id: str,
        timestamp: str,
        frame: int,
        people_count: int,
        density: str,
        severity: str,
        alert_type: str,
        message: str,
        conditions: dict,
        behavior_counts: dict,
        clip_file: str = "",
        thumb_file: str = "",
    ) -> int:
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO incidents (
                    stream_id, timestamp, frame, people_count, density,
                    severity, alert_type, message, conditions_json,
                    behavior_json, clip_file, thumb_file
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    stream_id, timestamp, frame, people_count, density,
                    severity, alert_type, message,
                    json.dumps(conditions, ensure_ascii=False),
                    json.dumps(behavior_counts, ensure_ascii=False),
                    clip_file, thumb_file,
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def query(self, stream_id: str | None = None, severity: str | None = None, limit: int = 80) -> list[dict]:
        clauses = []
        params: list = []
        if stream_id:
            clauses.append("stream_id = ?")
            params.append(stream_id)
        if severity:
            clauses.append("severity = ?")
            params.append(severity)

        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"SELECT * FROM incidents {where} ORDER BY id DESC LIMIT ?"
        params.append(limit)

        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()

        result = []
        for r in rows:
            result.append({
                "id": r["id"],
                "stream_id": r["stream_id"],
                "timestamp": r["timestamp"],
                "frame": r["frame"],
                "people_count": r["people_count"],
                "density": r["density"],
                "severity": r["severity"],
                "alert_type": r["alert_type"],
                "message": r["message"],
                "conditions": json.loads(r["conditions_json"] or "{}"),
                "behavior": json.loads(r["behavior_json"] or "{}"),
                "clip_file": r["clip_file"] or "",
                "thumb_file": r["thumb_file"] or "",
                "feedback": r["feedback"] or "unreviewed",
                "dispatch_status": r["dispatch_status"] or "new",
                "assigned_unit": r["assigned_unit"] or "",
                "operator_note": r["operator_note"] or "",
                "handled_by": r["handled_by"] or "",
            })
        return result

    def set_feedback(self, incident_id: int, feedback: str, clips_dir: str = "", feedback_dir: str = "") -> dict | None:
        if feedback not in ("confirmed", "false_positive", "unreviewed"):
            return None
        d_status = "false_positive" if feedback == "false_positive" else ("dispatched" if feedback == "confirmed" else "new")
        with self._lock:
            self._conn.execute(
                "UPDATE incidents SET feedback = ?, dispatch_status = ? WHERE id = ?",
                (feedback, d_status, incident_id),
            )
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM incidents WHERE id = ?", (incident_id,)).fetchone()
        if not row:
            return None
        if feedback == "false_positive" and clips_dir and feedback_dir and row["clip_file"]:
            try:
                fp_dir = os.path.join(feedback_dir, "false_positives")
                os.makedirs(fp_dir, exist_ok=True)
                src_clip = os.path.join(clips_dir, row["clip_file"])
                if os.path.exists(src_clip):
                    shutil.copy2(src_clip, os.path.join(fp_dir, row["clip_file"]))
            except Exception:
                pass
        return {"id": row["id"], "feedback": row["feedback"], "dispatch_status": row["dispatch_status"]}

    def update_dispatch(
        self,
        incident_id: int,
        dispatch_status: str,
        assigned_unit: str = "",
        operator_note: str = "",
        handled_by: str = "",
        clips_dir: str = "",
        feedback_dir: str = "",
    ) -> dict | None:
        if dispatch_status not in ("new", "dispatched", "resolved", "false_positive"):
            return None
        fb = "false_positive" if dispatch_status == "false_positive" else ("confirmed" if dispatch_status in ("dispatched", "resolved") else "unreviewed")
        with self._lock:
            self._conn.execute(
                """
                UPDATE incidents
                SET dispatch_status = ?, assigned_unit = ?, operator_note = ?, handled_by = ?, feedback = ?
                WHERE id = ?
                """,
                (dispatch_status, assigned_unit, operator_note, handled_by, fb, incident_id),
            )
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM incidents WHERE id = ?", (incident_id,)).fetchone()
        if not row:
            return None
        if dispatch_status == "false_positive" and clips_dir and feedback_dir and row["clip_file"]:
            try:
                fp_dir = os.path.join(feedback_dir, "false_positives")
                os.makedirs(fp_dir, exist_ok=True)
                src_clip = os.path.join(clips_dir, row["clip_file"])
                if os.path.exists(src_clip):
                    shutil.copy2(src_clip, os.path.join(fp_dir, row["clip_file"]))
            except Exception:
                pass
        return {
            "id": row["id"],
            "dispatch_status": row["dispatch_status"],
            "assigned_unit": row["assigned_unit"],
            "operator_note": row["operator_note"],
            "handled_by": row["handled_by"],
            "feedback": row["feedback"],
        }

    def export_csv(self) -> str:
        rows = self.query(limit=5000)
        buf = io.StringIO()
        writer = csv.writer(buf, delimiter=";")
        writer.writerow(["ID", "Камера", "Время (UTC)", "Кадр", "Людей", "Важность", "Тип", "Сообщение", "Статус", "Экипаж", "Дежурный", "Примечание"])
        for r in rows:
            writer.writerow([
                r["id"], r["stream_id"], r["timestamp"], r["frame"],
                r["people_count"], r["severity"], r["alert_type"], r["message"],
                r["dispatch_status"], r["assigned_unit"], r["handled_by"], r["operator_note"],
            ])
        return "\ufeff" + buf.getvalue()

    def generate_shift_report_html(self) -> str:
        rows = self.query(limit=200)
        audit = self.query_audit(limit=40)
        now_str = datetime.now().strftime("%d.%m.%Y %H:%M:%S")
        inc_rows_html = "".join(
            f"<tr><td>#{r['id']}</td><td>{html.escape(r['timestamp'])}</td>"
            f"<td>{html.escape(r['stream_id'])}</td><td>{r['people_count']}</td>"
            f"<td>{html.escape(r['severity'])}</td><td>{html.escape(r['message'])}</td>"
            f"<td>{html.escape(r['dispatch_status'])} {html.escape(r['assigned_unit'])}</td>"
            f"<td>{html.escape(r['handled_by'])} {html.escape(r['operator_note'])}</td></tr>"
            for r in rows
        )
        audit_html = "".join(
            f"<li><code>{html.escape(a['timestamp'])}</code> <b>{html.escape(a['username'])}</b> ({html.escape(a['role'])}) — {html.escape(a['action'])}: {html.escape(a['details'])}</li>"
            for a in audit
        )
        return f"""<!DOCTYPE html><html lang="ru"><head><meta charset="utf-8">
<title>Сводка смены — Безопасный город</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;padding:30px;color:#1e293b}}h1{{margin-bottom:4px}}
table{{width:100%;border-collapse:collapse;margin-top:16px;font-size:13px}}
th,td{{border:1px solid #cbd5e1;padding:7px 9px;text-align:left}}th{{background:#f1f5f9}}
@media print{{.no-print{{display:none}}}}</style></head><body>
<button class="no-print" onclick="window.print()" style="padding:8px 16px;margin-bottom:16px;cursor:pointer">🖨 Печать / Сохранить в PDF</button>
<h1>СВОДКА ПРОИСШЕСТВИЙ — СИТУАЦИОННЫЙ ЦЕНТР «БЕЗОПАСНЫЙ ГОРОД»</h1>
<p>Сформировано: {now_str} | Записей: {len(rows)}</p>
<table><thead><tr><th>ID</th><th>Время (UTC)</th><th>Камера</th><th>Людей</th><th>Уровень</th><th>Описание события</th><th>Реагирование</th><th>Оператор / Заметка</th></tr></thead>
<tbody>{inc_rows_html or '<tr><td colspan="8">Инцидентов за смену нет</td></tr>'}</tbody></table>
<h2 style="margin-top:28px">Журнал аудита операторов</h2><ul>{audit_html or '<li>Нет записей</li>'}</ul>
</body></html>"""

    def upsert_stream(
        self,
        stream_id: str,
        source: str,
        sector: str = "",
        priority: str = "high",
        map_pos: list | None = None,
        settings: dict | None = None,
        zones: dict | None = None,
        loop_file: bool = True,
    ) -> None:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO streams_config (stream_id, source, sector, priority, map_pos_json, settings_json, zones_json, loop_file, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(stream_id) DO UPDATE SET
                    source=excluded.source,
                    sector=excluded.sector,
                    priority=excluded.priority,
                    map_pos_json=excluded.map_pos_json,
                    settings_json=excluded.settings_json,
                    zones_json=excluded.zones_json,
                    loop_file=excluded.loop_file,
                    updated_at=excluded.updated_at
                """,
                (
                    stream_id,
                    str(source),
                    str(sector),
                    str(priority),
                    json.dumps(map_pos if map_pos is not None else [30, 45]),
                    json.dumps(settings or {}, ensure_ascii=False),
                    json.dumps(zones or {}, ensure_ascii=False),
                    1 if loop_file else 0,
                    ts,
                ),
            )
            self._conn.commit()

    def delete_stream_config(self, stream_id: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM streams_config WHERE stream_id = ?", (stream_id,))
            self._conn.commit()

    def load_streams(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM streams_config ORDER BY updated_at ASC").fetchall()
        out = []
        for r in rows:
            out.append({
                "stream_id": r["stream_id"],
                "source": r["source"],
                "sector": r["sector"] or "",
                "priority": r["priority"] or "high",
                "map_pos": json.loads(r["map_pos_json"] or "[30, 45]"),
                "settings": json.loads(r["settings_json"] or "{}"),
                "zones": json.loads(r["zones_json"] or "{}"),
                "loop_file": bool(r["loop_file"]),
            })
        return out

    def prune_old_records(
        self,
        retention_days: int = DB_RETENTION_DAYS,
        max_incidents: int = DB_MAX_INCIDENTS,
        clips_dir: str = "",
        min_free_mb: int = MIN_DISK_FREE_MB,
    ) -> dict:
        """Удаляет устаревшие инциденты/логи и следит за свободным местом на диске."""
        cutoff = (datetime.now(timezone.utc) - timedelta(days=max(1, retention_days))).strftime("%Y-%m-%dT%H:%M:%S")
        deleted_rows = 0
        deleted_clips = 0
        with self._lock:
            c1 = self._conn.execute("DELETE FROM incidents WHERE timestamp < ?", (cutoff,))
            deleted_rows += c1.rowcount or 0
            self._conn.execute("DELETE FROM audit_log WHERE timestamp < ?", (cutoff,))
            cnt = self._conn.execute("SELECT COUNT(*) FROM incidents").fetchone()[0]
            if cnt > max_incidents:
                c2 = self._conn.execute(
                    "DELETE FROM incidents WHERE id NOT IN (SELECT id FROM incidents ORDER BY id DESC LIMIT ?)",
                    (max_incidents,),
                )
                deleted_rows += c2.rowcount or 0
            self._conn.commit()

        if clips_dir and os.path.isdir(clips_dir):
            try:
                free_mb = shutil.disk_usage(clips_dir).free / (1024 * 1024)
                if free_mb < min_free_mb:
                    files = sorted(
                        [os.path.join(clips_dir, fn) for fn in os.listdir(clips_dir)],
                        key=os.path.getmtime,
                    )
                    for old_f in files:
                        try:
                            os.remove(old_f)
                            deleted_clips += 1
                            if shutil.disk_usage(clips_dir).free / (1024 * 1024) >= min_free_mb * 1.2:
                                break
                        except OSError:
                            pass
            except Exception:
                pass
        return {"deleted_rows": deleted_rows, "deleted_clips": deleted_clips}

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class EventLogger:
    """Пишет события потока в JSON и дублирует тревоги в SQLite IncidentDB."""

    def __init__(self, stream_id: str, output_dir: str, db: IncidentDB | None = None):
        self.stream_id = stream_id
        self.output_dir = output_dir
        self.db = db
        os.makedirs(output_dir, exist_ok=True)

        self.log_path = os.path.join(output_dir, f"stream_{stream_id}_log.json")
        self._lock = threading.Lock()
        self._last_log_time = 0.0
        self._last_alert_log_time = 0.0

        self._data = {
            "stream_id": stream_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "events": [],
        }
        self._flush()
        print(f"[Logger] Лог для потока '{stream_id}' → {self.log_path}")

    def log_frame(
        self,
        stream_id: str,
        frame_index: int,
        crowd_info: dict,
        tracked_objects: list[dict],
        conditions: dict,
        behavior_info: dict | None = None,
        zone_info: dict | None = None,
        clip_file: str = "",
        thumb_file: str = "",
    ) -> None:
        now = time.time()
        beh_alert = bool(behavior_info and behavior_info.get("alert"))
        zone_alert = bool(zone_info and zone_info.get("alert"))
        is_alert = bool(crowd_info.get("alert", False) or beh_alert or zone_alert)

        if is_alert:
            if now - self._last_alert_log_time < LOG_INTERVAL_SECONDS:
                return
            self._last_alert_log_time = now
        else:
            if now - self._last_log_time < LOG_INTERVAL_SECONDS:
                return
        self._last_log_time = now

        tracked_compact = [
            {
                "id": obj.get("id"),
                "bbox": [round(v, 1) for v in obj.get("bbox", [])],
                "conf": round(obj.get("conf", 0.0), 3),
                "behavior": obj.get("behavior", "unknown"),
            }
            for obj in tracked_objects
        ]

        msgs = []
        if zone_alert and zone_info.get("alert_message"):
            msgs.append(zone_info["alert_message"])
        if beh_alert and behavior_info.get("alert_message"):
            msgs.append(behavior_info["alert_message"])
        if crowd_info.get("alert") and crowd_info.get("alert_message"):
            msgs.append(crowd_info["alert_message"])
        alert_msg = "; ".join(msgs)

        ts_str = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
        beh_counts = behavior_info.get("counts", {}) if behavior_info else {}
        cond_dict = {
            "night": conditions.get("night", False),
            "fog": conditions.get("fog", False),
            "rain": conditions.get("rain", False),
        }

        event = {
            "timestamp": ts_str,
            "frame": frame_index,
            "people_count": crowd_info.get("count", 0),
            "density": crowd_info.get("density", "unknown"),
            "alert": is_alert,
            "alert_message": alert_msg,
            "behavior_counts": beh_counts,
            "anomalies": behavior_info.get("anomalies", []) if behavior_info else [],
            "conditions": cond_dict,
            "tracked_objects": tracked_compact,
        }

        if is_alert and self.db is not None:
            severity = "critical" if (zone_alert or (behavior_info and behavior_info.get("alert_severity") == "critical") or crowd_info.get("density") == "critical") else "medium"
            a_type = "zone" if zone_alert else (behavior_info["anomalies"][0]["type"] if beh_alert and behavior_info.get("anomalies") else crowd_info.get("alert_type", "crowd"))
            self.db.add_incident(
                stream_id=stream_id, timestamp=ts_str, frame=frame_index,
                people_count=crowd_info.get("count", 0),
                density=crowd_info.get("density", "unknown"),
                severity=severity, alert_type=a_type, message=alert_msg,
                conditions=cond_dict, behavior_counts=beh_counts,
                clip_file=clip_file, thumb_file=thumb_file,
            )

        with self._lock:
            self._data["events"].append(event)
            if len(self._data["events"]) > 500:
                self._data["events"] = self._data["events"][-500:]
            self._flush()

    def _flush(self) -> None:
        try:
            tmp_path = f"{self.log_path}.tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(self._data, f, ensure_ascii=False, indent=2)
            os.replace(tmp_path, self.log_path)
        except Exception as e:
            print(f"[Logger] Ошибка записи лога: {e}")

    def finalize(self) -> None:
        with self._lock:
            self._data["finished_at"] = datetime.now(timezone.utc).isoformat()
            self._flush()
        print(f"[Logger] Лог '{self.stream_id}' сохранён: {self.log_path}")

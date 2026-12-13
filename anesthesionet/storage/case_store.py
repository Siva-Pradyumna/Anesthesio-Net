"""
Persistent Storage & Audit Archival Module (SQLite + JSONL Telemetry Stream)
Stores surgical case summaries, intraoperative event logs, and continuous
2 Hz telemetry archives under data/ without blocking live control loops.
"""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, Iterator


class CaseAuditStore:
    """
    Thread-safe SQLite + JSONL storage engine for AnesthesioNet-AI.
    """

    def __init__(
        self,
        db_path: str | Path = "data/anesthesionet.db",
        log_dir: str | Path = "data/logs",
    ):
        self.db_path = Path(db_path)
        self.log_dir = Path(log_dir)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS surgical_cases (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        suite_id TEXT NOT NULL,
                        patient_name TEXT NOT NULL,
                        procedure_name TEXT NOT NULL,
                        age REAL NOT NULL,
                        weight_kg REAL NOT NULL,
                        sex TEXT NOT NULL,
                        surgery_duration_sec REAL NOT NULL,
                        wakeup_time_sec REAL,
                        final_bis REAL,
                        final_map REAL,
                        mode TEXT NOT NULL,
                        autonomy_level TEXT NOT NULL,
                        summary_json TEXT NOT NULL,
                        archived_at TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS case_events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        case_id INTEGER NOT NULL,
                        suite_id TEXT NOT NULL,
                        event_time TEXT NOT NULL,
                        tag TEXT NOT NULL,
                        text TEXT NOT NULL,
                        log_type TEXT NOT NULL,
                        FOREIGN KEY (case_id) REFERENCES surgical_cases(id)
                    )
                    """
                )
                conn.commit()

    def append_telemetry_jsonl(self, suite_id: str, payload: dict[str, Any]) -> None:
        """Appends a compact 2 Hz telemetry snapshot to suite-specific JSONL stream."""
        log_file = self.log_dir / f"{suite_id}_telemetry.jsonl"
        compact = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "suite_id": suite_id,
            "t_sec": payload.get("time_seconds"),
            "phase": payload.get("phase"),
            "mode": payload.get("mode"),
            "vitals": payload.get("vitals"),
            "infusion_rates": payload.get("infusion_rates"),
            "safety": payload.get("safety"),
            "ekf": payload.get("ekf"),
        }
        line = json.dumps(compact, default=float) + "\n"
        with self._lock:
            with log_file.open("a", encoding="utf-8") as fh:
                fh.write(line)

    def archive_case(
        self,
        suite_id: str,
        surgery_meta: dict[str, Any],
        patient_age: float,
        patient_weight: float,
        patient_sex: str,
        payload: dict[str, Any],
        event_log: list[dict[str, Any]],
        challenge_history: list[dict[str, Any]],
    ) -> int:
        """Archives a surgical session and its full event audit trail into SQLite."""
        timers = payload.get("timers", {})
        vitals = payload.get("vitals", {})
        summary = {
            "surgery_meta": surgery_meta,
            "timers": timers,
            "final_vitals": vitals,
            "final_infusion_rates": payload.get("infusion_rates", {}),
            "challenge_history": challenge_history,
            "event_count": len(event_log),
        }
        archived_at = datetime.now(timezone.utc).isoformat()

        with self._lock:
            with self._connect() as conn:
                cur = conn.execute(
                    """
                    INSERT INTO surgical_cases (
                        suite_id, patient_name, procedure_name, age, weight_kg, sex,
                        surgery_duration_sec, wakeup_time_sec, final_bis, final_map,
                        mode, autonomy_level, summary_json, archived_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        suite_id,
                        str(surgery_meta.get("patient_name", "Unknown")),
                        str(surgery_meta.get("procedure_name", "Unknown")),
                        float(patient_age),
                        float(patient_weight),
                        str(patient_sex),
                        float(timers.get("surgery_duration_sec", 0.0)),
                        timers.get("time_to_wakeup_sec"),
                        vitals.get("filtered_bis"),
                        vitals.get("filtered_map"),
                        str(payload.get("mode", "MODE_A_SIMULATOR")),
                        str(payload.get("autonomy_level", "LEVEL_4_CLOSED_LOOP")),
                        json.dumps(summary, default=float),
                        archived_at,
                    ),
                )
                case_id = int(cur.lastrowid or 0)
                for ev in event_log:
                    conn.execute(
                        """
                        INSERT INTO case_events (case_id, suite_id, event_time, tag, text, log_type)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            case_id,
                            suite_id,
                            str(ev.get("time", "00:00")),
                            str(ev.get("tag", "INFO")),
                            str(ev.get("text", "")),
                            str(ev.get("type", "info")),
                        ),
                    )
                conn.commit()
                return case_id

    def list_cases(self, limit: int = 25) -> list[dict[str, Any]]:
        """Lists archived surgical cases ordered by newest first."""
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT id, suite_id, patient_name, procedure_name, age, weight_kg, sex,
                           surgery_duration_sec, wakeup_time_sec, final_bis, final_map,
                           mode, autonomy_level, archived_at
                    FROM surgical_cases
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (int(limit),),
                ).fetchall()
                return [dict(r) for r in rows]

    def get_case(self, case_id: int) -> dict[str, Any] | None:
        """Retrieves full archived report and events for a given SQLite case id."""
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT * FROM surgical_cases WHERE id = ?", (int(case_id),)
                ).fetchone()
                if not row:
                    return None
                events = conn.execute(
                    "SELECT event_time, tag, text, log_type FROM case_events WHERE case_id = ? ORDER BY id ASC",
                    (int(case_id),),
                ).fetchall()
                rec = dict(row)
                rec["summary"] = json.loads(rec.pop("summary_json"))
                rec["events"] = [dict(e) for e in events]
                return rec

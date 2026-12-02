"""SQLite persistence layer for TrustChain AI decisions, source trust, and calibration state."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

from trustchain.models import AuditTrail, SourceProfile


class TrustChainStore:
    """Thread-safe SQLite store for audit trails, provenance profiles, and calibration parameters."""

    def __init__(self, db_path: str | Path = "trustchain.db") -> None:
        self.db_path = str(db_path)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS decisions (
                    decision_id TEXT PRIMARY KEY,
                    case_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    payload TEXT NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS source_profiles (
                    source_id TEXT PRIMARY KEY,
                    payload TEXT NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS engine_state (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            self._conn.commit()

    def save_decision(self, audit: AuditTrail) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO decisions (decision_id, case_id, created_at, payload)
                VALUES (?, ?, ?, ?)
                """,
                (audit.decision_id, audit.case_id, audit.created_at.isoformat(), audit.model_dump_json()),
            )
            self._conn.commit()

    def get_decision(self, decision_id: str) -> AuditTrail | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload FROM decisions WHERE decision_id = ?",
                (decision_id,),
            ).fetchone()
        if not row:
            return None
        return AuditTrail.model_validate_json(row[0])

    def list_decisions(self, limit: int = 100) -> list[AuditTrail]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT payload FROM decisions ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [AuditTrail.model_validate_json(r[0]) for r in rows]

    def save_source_profiles(self, profiles: list[SourceProfile]) -> None:
        with self._lock:
            for profile in profiles:
                self._conn.execute(
                    "INSERT OR REPLACE INTO source_profiles (source_id, payload) VALUES (?, ?)",
                    (profile.source_id, profile.model_dump_json()),
                )
            self._conn.commit()

    def load_source_profiles(self) -> dict[str, SourceProfile]:
        with self._lock:
            rows = self._conn.execute("SELECT source_id, payload FROM source_profiles").fetchall()
        return {sid: SourceProfile.model_validate_json(payload) for sid, payload in rows}

    def get_float_state(self, key: str, default: float) -> float:
        with self._lock:
            row = self._conn.execute("SELECT value FROM engine_state WHERE key = ?", (key,)).fetchone()
        if not row:
            return default
        try:
            return float(json.loads(row[0]))
        except (ValueError, TypeError):
            return default

    def set_float_state(self, key: str, value: float) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO engine_state (key, value) VALUES (?, ?)",
                (key, json.dumps(value)),
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

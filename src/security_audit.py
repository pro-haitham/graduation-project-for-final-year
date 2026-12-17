import os
import json
import time
import sqlite3
import hashlib
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Dict, Any, Tuple, Optional, Iterator


class SecurityAuditManager:
    """
    Day 24 Deliverable:
    - Tamper-evident SHA-256 hash-chained SQLite audit log (logs/security_audit.db).
    - Rate-limiting & anti-spoof brute-force lockout after consecutive failures.
    """
    GENESIS_HASH = "0" * 64

    def __init__(
        self,
        db_path: str = "logs/security_audit.db",
        max_consecutive_failures: int = 3,
        lockout_duration_sec: int = 60
    ) -> None:
        self.db_path = db_path
        self.max_consecutive_failures = max_consecutive_failures
        self.lockout_duration_sec = lockout_duration_sec
        self.consecutive_failures = 0
        self.lockout_until: float = 0.0

        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS audit_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_utc TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    passive_score REAL NOT NULL,
                    identity_score REAL NOT NULL,
                    details_json TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    record_hash TEXT NOT NULL
                )
            """)

    @staticmethod
    def _compute_hash(
        prev_hash: str,
        timestamp_utc: str,
        event_type: str,
        user_id: str,
        decision: str,
        passive_score: float,
        identity_score: float,
        details_json: str
    ) -> str:
        payload = (
            f"{prev_hash}|{timestamp_utc}|{event_type}|{user_id}|"
            f"{decision}|{passive_score:.4f}|{identity_score:.4f}|{details_json}"
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def check_lockout(self) -> Tuple[bool, int]:
        now = time.time()
        if now < self.lockout_until:
            return True, int(self.lockout_until - now) + 1
        return False, 0

    def log_event(
        self,
        event_type: str,
        user_id: str,
        decision: str,
        passive_score: float = 0.0,
        identity_score: float = 0.0,
        details: Optional[Dict[str, Any]] = None
    ) -> str:
        ts = datetime.now(timezone.utc).isoformat()
        details_str = json.dumps(details or {}, sort_keys=True)

        with self._connect() as conn:
            cur = conn.execute("SELECT record_hash FROM audit_events ORDER BY id DESC LIMIT 1")
            row = cur.fetchone()
            prev_hash = row[0] if row else self.GENESIS_HASH

            rec_hash = self._compute_hash(
                prev_hash, ts, event_type, user_id, decision,
                passive_score, identity_score, details_str
            )
            conn.execute(
                """
                INSERT INTO audit_events (
                    timestamp_utc, event_type, user_id, decision,
                    passive_score, identity_score, details_json,
                    prev_hash, record_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (ts, event_type, user_id, decision, passive_score, identity_score, details_str, prev_hash, rec_hash)
            )

        if decision == "GRANTED":
            self.consecutive_failures = 0
            self.lockout_until = 0.0
        elif decision in ("DENIED", "SPOOF_BLOCKED"):
            self.consecutive_failures += 1
            if self.consecutive_failures >= self.max_consecutive_failures:
                self.lockout_until = time.time() + self.lockout_duration_sec

        return rec_hash

    def verify_chain_integrity(self) -> Tuple[bool, int, str]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, timestamp_utc, event_type, user_id, decision,
                       passive_score, identity_score, details_json, prev_hash, record_hash
                FROM audit_events ORDER BY id ASC
                """
            ).fetchall()

        expected_prev = self.GENESIS_HASH
        for row in rows:
            (rid, ts, etype, uid, dec, pscore, iscore, djson, prev_h, rec_h) = row
            if prev_h != expected_prev:
                return False, len(rows), f"Broken chain link at row id={rid}"
            recalc = self._compute_hash(prev_h, ts, etype, uid, dec, pscore, iscore, djson)
            if recalc != rec_h:
                return False, len(rows), f"Tampered payload hash at row id={rid}"
            expected_prev = rec_h

        return True, len(rows), "OK"

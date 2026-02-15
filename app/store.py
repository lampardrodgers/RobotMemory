from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import Settings


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _to_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True)


def _from_json(raw: str | None, default: Any) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return default


@dataclass(slots=True)
class SessionState:
    session_id: str
    household_id: str
    user_id: str
    history: list[dict[str, str]]


class SQLiteStore:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._lock = threading.RLock()
        db_parent = Path(settings.db_path).parent
        db_parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(settings.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        with self._lock, self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    household_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'member',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (household_id, user_id)
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    household_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    title TEXT NOT NULL DEFAULT '',
                    history_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS user_settings (
                    user_id TEXT PRIMARY KEY,
                    model TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS global_thresholds (
                    household_id TEXT PRIMARY KEY,
                    soft REAL NOT NULL,
                    medium REAL NOT NULL,
                    hard REAL NOT NULL,
                    emergency REAL NOT NULL,
                    context_window INTEGER NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS session_thresholds (
                    session_id TEXT PRIMARY KEY,
                    soft REAL,
                    medium REAL,
                    hard REAL,
                    emergency REAL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS memory_nodes (
                    id TEXT PRIMARY KEY,
                    household_id TEXT NOT NULL,
                    subject_id TEXT NOT NULL,
                    type TEXT NOT NULL,
                    modality TEXT NOT NULL,
                    content TEXT NOT NULL,
                    summary TEXT NOT NULL DEFAULT '',
                    source_refs TEXT NOT NULL DEFAULT '[]',
                    importance REAL NOT NULL,
                    confidence REAL NOT NULL,
                    strength REAL NOT NULL,
                    novelty REAL NOT NULL,
                    emotional_weight REAL NOT NULL,
                    decay_lambda REAL NOT NULL,
                    retention_class TEXT NOT NULL,
                    visibility TEXT NOT NULL,
                    status TEXT NOT NULL,
                    tokens INTEGER NOT NULL DEFAULT 0,
                    retrieval_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    last_access_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_memory_query
                    ON memory_nodes(household_id, subject_id, status, created_at);

                CREATE TABLE IF NOT EXISTS compression_artifacts (
                    id TEXT PRIMARY KEY,
                    household_id TEXT NOT NULL,
                    subject_id TEXT NOT NULL,
                    cycle TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    source_ids TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_compression_query
                    ON compression_artifacts(household_id, subject_id, cycle, created_at);

                CREATE TABLE IF NOT EXISTS persona_profiles (
                    household_id TEXT NOT NULL,
                    subject_id TEXT NOT NULL,
                    core_traits TEXT NOT NULL DEFAULT '[]',
                    speaking_style TEXT NOT NULL DEFAULT '',
                    catchphrases TEXT NOT NULL DEFAULT '[]',
                    taboo TEXT NOT NULL DEFAULT '[]',
                    boundaries TEXT NOT NULL DEFAULT '[]',
                    adaptation_mode TEXT NOT NULL DEFAULT 'light_auto',
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (household_id, subject_id)
                );

                CREATE TABLE IF NOT EXISTS persona_pending_changes (
                    id TEXT PRIMARY KEY,
                    household_id TEXT NOT NULL,
                    subject_id TEXT NOT NULL,
                    diff_json TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS usage_logs (
                    id TEXT PRIMARY KEY,
                    household_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    completion_tokens INTEGER NOT NULL,
                    memory_tokens INTEGER NOT NULL,
                    total_tokens INTEGER NOT NULL,
                    context_limit INTEGER NOT NULL,
                    compression_level TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_usage_by_session
                    ON usage_logs(session_id, created_at);

                CREATE TABLE IF NOT EXISTS deletion_audit (
                    id TEXT PRIMARY KEY,
                    memory_id TEXT NOT NULL,
                    household_id TEXT NOT NULL,
                    subject_id TEXT NOT NULL,
                    requested_by TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    requested_at TEXT NOT NULL,
                    completed_at TEXT,
                    status TEXT NOT NULL,
                    details TEXT NOT NULL DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS oauth_states (
                    state TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    household_id TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS oauth_credentials (
                    user_id TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    auth_mode TEXT NOT NULL,
                    access_token TEXT,
                    refresh_token TEXT,
                    api_key TEXT,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (user_id, provider)
                );

                CREATE TABLE IF NOT EXISTS scheduler_state (
                    cycle TEXT PRIMARY KEY,
                    last_run_at TEXT,
                    next_run_at TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_users_by_user_id
                    ON users(user_id);
                """
            )
            self._migrate_users_table_if_needed()

    def _migrate_users_table_if_needed(self) -> None:
        rows = self._conn.execute("PRAGMA table_info(users)").fetchall()
        pk_columns = sorted(
            ((int(row["pk"]), str(row["name"])) for row in rows if int(row["pk"]) > 0),
            key=lambda item: item[0],
        )
        if [name for _, name in pk_columns] == ["household_id", "user_id"]:
            return

        self._conn.executescript(
            """
            ALTER TABLE users RENAME TO users_legacy;

            CREATE TABLE users (
                household_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'member',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (household_id, user_id)
            );

            INSERT INTO users(household_id, user_id, role, created_at, updated_at)
            SELECT household_id, user_id, role, created_at, updated_at
            FROM users_legacy;

            DROP TABLE users_legacy;

            CREATE INDEX IF NOT EXISTS idx_users_by_user_id
                ON users(user_id);
            """
        )

    def ensure_user(self, household_id: str, user_id: str, role: str = "member") -> None:
        with self._lock, self._conn:
            now = utc_now()
            row = self._conn.execute(
                "SELECT role FROM users WHERE household_id = ? AND user_id = ?",
                (household_id, user_id),
            ).fetchone()
            if row:
                self._conn.execute(
                    "UPDATE users SET updated_at = ? WHERE household_id = ? AND user_id = ?",
                    (now, household_id, user_id),
                )
                return
            self._conn.execute(
                """
                INSERT INTO users(user_id, household_id, role, created_at, updated_at)
                VALUES(?, ?, ?, ?, ?)
                """,
                (user_id, household_id, role, now, now),
            )

    def household_user_count(self, household_id: str) -> int:
        row = self._conn.execute(
            "SELECT COUNT(1) AS n FROM users WHERE household_id = ?",
            (household_id,),
        ).fetchone()
        return int(row["n"]) if row else 0

    def list_households(self) -> list[str]:
        rows = self._conn.execute(
            "SELECT DISTINCT household_id FROM users ORDER BY household_id",
        ).fetchall()
        return [str(row["household_id"]) for row in rows]

    def get_user_role(self, household_id: str, user_id: str) -> str:
        row = self._conn.execute(
            "SELECT role FROM users WHERE household_id = ? AND user_id = ?",
            (household_id, user_id),
        ).fetchone()
        return row["role"] if row else "member"

    def get_user_model(self, user_id: str) -> str | None:
        row = self._conn.execute(
            "SELECT model FROM user_settings WHERE user_id = ?",
            (user_id,),
        ).fetchone()
        if not row:
            return None
        value = str(row["model"]).strip()
        return value or None

    def set_user_model(self, user_id: str, model: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO user_settings(user_id, model, updated_at)
                VALUES(?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    model = excluded.model,
                    updated_at = excluded.updated_at
                """,
                (user_id, model, utc_now()),
            )

    def set_user_role(self, household_id: str, user_id: str, role: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE users SET role = ?, updated_at = ? WHERE household_id = ? AND user_id = ?",
                (role, utc_now(), household_id, user_id),
            )

    def create_session(self, household_id: str, user_id: str, title: str = "") -> SessionState:
        session_id = str(uuid.uuid4())
        with self._lock, self._conn:
            now = utc_now()
            self._conn.execute(
                """
                INSERT INTO sessions(session_id, household_id, user_id, title, history_json, created_at, updated_at)
                VALUES(?, ?, ?, ?, '[]', ?, ?)
                """,
                (session_id, household_id, user_id, title, now, now),
            )
        return SessionState(session_id=session_id, household_id=household_id, user_id=user_id, history=[])

    def get_session(self, session_id: str) -> SessionState | None:
        row = self._conn.execute(
            "SELECT * FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        if not row:
            return None
        return SessionState(
            session_id=row["session_id"],
            household_id=row["household_id"],
            user_id=row["user_id"],
            history=_from_json(row["history_json"], []),
        )

    def get_or_create_session(
        self,
        household_id: str,
        user_id: str,
        session_id: str | None = None,
    ) -> SessionState:
        if session_id:
            session = self.get_session(session_id)
            if session and session.household_id == household_id and session.user_id == user_id:
                return session
        return self.create_session(household_id=household_id, user_id=user_id)

    def set_session_history(self, session_id: str, history: list[dict[str, str]]) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE sessions SET history_json = ?, updated_at = ? WHERE session_id = ?",
                (_to_json(history), utc_now(), session_id),
            )

    def append_session_message(self, session_id: str, role: str, content: str) -> list[dict[str, str]]:
        state = self.get_session(session_id)
        if not state:
            raise ValueError(f"session_id {session_id} not found")
        history = state.history
        history.append({"role": role, "content": content})
        self.set_session_history(session_id, history)
        return history

    def clear_session_history(self, session_id: str) -> None:
        self.set_session_history(session_id, [])

    def list_sessions(
        self,
        household_id: str,
        user_id: str | None = None,
        limit: int = 200,
    ) -> list[SessionState]:
        if user_id:
            rows = self._conn.execute(
                """
                SELECT * FROM sessions
                WHERE household_id = ? AND user_id = ?
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (household_id, user_id, limit),
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT * FROM sessions
                WHERE household_id = ?
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (household_id, limit),
            ).fetchall()
        return [
            SessionState(
                session_id=row["session_id"],
                household_id=row["household_id"],
                user_id=row["user_id"],
                history=_from_json(row["history_json"], []),
            )
            for row in rows
        ]

    def _ensure_global_threshold(self, household_id: str) -> None:
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT household_id FROM global_thresholds WHERE household_id = ?",
                (household_id,),
            ).fetchone()
            if row:
                return
            self._conn.execute(
                """
                INSERT INTO global_thresholds(
                    household_id, soft, medium, hard, emergency, context_window, updated_at
                ) VALUES(?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    household_id,
                    self._settings.threshold_soft,
                    self._settings.threshold_medium,
                    self._settings.threshold_hard,
                    self._settings.threshold_emergency,
                    self._settings.context_window,
                    utc_now(),
                ),
            )

    def get_thresholds(self, household_id: str, session_id: str | None = None) -> dict[str, float | int]:
        self._ensure_global_threshold(household_id)
        global_row = self._conn.execute(
            "SELECT * FROM global_thresholds WHERE household_id = ?",
            (household_id,),
        ).fetchone()
        assert global_row is not None
        result: dict[str, float | int] = {
            "soft": global_row["soft"],
            "medium": global_row["medium"],
            "hard": global_row["hard"],
            "emergency": global_row["emergency"],
            "context_window": global_row["context_window"],
        }
        if not session_id:
            return result
        session_row = self._conn.execute(
            "SELECT * FROM session_thresholds WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        if not session_row:
            return result
        for key in ("soft", "medium", "hard", "emergency"):
            if session_row[key] is not None:
                result[key] = session_row[key]
        return result

    def update_thresholds(
        self,
        household_id: str,
        scope: str,
        soft: float | None,
        medium: float | None,
        hard: float | None,
        emergency: float | None,
        session_id: str | None = None,
    ) -> None:
        if scope == "global":
            self._ensure_global_threshold(household_id)
            with self._lock, self._conn:
                current = self.get_thresholds(household_id)
                self._conn.execute(
                    """
                    UPDATE global_thresholds
                    SET soft = ?, medium = ?, hard = ?, emergency = ?, updated_at = ?
                    WHERE household_id = ?
                    """,
                    (
                        soft if soft is not None else current["soft"],
                        medium if medium is not None else current["medium"],
                        hard if hard is not None else current["hard"],
                        emergency if emergency is not None else current["emergency"],
                        utc_now(),
                        household_id,
                    ),
                )
            return
        if not session_id:
            raise ValueError("session_id is required for session scope thresholds")
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT session_id FROM session_thresholds WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if not row:
                self._conn.execute(
                    """
                    INSERT INTO session_thresholds(session_id, soft, medium, hard, emergency, updated_at)
                    VALUES(?, ?, ?, ?, ?, ?)
                    """,
                    (session_id, soft, medium, hard, emergency, utc_now()),
                )
            else:
                self._conn.execute(
                    """
                    UPDATE session_thresholds
                    SET soft = COALESCE(?, soft),
                        medium = COALESCE(?, medium),
                        hard = COALESCE(?, hard),
                        emergency = COALESCE(?, emergency),
                        updated_at = ?
                    WHERE session_id = ?
                    """,
                    (soft, medium, hard, emergency, utc_now(), session_id),
                )

    def insert_memory_node(self, payload: dict[str, Any]) -> str:
        memory_id = payload.get("id") or str(uuid.uuid4())
        now = utc_now()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO memory_nodes(
                    id, household_id, subject_id, type, modality, content, summary, source_refs,
                    importance, confidence, strength, novelty, emotional_weight, decay_lambda,
                    retention_class, visibility, status, tokens, retrieval_count, created_at, last_access_at
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                """,
                (
                    memory_id,
                    payload["household_id"],
                    payload["subject_id"],
                    payload["type"],
                    payload["modality"],
                    payload["content"],
                    payload.get("summary", ""),
                    _to_json(payload.get("source_refs", [])),
                    payload["importance"],
                    payload["confidence"],
                    payload["strength"],
                    payload.get("novelty", 0.5),
                    payload.get("emotional_weight", 0.0),
                    payload.get("decay_lambda", 0.02),
                    payload.get("retention_class", "medium"),
                    payload.get("visibility", "private"),
                    payload.get("status", "active"),
                    payload.get("tokens", 0),
                    payload.get("created_at", now),
                    payload.get("last_access_at", now),
                ),
            )
        return memory_id

    def list_memory_nodes(
        self,
        household_id: str,
        subject_id: str | None = None,
        include_suppressed: bool = False,
        limit: int = 300,
    ) -> list[dict[str, Any]]:
        status_clause = "" if include_suppressed else "AND status = 'active'"
        if subject_id:
            query = (
                "SELECT * FROM memory_nodes WHERE household_id = ? AND subject_id = ? "
                f"{status_clause} ORDER BY created_at DESC LIMIT ?"
            )
            params = (household_id, subject_id, limit)
        else:
            query = (
                "SELECT * FROM memory_nodes WHERE household_id = ? "
                f"{status_clause} ORDER BY created_at DESC LIMIT ?"
            )
            params = (household_id, limit)
        rows = self._conn.execute(query, params).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            payload = dict(row)
            payload["source_refs"] = _from_json(payload.get("source_refs"), [])
            out.append(payload)
        return out

    def get_memory_node(self, memory_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM memory_nodes WHERE id = ?",
            (memory_id,),
        ).fetchone()
        if not row:
            return None
        payload = dict(row)
        payload["source_refs"] = _from_json(payload.get("source_refs"), [])
        return payload

    def touch_memory(self, memory_id: str, strength_delta: float = 0.0) -> None:
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT strength, retrieval_count FROM memory_nodes WHERE id = ?",
                (memory_id,),
            ).fetchone()
            if not row:
                return
            next_strength = min(1.0, max(0.0, row["strength"] + strength_delta))
            self._conn.execute(
                """
                UPDATE memory_nodes
                SET strength = ?, retrieval_count = ?, last_access_at = ?
                WHERE id = ?
                """,
                (next_strength, row["retrieval_count"] + 1, utc_now(), memory_id),
            )

    def set_memory_status(self, memory_id: str, status: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE memory_nodes SET status = ?, last_access_at = ? WHERE id = ?",
                (status, utc_now(), memory_id),
            )

    def set_memory_strength(self, memory_id: str, strength: float) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE memory_nodes SET strength = ?, last_access_at = ? WHERE id = ?",
                (max(0.0, min(1.0, strength)), utc_now(), memory_id),
            )

    def delete_memory_hard(
        self,
        memory_id: str,
        household_id: str,
        subject_id: str,
        requested_by: str,
        reason: str,
    ) -> bool:
        audit_id = str(uuid.uuid4())
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO deletion_audit(
                    id, memory_id, household_id, subject_id, requested_by, reason,
                    requested_at, status, details
                ) VALUES(?, ?, ?, ?, ?, ?, ?, 'pending', '')
                """,
                (audit_id, memory_id, household_id, subject_id, requested_by, reason, utc_now()),
            )
            row = self._conn.execute(
                "SELECT id FROM memory_nodes WHERE id = ? AND household_id = ? AND subject_id = ?",
                (memory_id, household_id, subject_id),
            ).fetchone()
            if not row:
                self._conn.execute(
                    """
                    UPDATE deletion_audit
                    SET completed_at = ?, status = 'not_found', details = 'memory_id not found'
                    WHERE id = ?
                    """,
                    (utc_now(), audit_id),
                )
                return False
            self._conn.execute(
                "DELETE FROM memory_nodes WHERE id = ? AND household_id = ? AND subject_id = ?",
                (memory_id, household_id, subject_id),
            )
            self._conn.execute(
                """
                UPDATE deletion_audit
                SET completed_at = ?, status = 'completed', details = 'hard_delete_done'
                WHERE id = ?
                """,
                (utc_now(), audit_id),
            )
        return True

    def save_compression_artifact(
        self,
        household_id: str,
        subject_id: str,
        cycle: str,
        summary: str,
        source_ids: list[str],
    ) -> str:
        artifact_id = str(uuid.uuid4())
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO compression_artifacts(id, household_id, subject_id, cycle, summary, source_ids, created_at)
                VALUES(?, ?, ?, ?, ?, ?, ?)
                """,
                (artifact_id, household_id, subject_id, cycle, summary, _to_json(source_ids), utc_now()),
            )
        return artifact_id

    def list_compression_artifacts(
        self,
        household_id: str,
        subject_id: str,
        cycle: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        if cycle:
            rows = self._conn.execute(
                """
                SELECT * FROM compression_artifacts
                WHERE household_id = ? AND subject_id = ? AND cycle = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (household_id, subject_id, cycle, limit),
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT * FROM compression_artifacts
                WHERE household_id = ? AND subject_id = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (household_id, subject_id, limit),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            payload = dict(row)
            payload["source_ids"] = _from_json(payload.get("source_ids"), [])
            out.append(payload)
        return out

    def get_persona_profile(self, household_id: str, subject_id: str) -> dict[str, Any]:
        row = self._conn.execute(
            """
            SELECT * FROM persona_profiles
            WHERE household_id = ? AND subject_id = ?
            """,
            (household_id, subject_id),
        ).fetchone()
        if not row:
            return {
                "household_id": household_id,
                "subject_id": subject_id,
                "core_traits": [],
                "speaking_style": "",
                "catchphrases": [],
                "taboo": [],
                "boundaries": [],
                "adaptation_mode": "light_auto",
            }
        payload = dict(row)
        for key in ("core_traits", "catchphrases", "taboo", "boundaries"):
            payload[key] = _from_json(payload.get(key), [])
        return payload

    def upsert_persona_profile(self, profile: dict[str, Any]) -> None:
        with self._lock, self._conn:
            now = utc_now()
            self._conn.execute(
                """
                INSERT INTO persona_profiles(
                    household_id, subject_id, core_traits, speaking_style,
                    catchphrases, taboo, boundaries, adaptation_mode, updated_at
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(household_id, subject_id) DO UPDATE SET
                    core_traits = excluded.core_traits,
                    speaking_style = excluded.speaking_style,
                    catchphrases = excluded.catchphrases,
                    taboo = excluded.taboo,
                    boundaries = excluded.boundaries,
                    adaptation_mode = excluded.adaptation_mode,
                    updated_at = excluded.updated_at
                """,
                (
                    profile["household_id"],
                    profile["subject_id"],
                    _to_json(profile.get("core_traits", [])),
                    profile.get("speaking_style", ""),
                    _to_json(profile.get("catchphrases", [])),
                    _to_json(profile.get("taboo", [])),
                    _to_json(profile.get("boundaries", [])),
                    profile.get("adaptation_mode", "light_auto"),
                    now,
                ),
            )

    def add_pending_persona_change(
        self,
        household_id: str,
        subject_id: str,
        diff: dict[str, Any],
        reason: str,
    ) -> str:
        change_id = str(uuid.uuid4())
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO persona_pending_changes(id, household_id, subject_id, diff_json, reason, status, created_at)
                VALUES(?, ?, ?, ?, ?, 'pending', ?)
                """,
                (change_id, household_id, subject_id, _to_json(diff), reason, utc_now()),
            )
        return change_id

    def list_pending_persona_changes(self, household_id: str, subject_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            """
            SELECT * FROM persona_pending_changes
            WHERE household_id = ? AND subject_id = ? AND status = 'pending'
            ORDER BY created_at DESC
            """,
            (household_id, subject_id),
        ).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            payload = dict(row)
            payload["diff_json"] = _from_json(payload.get("diff_json"), {})
            out.append(payload)
        return out

    def resolve_pending_persona_change(self, change_id: str, status: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE persona_pending_changes SET status = ? WHERE id = ?",
                (status, change_id),
            )

    def log_usage(
        self,
        household_id: str,
        user_id: str,
        session_id: str,
        prompt_tokens: int,
        completion_tokens: int,
        memory_tokens: int,
        total_tokens: int,
        context_limit: int,
        compression_level: str,
    ) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO usage_logs(
                    id, household_id, user_id, session_id, prompt_tokens, completion_tokens, memory_tokens,
                    total_tokens, context_limit, compression_level, created_at
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(uuid.uuid4()),
                    household_id,
                    user_id,
                    session_id,
                    prompt_tokens,
                    completion_tokens,
                    memory_tokens,
                    total_tokens,
                    context_limit,
                    compression_level,
                    utc_now(),
                ),
            )

    def latest_usage(self, session_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            """
            SELECT * FROM usage_logs
            WHERE session_id = ?
            ORDER BY created_at DESC
            LIMIT 1
            """,
            (session_id,),
        ).fetchone()
        return dict(row) if row else None

    def create_oauth_state(self, user_id: str, household_id: str, provider: str = "openai") -> str:
        state = str(uuid.uuid4())
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO oauth_states(state, user_id, household_id, provider, created_at)
                VALUES(?, ?, ?, ?, ?)
                """,
                (state, user_id, household_id, provider, utc_now()),
            )
        return state

    def consume_oauth_state(self, state: str) -> dict[str, str] | None:
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT * FROM oauth_states WHERE state = ?",
                (state,),
            ).fetchone()
            if not row:
                return None
            self._conn.execute("DELETE FROM oauth_states WHERE state = ?", (state,))
        return {
            "user_id": row["user_id"],
            "household_id": row["household_id"],
            "provider": row["provider"],
        }

    def save_oauth_credential(
        self,
        user_id: str,
        provider: str,
        auth_mode: str,
        access_token: str | None = None,
        refresh_token: str | None = None,
        api_key: str | None = None,
    ) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO oauth_credentials(
                    user_id, provider, auth_mode, access_token, refresh_token, api_key, updated_at
                ) VALUES(?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id, provider) DO UPDATE SET
                    auth_mode = excluded.auth_mode,
                    access_token = excluded.access_token,
                    refresh_token = excluded.refresh_token,
                    api_key = excluded.api_key,
                    updated_at = excluded.updated_at
                """,
                (
                    user_id,
                    provider,
                    auth_mode,
                    access_token,
                    refresh_token,
                    api_key,
                    utc_now(),
                ),
            )

    def get_oauth_credential(self, user_id: str, provider: str = "openai") -> dict[str, Any] | None:
        row = self._conn.execute(
            """
            SELECT * FROM oauth_credentials
            WHERE user_id = ? AND provider = ?
            """,
            (user_id, provider),
        ).fetchone()
        return dict(row) if row else None

    def get_scheduler_state(self, cycle: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM scheduler_state WHERE cycle = ?",
            (cycle,),
        ).fetchone()
        return dict(row) if row else None

    def set_scheduler_state(self, cycle: str, last_run_at: str | None, next_run_at: str | None) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO scheduler_state(cycle, last_run_at, next_run_at)
                VALUES(?, ?, ?)
                ON CONFLICT(cycle) DO UPDATE SET
                    last_run_at = excluded.last_run_at,
                    next_run_at = excluded.next_run_at
                """,
                (cycle, last_run_at, next_run_at),
            )

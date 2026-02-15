import sqlite3
import tempfile
import unittest
from pathlib import Path

from app.compression import CompressionService
from app.config import Settings
from app.memory_engine import MemoryEngine
from app.store import SQLiteStore


def build_settings(db_path: Path) -> Settings:
    return Settings(
        db_path=db_path,
        telegram_bot_token=None,
        llm_provider="openai_api",
        codex_bin="codex",
        codex_workdir=db_path.parent,
        codex_reasoning_effort="high",
        codex_timeout_seconds=30,
        openai_api_key=None,
        openai_oauth_authorize_url="https://auth.openai.com/authorize",
        openai_oauth_token_url=None,
        openai_oauth_client_id=None,
        openai_oauth_client_secret=None,
        openai_oauth_redirect_uri=None,
        default_model="gpt-5-codex",
        context_window=128000,
        output_reserve_ratio=0.15,
        min_output_reserve=1024,
        threshold_soft=0.35,
        threshold_medium=0.55,
        threshold_hard=0.75,
        threshold_emergency=0.85,
    )


class StoreSecurityFixesTest(unittest.TestCase):
    def test_ensure_user_scopes_membership_per_household(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SQLiteStore(build_settings(Path(tmp) / "test.db"))
            store.ensure_user("hh-1", "u-1", role="admin")
            store.ensure_user("hh-2", "u-1", role="member")

            self.assertEqual(store.household_user_count("hh-1"), 1)
            self.assertEqual(store.household_user_count("hh-2"), 1)
            self.assertEqual(store.get_user_role("hh-1", "u-1"), "admin")
            self.assertEqual(store.get_user_role("hh-2", "u-1"), "member")

    def test_migrate_legacy_users_table(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy.db"
            now = "2026-01-01T00:00:00+00:00"
            conn = sqlite3.connect(str(db_path))
            conn.execute(
                """
                CREATE TABLE users (
                    user_id TEXT PRIMARY KEY,
                    household_id TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'member',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "INSERT INTO users(user_id, household_id, role, created_at, updated_at) VALUES(?, ?, ?, ?, ?)",
                ("u-1", "hh-old", "admin", now, now),
            )
            conn.commit()
            conn.close()

            store = SQLiteStore(build_settings(db_path))
            store.ensure_user("hh-new", "u-1", role="member")

            self.assertEqual(store.household_user_count("hh-old"), 1)
            self.assertEqual(store.household_user_count("hh-new"), 1)
            self.assertEqual(store.get_user_role("hh-old", "u-1"), "admin")
            self.assertEqual(store.get_user_role("hh-new", "u-1"), "member")

    def test_get_or_create_session_rejects_foreign_session(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SQLiteStore(build_settings(Path(tmp) / "test.db"))
            store.ensure_user("hh-1", "u-1")
            store.ensure_user("hh-1", "u-2")

            owner_session = store.create_session(household_id="hh-1", user_id="u-1")
            other_session = store.get_or_create_session(
                household_id="hh-1",
                user_id="u-2",
                session_id=owner_session.session_id,
            )

            self.assertNotEqual(other_session.session_id, owner_session.session_id)
            self.assertEqual(other_session.user_id, "u-2")
            self.assertEqual(other_session.household_id, "hh-1")

    def test_delete_memory_hard_requires_subject_ownership(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SQLiteStore(build_settings(Path(tmp) / "test.db"))
            memory_id = store.insert_memory_node(
                {
                    "household_id": "hh-1",
                    "subject_id": "u-owner",
                    "type": "fact",
                    "modality": "text",
                    "content": "I prefer tea",
                    "summary": "prefers tea",
                    "source_refs": [],
                    "importance": 0.9,
                    "confidence": 0.8,
                    "strength": 0.7,
                }
            )

            deleted = store.delete_memory_hard(
                memory_id=memory_id,
                household_id="hh-1",
                subject_id="u-attacker",
                requested_by="u-attacker",
                reason="not mine",
            )

            self.assertFalse(deleted)
            self.assertIsNotNone(store.get_memory_node(memory_id))

    def test_household_grouping_deduplicates_subjects(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SQLiteStore(build_settings(Path(tmp) / "test.db"))
            memory_engine = MemoryEngine(store)
            compression = CompressionService(store, memory_engine)

            store.ensure_user("hh-1", "u-1")
            store.create_session(household_id="hh-1", user_id="u-1")
            store.create_session(household_id="hh-1", user_id="u-1")
            memory_id = store.insert_memory_node(
                {
                    "household_id": "hh-1",
                    "subject_id": "u-1",
                    "type": "fact",
                    "modality": "text",
                    "content": "Remember I like jazz",
                    "summary": "likes jazz",
                    "source_refs": [],
                    "importance": 0.9,
                    "confidence": 0.9,
                    "strength": 0.8,
                }
            )

            compression.compress_cycle(household_id="hh-1", cycle="daily", user_id=None)
            artifacts = store.list_compression_artifacts(
                household_id="hh-1",
                subject_id="u-1",
                cycle="daily",
                limit=1,
            )

            self.assertEqual(len(artifacts), 1)
            source_ids = artifacts[0]["source_ids"]
            self.assertEqual(source_ids, [memory_id])


if __name__ == "__main__":
    unittest.main()

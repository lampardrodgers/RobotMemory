import tempfile
import unittest
from pathlib import Path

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


class MemoryEngineTest(unittest.TestCase):
    def test_ingest_and_recall(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SQLiteStore(build_settings(Path(tmp) / "test.db"))
            engine = MemoryEngine(store)
            store.ensure_user("hh-1", "u-1")

            low = engine.ingest_text("hh-1", "u-1", "hello there")
            self.assertEqual(low, [])

            high = engine.ingest_text(
                "hh-1",
                "u-1",
                "Remember this: I like jazz music and I prefer concise replies.",
            )
            self.assertGreaterEqual(len(high), 1)

            packet = engine.recall(
                household_id="hh-1",
                user_id="u-1",
                query="what music do i like",
                session_history=[],
                persona_prompt="persona",
                memory_budget_tokens=1000,
            )
            joined = " ".join(item["text"] for item in packet.items)
            self.assertIn("jazz", joined.lower())


if __name__ == "__main__":
    unittest.main()

import tempfile
import unittest
from pathlib import Path

from app.agent_service import AgentService
from app.codex_auth import CodexAuthService
from app.compression import CompressionService
from app.config import Settings
from app.llm import LLMAdapter
from app.memory_engine import MemoryEngine
from app.oauth_service import OAuthService
from app.persona import PersonaService
from app.store import SQLiteStore
from app.telegram_service import TelegramService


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
        openai_oauth_client_id="client-id",
        openai_oauth_client_secret="client-secret",
        openai_oauth_redirect_uri="https://example.com/callback",
        default_model="gpt-5-codex",
        context_window=128000,
        output_reserve_ratio=0.15,
        min_output_reserve=1024,
        threshold_soft=0.35,
        threshold_medium=0.55,
        threshold_hard=0.75,
        threshold_emergency=0.85,
    )


class TelegramCommandsTest(unittest.TestCase):
    def test_newchat_and_usage_tail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = build_settings(Path(tmp) / "test.db")
            store = SQLiteStore(settings)
            memory = MemoryEngine(store)
            persona = PersonaService(store)
            compression = CompressionService(store, memory)
            llm = LLMAdapter(settings)
            agent = AgentService(settings, store, memory, persona, compression, llm)
            codex_auth = CodexAuthService(settings)
            oauth = OAuthService(settings, store)
            telegram = TelegramService(settings, store, agent, persona, codex_auth, oauth)

            newchat = telegram.handle_update(
                {
                    "message": {
                        "chat": {"id": 100},
                        "from": {"id": 42},
                        "text": "/newchat",
                    }
                }
            )
            self.assertTrue(newchat["handled"])
            self.assertIn("new session created", newchat["text"])

            response = telegram.handle_update(
                {
                    "message": {
                        "chat": {"id": 100},
                        "from": {"id": 42},
                        "text": "Remember that I like green tea.",
                    }
                }
            )
            self.assertTrue(response["handled"])
            self.assertIn("TOKENS in", response["text"])

    def test_threshold_set_global_as_admin(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = build_settings(Path(tmp) / "test.db")
            store = SQLiteStore(settings)
            memory = MemoryEngine(store)
            persona = PersonaService(store)
            compression = CompressionService(store, memory)
            llm = LLMAdapter(settings)
            agent = AgentService(settings, store, memory, persona, compression, llm)
            codex_auth = CodexAuthService(settings)
            oauth = OAuthService(settings, store)
            telegram = TelegramService(settings, store, agent, persona, codex_auth, oauth)

            telegram.handle_update(
                {
                    "message": {
                        "chat": {"id": 101},
                        "from": {"id": 1},
                        "text": "/newchat",
                    }
                }
            )
            updated = telegram.handle_update(
                {
                    "message": {
                        "chat": {"id": 101},
                        "from": {"id": 1},
                        "text": "/threshold set soft 0.4 global",
                    }
                }
            )
            self.assertIn("threshold updated", updated["text"])

    def test_threshold_set_rejects_non_numeric_value(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = build_settings(Path(tmp) / "test.db")
            store = SQLiteStore(settings)
            memory = MemoryEngine(store)
            persona = PersonaService(store)
            compression = CompressionService(store, memory)
            llm = LLMAdapter(settings)
            agent = AgentService(settings, store, memory, persona, compression, llm)
            codex_auth = CodexAuthService(settings)
            oauth = OAuthService(settings, store)
            telegram = TelegramService(settings, store, agent, persona, codex_auth, oauth)

            updated = telegram.handle_update(
                {
                    "message": {
                        "chat": {"id": 101},
                        "from": {"id": 1},
                        "text": "/threshold set soft abc global",
                    }
                }
            )
            self.assertIn("value must be a number", updated["text"])

    def test_memory_list_and_forget(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = build_settings(Path(tmp) / "test.db")
            store = SQLiteStore(settings)
            memory = MemoryEngine(store)
            persona = PersonaService(store)
            compression = CompressionService(store, memory)
            llm = LLMAdapter(settings)
            agent = AgentService(settings, store, memory, persona, compression, llm)
            codex_auth = CodexAuthService(settings)
            oauth = OAuthService(settings, store)
            telegram = TelegramService(settings, store, agent, persona, codex_auth, oauth)

            telegram.handle_update(
                {
                    "message": {
                        "chat": {"id": 102},
                        "from": {"id": 7},
                        "text": "/newchat",
                    }
                }
            )
            telegram.handle_update(
                {
                    "message": {
                        "chat": {"id": 102},
                        "from": {"id": 7},
                        "text": "Remember that I prefer black coffee in the morning.",
                    }
                }
            )
            listed = telegram.handle_update(
                {
                    "message": {
                        "chat": {"id": 102},
                        "from": {"id": 7},
                        "text": "/memory list 5",
                    }
                }
            )
            self.assertIn("memory nodes", listed["text"])
            first_line = listed["text"].splitlines()[1]
            memory_id = first_line.split(" | ", 1)[0]

            reinforced = telegram.handle_update(
                {
                    "message": {
                        "chat": {"id": 102},
                        "from": {"id": 7},
                        "text": f"/memory reinforce {memory_id} 1.2",
                    }
                }
            )
            self.assertIn("reinforced", reinforced["text"])

            deleted = telegram.handle_update(
                {
                    "message": {
                        "chat": {"id": 102},
                        "from": {"id": 7},
                        "text": f"/memory forget {memory_id}",
                    }
                }
            )
            self.assertIn("memory deleted", deleted["text"])

    def test_codex_commands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = build_settings(Path(tmp) / "test.db")
            store = SQLiteStore(settings)
            memory = MemoryEngine(store)
            persona = PersonaService(store)
            compression = CompressionService(store, memory)
            llm = LLMAdapter(settings)
            agent = AgentService(settings, store, memory, persona, compression, llm)
            codex_auth = CodexAuthService(settings)
            codex_auth.login_status = lambda: type("S", (), {"logged_in": True, "message": "Logged in using ChatGPT"})()  # type: ignore[method-assign]
            codex_auth.login_instructions = lambda: "run codex login --device-auth"  # type: ignore[method-assign]
            oauth = OAuthService(settings, store)
            telegram = TelegramService(settings, store, agent, persona, codex_auth, oauth)

            status = telegram.handle_update(
                {
                    "message": {
                        "chat": {"id": 103},
                        "from": {"id": 8},
                        "text": "/codex status",
                    }
                }
            )
            self.assertIn("logged_in", status["text"])

            login = telegram.handle_update(
                {
                    "message": {
                        "chat": {"id": 103},
                        "from": {"id": 8},
                        "text": "/codex login",
                    }
                }
            )
            self.assertIn("codex login", login["text"])


if __name__ == "__main__":
    unittest.main()

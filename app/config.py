from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class Settings:
    db_path: Path
    telegram_bot_token: str | None
    llm_provider: str
    codex_bin: str
    codex_workdir: Path
    codex_reasoning_effort: str
    codex_timeout_seconds: int
    openai_api_key: str | None
    openai_oauth_authorize_url: str
    openai_oauth_token_url: str | None
    openai_oauth_client_id: str | None
    openai_oauth_client_secret: str | None
    openai_oauth_redirect_uri: str | None
    default_model: str
    context_window: int
    output_reserve_ratio: float
    min_output_reserve: int
    threshold_soft: float
    threshold_medium: float
    threshold_hard: float
    threshold_emergency: float


def load_settings() -> Settings:
    data_dir = Path(os.getenv("MEMORY_DATA_DIR", "./data")).resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    return Settings(
        db_path=Path(os.getenv("MEMORY_DB_PATH", str(data_dir / "memory.db"))).resolve(),
        telegram_bot_token=os.getenv("TELEGRAM_BOT_TOKEN"),
        llm_provider=os.getenv("LLM_PROVIDER", "codex_cli"),
        codex_bin=os.getenv("CODEX_BIN", "codex"),
        codex_workdir=Path(os.getenv("CODEX_WORKDIR", str(Path.cwd()))).resolve(),
        codex_reasoning_effort=os.getenv("CODEX_REASONING_EFFORT", "high"),
        codex_timeout_seconds=int(os.getenv("CODEX_TIMEOUT_SECONDS", "120")),
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        openai_oauth_authorize_url=os.getenv(
            "OPENAI_OAUTH_AUTHORIZE_URL",
            "https://auth.openai.com/authorize",
        ),
        openai_oauth_token_url=os.getenv("OPENAI_OAUTH_TOKEN_URL"),
        openai_oauth_client_id=os.getenv("OPENAI_OAUTH_CLIENT_ID"),
        openai_oauth_client_secret=os.getenv("OPENAI_OAUTH_CLIENT_SECRET"),
        openai_oauth_redirect_uri=os.getenv("OPENAI_OAUTH_REDIRECT_URI"),
        default_model=os.getenv("DEFAULT_MODEL", "gpt-5-codex"),
        context_window=int(os.getenv("MODEL_CONTEXT_WINDOW", "128000")),
        output_reserve_ratio=float(os.getenv("OUTPUT_RESERVE_RATIO", "0.15")),
        min_output_reserve=int(os.getenv("MIN_OUTPUT_RESERVE", "1024")),
        threshold_soft=float(os.getenv("THRESHOLD_SOFT", "0.35")),
        threshold_medium=float(os.getenv("THRESHOLD_MEDIUM", "0.55")),
        threshold_hard=float(os.getenv("THRESHOLD_HARD", "0.75")),
        threshold_emergency=float(os.getenv("THRESHOLD_EMERGENCY", "0.85")),
    )

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from dataclasses import dataclass
from typing import Any

from app.config import Settings
from app.token_policy import estimate_tokens


@dataclass(slots=True)
class LLMResult:
    text: str
    completion_tokens: int
    model: str
    provider: str


class LLMAdapter:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def generate(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        credential: dict[str, Any] | None = None,
    ) -> LLMResult:
        target_model = model or self._settings.default_model
        if self._settings.llm_provider == "codex_cli":
            try:
                return self._codex_generate(messages=messages, model=target_model)
            except Exception:
                # Continue to API key fallback when codex cli is unavailable.
                pass
        api_key = self._resolve_api_key(credential)
        if api_key:
            try:
                return self._openai_generate(messages, target_model, api_key)
            except Exception:
                # Service fallback keeps chatbot available even when provider call fails.
                pass
        text = self._fallback_response(messages)
        return LLMResult(
            text=text,
            completion_tokens=estimate_tokens(text),
            model=target_model,
            provider="fallback",
        )

    def _resolve_api_key(self, credential: dict[str, Any] | None) -> str | None:
        if credential:
            if credential.get("auth_mode") == "apikey" and credential.get("api_key"):
                return str(credential["api_key"])
            if credential.get("auth_mode") == "oauth" and credential.get("access_token"):
                return str(credential["access_token"])
        return self._settings.openai_api_key

    def _codex_generate(self, messages: list[dict[str, str]], model: str) -> LLMResult:
        prompt = self._render_prompt(messages)
        with tempfile.NamedTemporaryFile(prefix="codex-last-message-", suffix=".txt", delete=False) as tmp:
            output_path = Path(tmp.name)
        try:
            cmd = [
                self._settings.codex_bin,
                "exec",
                "--skip-git-repo-check",
                "-m",
                model,
                "-c",
                f'model_reasoning_effort="{self._settings.codex_reasoning_effort}"',
                "-o",
                str(output_path),
                "-",
            ]
            try:
                proc = subprocess.run(
                    cmd,
                    input=prompt,
                    capture_output=True,
                    text=True,
                    timeout=self._settings.codex_timeout_seconds,
                    cwd=str(self._settings.codex_workdir),
                )
            except FileNotFoundError as exc:
                raise RuntimeError(f"codex binary not found: {self._settings.codex_bin}") from exc
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError("codex exec timed out") from exc
            stdout = (proc.stdout or "").strip()
            stderr = (proc.stderr or "").strip()
            if proc.returncode != 0:
                tail = stderr[-600:] if stderr else stdout[-600:]
                raise RuntimeError(f"codex exec failed: {tail}")
            text = output_path.read_text(encoding="utf-8", errors="ignore").strip()
            if not text:
                raise RuntimeError("codex returned empty output")
            return LLMResult(
                text=text,
                completion_tokens=estimate_tokens(text),
                model=model,
                provider="codex_cli",
            )
        finally:
            output_path.unlink(missing_ok=True)

    def _openai_generate(self, messages: list[dict[str, str]], model: str, api_key: str) -> LLMResult:
        from openai import OpenAI  # type: ignore

        client = OpenAI(api_key=api_key)
        payload = []
        for message in messages:
            role = message.get("role", "user")
            text = message.get("content", "")
            payload.append(
                {
                    "role": role,
                    "content": [
                        {
                            "type": "input_text",
                            "text": text,
                        }
                    ],
                }
            )
        response = client.responses.create(
            model=model,
            input=payload,
        )
        text = getattr(response, "output_text", "") or ""
        if not text:
            text = "I could not produce an output from model response."
        usage = getattr(response, "usage", None)
        completion_tokens = 0
        if usage is not None:
            completion_tokens = int(getattr(usage, "output_tokens", 0) or 0)
        if completion_tokens <= 0:
            completion_tokens = estimate_tokens(text)
        return LLMResult(
            text=text,
            completion_tokens=completion_tokens,
            model=model,
            provider="openai",
        )

    def _render_prompt(self, messages: list[dict[str, str]]) -> str:
        chunks = []
        for message in messages:
            role = message.get("role", "user")
            content = message.get("content", "")
            chunks.append(f"[{role.upper()}]\n{content}")
        return "\n\n".join(chunks).strip()

    def _fallback_response(self, messages: list[dict[str, str]]) -> str:
        user_message = ""
        for message in reversed(messages):
            if message.get("role") == "user":
                user_message = message.get("content", "")
                break
        if not user_message:
            return "I am online. Ask me anything."
        return (
            "LLM provider is not configured, so this is fallback mode.\n"
            f"I received: {user_message[:300]}"
        )

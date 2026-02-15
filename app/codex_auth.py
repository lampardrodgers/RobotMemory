from __future__ import annotations

import subprocess
from dataclasses import dataclass

from app.config import Settings


@dataclass(slots=True)
class CodexLoginStatus:
    logged_in: bool
    message: str


class CodexAuthService:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def login_status(self) -> CodexLoginStatus:
        cmd = [self._settings.codex_bin, "login", "status"]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=15,
                cwd=str(self._settings.codex_workdir),
            )
        except FileNotFoundError:
            return CodexLoginStatus(
                logged_in=False,
                message=f"codex binary not found: {self._settings.codex_bin}",
            )
        except subprocess.TimeoutExpired:
            return CodexLoginStatus(
                logged_in=False,
                message="codex login status timed out",
            )

        output = (proc.stdout or "").strip()
        err = (proc.stderr or "").strip()
        merged = output if output else err
        if "Logged in using" in merged:
            return CodexLoginStatus(logged_in=True, message=merged)
        return CodexLoginStatus(logged_in=False, message=merged or "not logged in")

    def login_instructions(self) -> str:
        return (
            "Run these commands on the server terminal:\n"
            f"1) {self._settings.codex_bin} login --device-auth\n"
            f"2) {self._settings.codex_bin} login status\n"
            "After status is logged-in, this bot will call Codex model directly."
        )


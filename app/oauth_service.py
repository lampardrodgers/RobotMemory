from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from app.config import Settings
from app.store import SQLiteStore


@dataclass(slots=True)
class OAuthStart:
    state: str
    url: str


class OAuthService:
    def __init__(self, settings: Settings, store: SQLiteStore) -> None:
        self._settings = settings
        self._store = store

    def start_openai_oauth(self, household_id: str, user_id: str) -> OAuthStart:
        state = self._store.create_oauth_state(user_id=user_id, household_id=household_id, provider="openai")
        query = {
            "response_type": "code",
            "client_id": self._settings.openai_oauth_client_id or "",
            "redirect_uri": self._settings.openai_oauth_redirect_uri or "",
            "scope": "openid profile",
            "state": state,
        }
        url = f"{self._settings.openai_oauth_authorize_url}?{urlencode(query)}"
        return OAuthStart(state=state, url=url)

    def complete_openai_oauth(self, state: str, code: str) -> dict[str, str]:
        consumed = self._store.consume_oauth_state(state)
        if not consumed:
            raise ValueError("invalid_oauth_state")
        access_token = ""
        refresh_token = ""
        if (
            self._settings.openai_oauth_token_url
            and self._settings.openai_oauth_client_id
            and self._settings.openai_oauth_client_secret
            and self._settings.openai_oauth_redirect_uri
        ):
            payload = {
                "grant_type": "authorization_code",
                "client_id": self._settings.openai_oauth_client_id,
                "client_secret": self._settings.openai_oauth_client_secret,
                "code": code,
                "redirect_uri": self._settings.openai_oauth_redirect_uri,
            }
            body = urlencode(payload).encode("utf-8")
            request = Request(
                self._settings.openai_oauth_token_url,
                data=body,
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                method="POST",
            )
            with urlopen(request, timeout=8.0) as response:
                import json

                data = json.loads(response.read().decode("utf-8", errors="ignore"))
            access_token = str(data.get("access_token", ""))
            refresh_token = str(data.get("refresh_token", ""))
        else:
            access_token = code
        self._store.save_oauth_credential(
            user_id=consumed["user_id"],
            provider="openai",
            auth_mode="oauth",
            access_token=access_token,
            refresh_token=refresh_token,
            api_key=None,
        )
        return consumed

    def bind_api_key(self, user_id: str, api_key: str) -> None:
        self._store.save_oauth_credential(
            user_id=user_id,
            provider="openai",
            auth_mode="apikey",
            access_token=None,
            refresh_token=None,
            api_key=api_key.strip(),
        )

    def disconnect_openai(self, user_id: str) -> None:
        self._store.save_oauth_credential(
            user_id=user_id,
            provider="openai",
            auth_mode="none",
            access_token=None,
            refresh_token=None,
            api_key=None,
        )

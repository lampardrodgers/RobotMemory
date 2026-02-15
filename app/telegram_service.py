from __future__ import annotations

import shlex
from typing import Any

import json
from urllib.request import Request, urlopen

from app.agent_service import AgentService
from app.codex_auth import CodexAuthService
from app.config import Settings
from app.oauth_service import OAuthService
from app.persona import PersonaService, render_persona_prompt
from app.store import SQLiteStore


class TelegramService:
    def __init__(
        self,
        settings: Settings,
        store: SQLiteStore,
        agent: AgentService,
        persona_service: PersonaService,
        codex_auth_service: CodexAuthService,
        oauth_service: OAuthService,
    ) -> None:
        self._settings = settings
        self._store = store
        self._agent = agent
        self._persona_service = persona_service
        self._codex_auth_service = codex_auth_service
        self._oauth_service = oauth_service

    def handle_update(self, payload: dict[str, Any]) -> dict[str, Any]:
        message = payload.get("message") or payload.get("edited_message")
        if not isinstance(message, dict):
            return {"handled": False, "text": "ignored update"}
        chat = message.get("chat") or {}
        sender = message.get("from") or {}
        text = str(message.get("text") or "").strip()
        if not text:
            return {"handled": False, "text": "non-text message ignored"}

        chat_id = str(chat.get("id", ""))
        from_id = str(sender.get("id", ""))
        if not chat_id or not from_id:
            return {"handled": False, "text": "missing chat/user id"}
        household_id = f"tg-household-{chat_id}"
        user_id = f"tg-user-{from_id}"
        role = "admin" if self._store.household_user_count(household_id) == 0 else "member"
        self._store.ensure_user(household_id=household_id, user_id=user_id, role=role)
        session_id = self._current_session_id(household_id, user_id)

        if text.startswith("/"):
            response_text = self._handle_command(
                command_line=text,
                household_id=household_id,
                user_id=user_id,
                session_id=session_id,
            )
        else:
            model = self._store.get_user_model(user_id)
            result = self._agent.chat(
                household_id=household_id,
                user_id=user_id,
                message=text,
                session_id=session_id,
                model=model,
            )
            response_text = f"{result.reply}\n\n{self._agent.usage_tail(result.usage)}"

        sent = self._send_message(chat_id=chat_id, text=response_text)
        return {"handled": True, "text": response_text, "sent": sent}

    def _current_session_id(self, household_id: str, user_id: str) -> str | None:
        sessions = self._store.list_sessions(household_id=household_id, user_id=user_id, limit=1)
        if not sessions:
            return None
        return sessions[0].session_id

    def _handle_command(self, command_line: str, household_id: str, user_id: str, session_id: str | None) -> str:
        tokens = shlex.split(command_line)
        if not tokens:
            return "empty command"
        cmd = tokens[0].lower()

        if cmd == "/newchat":
            result = self._agent.new_chat(household_id=household_id, user_id=user_id, session_id=session_id)
            return f"new session created: {result['session_id']}"

        if cmd == "/usage":
            if not session_id:
                return "no active session"
            usage = self._store.latest_usage(session_id)
            if not usage:
                return "no usage data yet"
            return (
                f"TOKENS in {usage['prompt_tokens']} | out {usage['completion_tokens']} | "
                f"mem {usage['memory_tokens']} | total {usage['total_tokens']}/{usage['context_limit']} | "
                f"compress {usage['compression_level']}"
            )

        if cmd == "/threshold":
            if len(tokens) >= 2 and tokens[1] == "show":
                if not session_id:
                    return "no active session"
                threshold = self._store.get_thresholds(household_id=household_id, session_id=session_id)
                return (
                    "thresholds\n"
                    f"- soft: {threshold['soft']}\n"
                    f"- medium: {threshold['medium']}\n"
                    f"- hard: {threshold['hard']}\n"
                    f"- emergency: {threshold['emergency']}\n"
                    f"- context_window: {threshold['context_window']}"
                )
            if len(tokens) >= 5 and tokens[1] == "set":
                level = tokens[2]
                try:
                    value = float(tokens[3])
                except ValueError:
                    return "value must be a number"
                scope = tokens[4]
                if scope not in {"global", "chat"}:
                    return "scope must be global or chat"
                if scope == "global" and self._store.get_user_role(household_id, user_id) != "admin":
                    return "permission denied: only admin can change global thresholds"
                if scope == "chat" and not session_id:
                    return "no active session for chat-scope threshold"
                key_map = {"soft": "soft", "medium": "medium", "hard": "hard", "emergency": "emergency"}
                if level not in key_map:
                    return "level must be soft|medium|hard|emergency"
                kwargs = {"soft": None, "medium": None, "hard": None, "emergency": None}
                kwargs[key_map[level]] = value
                self._store.update_thresholds(
                    household_id=household_id,
                    scope="global" if scope == "global" else "session",
                    session_id=session_id,
                    soft=kwargs["soft"],
                    medium=kwargs["medium"],
                    hard=kwargs["hard"],
                    emergency=kwargs["emergency"],
                )
                return f"threshold updated: {level}={value} ({scope})"
            return "usage: /threshold show or /threshold set <soft|medium|hard|emergency> <value> <global|chat>"

        if cmd == "/compress":
            if len(tokens) >= 2 and tokens[1] == "policy":
                return (
                    "compression policy\n"
                    "- automatic thresholds: soft/medium/hard/emergency\n"
                    "- auto on new chat boundary\n"
                    "- scheduled cycles: daily/weekly/monthly/yearly\n"
                    "- manual: /compress now chat|user|household [soft|full]\n"
                    "- manual cycle: /compress run <daily|weekly|monthly|yearly> <user|household>"
                )
            if len(tokens) >= 3 and tokens[1] == "now":
                scope = tokens[2]
                mode = tokens[3] if len(tokens) >= 4 else "soft"
                if scope == "chat":
                    if not session_id:
                        return "no active session"
                    result = self._agent.compress(
                        household_id=household_id,
                        cycle="session",
                        session_id=session_id,
                        mode=mode,
                    )
                    return f"chat compressed: {result.get('compressed', 0)} messages"
                if scope == "user":
                    result = self._agent.compress(
                        household_id=household_id,
                        cycle="daily",
                        user_id=user_id,
                        mode=mode,
                    )
                    return f"user compression artifacts: {len(result.get('artifact_ids', []))}"
                if scope == "household":
                    if self._store.get_user_role(household_id, user_id) != "admin":
                        return "permission denied: only admin can run household compression"
                    result = self._agent.compress(
                        household_id=household_id,
                        cycle="daily",
                        user_id=None,
                        mode=mode,
                    )
                    return f"household compression artifacts: {len(result.get('artifact_ids', []))}"
                return "scope must be chat|user|household"
            if len(tokens) >= 4 and tokens[1] == "run":
                cycle = tokens[2]
                scope = tokens[3]
                if cycle not in {"daily", "weekly", "monthly", "yearly"}:
                    return "cycle must be daily|weekly|monthly|yearly"
                if scope == "user":
                    result = self._agent.compress(household_id=household_id, cycle=cycle, user_id=user_id)
                    return f"{cycle} user compression artifacts: {len(result.get('artifact_ids', []))}"
                if scope == "household":
                    if self._store.get_user_role(household_id, user_id) != "admin":
                        return "permission denied: only admin can run household compression"
                    result = self._agent.compress(household_id=household_id, cycle=cycle, user_id=None)
                    return f"{cycle} household compression artifacts: {len(result.get('artifact_ids', []))}"
                return "scope must be user|household"
            return "usage: /compress now <chat|user|household> [soft|full]"

        if cmd == "/codex":
            if len(tokens) >= 2 and tokens[1] == "status":
                status = self._codex_auth_service.login_status()
                prefix = "logged_in" if status.logged_in else "not_logged_in"
                return f"{prefix}: {status.message}"
            if len(tokens) >= 2 and tokens[1] == "login":
                return self._codex_auth_service.login_instructions()
            return "usage: /codex status | /codex login"

        if cmd == "/oauth":
            return (
                "OpenAI web OAuth is disabled in this mode.\n"
                "Use Codex client login instead:\n"
                "/codex status\n/codex login"
            )

        if cmd == "/apikey":
            if len(tokens) >= 3 and tokens[1] == "set":
                self._oauth_service.bind_api_key(user_id=user_id, api_key=tokens[2])
                return "api key stored for OpenAI fallback"
            if len(tokens) >= 2 and tokens[1] == "delete":
                self._oauth_service.disconnect_openai(user_id=user_id)
                return "api key removed"
            return "usage: /apikey set <key> | /apikey delete"

        if cmd == "/model":
            if len(tokens) >= 3 and tokens[1] == "set":
                self._store.set_user_model(user_id=user_id, model=tokens[2])
                return f"model set to {tokens[2]}"
            if len(tokens) >= 2 and tokens[1] == "list":
                return "configured models: gpt-5-codex (default), plus provider-specific models"
            current = self._store.get_user_model(user_id) or "gpt-5-codex"
            return f"current model: {current}"

        if cmd == "/persona":
            if len(tokens) >= 2 and tokens[1] == "view":
                profile = self._persona_service.get_profile(household_id=household_id, subject_id="agent")
                return render_persona_prompt(profile)
            if len(tokens) >= 3 and tokens[1] == "import":
                query = " ".join(tokens[2:])
                imported = self._persona_service.import_from_web(query)
                profile = self._persona_service.update_profile(
                    household_id=household_id,
                    subject_id="agent",
                    patch=imported.profile_patch,
                )
                return (
                    "persona imported from web and merged.\n"
                    f"traits={profile.get('core_traits', [])}\n"
                    f"style={profile.get('speaking_style', '')}\n"
                    f"excerpt={imported.source_excerpt[:280]}"
                )
            if len(tokens) >= 3 and tokens[1] == "adapt":
                mode = tokens[2]
                if mode not in {"manual", "light_auto", "full_auto"}:
                    return "mode must be manual|light_auto|full_auto"
                profile = self._persona_service.update_profile(
                    household_id=household_id,
                    subject_id="agent",
                    patch={"adaptation_mode": mode},
                )
                return f"persona adaptation mode set to {profile['adaptation_mode']}"
            if len(tokens) >= 3 and tokens[1] == "review":
                action = tokens[2]
                if action == "list":
                    pending = self._store.list_pending_persona_changes(household_id=household_id, subject_id="agent")
                    if not pending:
                        return "no pending persona changes"
                    lines = [f"{item['id']}: {item['reason']} diff={item['diff_json']}" for item in pending[:6]]
                    return "pending persona changes\n" + "\n".join(lines)
                if action in {"approve", "reject"} and len(tokens) >= 4:
                    change_id = tokens[3]
                    pending = self._store.list_pending_persona_changes(household_id=household_id, subject_id="agent")
                    selected = next((item for item in pending if item["id"] == change_id), None)
                    if not selected:
                        return "pending change not found"
                    if action == "approve":
                        self._persona_service.update_profile(
                            household_id=household_id,
                            subject_id="agent",
                            patch=selected["diff_json"],
                        )
                        self._store.resolve_pending_persona_change(change_id, "approved")
                        return "persona change approved"
                    self._store.resolve_pending_persona_change(change_id, "rejected")
                    return "persona change rejected"
                return "usage: /persona review list|approve <id>|reject <id>"
            if len(tokens) >= 3 and tokens[1] == "set":
                patch: dict[str, Any] = {}
                for chunk in tokens[2:]:
                    if "=" not in chunk:
                        continue
                    key, value = chunk.split("=", 1)
                    if key in {"traits", "catchphrases", "taboo", "boundaries"}:
                        patch_map = {
                            "traits": "core_traits",
                            "catchphrases": "catchphrases",
                            "taboo": "taboo",
                            "boundaries": "boundaries",
                        }
                        patch[patch_map[key]] = [part.strip() for part in value.split(",") if part.strip()]
                    if key in {"style", "speaking_style"}:
                        patch["speaking_style"] = value
                profile = self._persona_service.update_profile(
                    household_id=household_id,
                    subject_id="agent",
                    patch=patch,
                )
                return (
                    "persona updated\n"
                    f"traits={profile.get('core_traits', [])}\n"
                    f"style={profile.get('speaking_style', '')}\n"
                    f"catchphrases={profile.get('catchphrases', [])}"
                )
            return (
                "usage: /persona view | /persona set traits=a,b style=concise catchphrases=x,y | "
                "/persona import <query|url> | /persona adapt <manual|light_auto|full_auto> | "
                "/persona review list|approve <id>|reject <id>"
            )

        if cmd == "/memory":
            if len(tokens) >= 2 and tokens[1] == "list":
                try:
                    limit = int(tokens[2]) if len(tokens) >= 3 else 8
                except ValueError:
                    return "usage: /memory list [limit]"
                nodes = self._agent.list_memories(household_id=household_id, user_id=user_id, limit=limit)
                if not nodes:
                    return "no memory nodes yet"
                lines = []
                for node in nodes:
                    lines.append(
                        f"{node['id']} | {node['type']} | imp={node['importance']:.2f} "
                        f"| str={node['strength']:.2f} | {node['summary'][:90]}"
                    )
                return "memory nodes\n" + "\n".join(lines)
            if len(tokens) >= 3 and tokens[1] == "forget":
                memory_id = tokens[2]
                ok = self._agent.forget(
                    household_id=household_id,
                    user_id=user_id,
                    memory_id=memory_id,
                    requested_by=user_id,
                    reason="telegram_command",
                )
                return "memory deleted" if ok else "memory not found"
            if len(tokens) >= 3 and tokens[1] == "reinforce":
                memory_id = tokens[2]
                amount = 1.0
                if len(tokens) >= 4:
                    try:
                        amount = float(tokens[3])
                    except ValueError:
                        return "usage: /memory reinforce <id> [amount]"
                self._agent.reinforce(memory_id=memory_id, signal="manual_confirm", amount=amount)
                return "memory reinforced"
            return "usage: /memory list [limit] | /memory forget <id> | /memory reinforce <id> [amount]"

        return (
            "commands\n"
            "/newchat\n"
            "/usage\n"
            "/threshold show\n"
            "/threshold set <soft|medium|hard|emergency> <value> <global|chat>\n"
            "/compress now <chat|user|household> [soft|full]\n"
            "/compress policy\n"
            "/codex status|login\n"
            "/apikey set <key>\n"
            "/model set <name>\n"
            "/persona view|set|import|adapt|review\n"
            "/memory list|forget|reinforce"
        )

    def _send_message(self, chat_id: str, text: str) -> bool:
        token = self._settings.telegram_bot_token
        if not token:
            return False
        endpoint = f"https://api.telegram.org/bot{token}/sendMessage"
        payload = json.dumps({"chat_id": chat_id, "text": text}).encode("utf-8")
        try:
            request = Request(
                endpoint,
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(request, timeout=8.0) as response:
                response.read()
        except Exception:
            return False
        return True

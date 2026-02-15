from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from app.compression import CompressionService
from app.config import Settings
from app.llm import LLMAdapter
from app.memory_engine import MemoryEngine
from app.persona import PersonaService, render_persona_prompt
from app.store import SQLiteStore
from app.token_policy import classify_compression_level, compute_budget, estimate_message_tokens, estimate_tokens


SAFETY_POLICY = (
    "Safety Policy\n"
    "- Follow safety and legal constraints before everything else.\n"
    "- Respect user privacy and do not fabricate sensitive facts.\n"
    "- Resolve conflicts in this order: safety > user preference > role persona.\n"
)


@dataclass(slots=True)
class ChatResult:
    session_id: str
    reply: str
    usage: dict[str, Any]
    compression_applied: bool
    memory_saved: int


class AgentService:
    def __init__(
        self,
        settings: Settings,
        store: SQLiteStore,
        memory_engine: MemoryEngine,
        persona_service: PersonaService,
        compression_service: CompressionService,
        llm: LLMAdapter,
    ) -> None:
        self._settings = settings
        self._store = store
        self._memory_engine = memory_engine
        self._persona_service = persona_service
        self._compression_service = compression_service
        self._llm = llm

    def chat(
        self,
        household_id: str,
        user_id: str,
        message: str,
        session_id: str | None = None,
        model: str | None = None,
    ) -> ChatResult:
        self._store.ensure_user(household_id=household_id, user_id=user_id)
        session = self._store.get_or_create_session(household_id=household_id, user_id=user_id, session_id=session_id)
        thresholds = self._store.get_thresholds(household_id=household_id, session_id=session.session_id)
        budget = compute_budget(
            context_limit=int(thresholds["context_window"]),
            output_reserve_ratio=self._settings.output_reserve_ratio,
            min_output_reserve=self._settings.min_output_reserve,
        )

        persona_profile = self._persona_service.get_profile(household_id=household_id, subject_id="agent")
        persona_prompt = render_persona_prompt(persona_profile)

        recall = self._memory_engine.recall(
            household_id=household_id,
            user_id=user_id,
            query=message,
            session_history=session.history,
            persona_prompt=persona_prompt,
            memory_budget_tokens=max(256, int(budget.input_budget * 0.35)),
        )
        base_prompt_tokens = (
            estimate_tokens(SAFETY_POLICY)
            + estimate_tokens(persona_prompt)
            + estimate_message_tokens(session.history)
            + estimate_tokens(message)
            + recall.memory_tokens
        )
        level = classify_compression_level(base_prompt_tokens, budget.input_budget, thresholds)
        compression_applied = False
        if level != "none":
            self._compression_service.compress_session(session_id=session.session_id, mode="soft")
            compression_applied = True
            session = self._store.get_or_create_session(
                household_id=household_id,
                user_id=user_id,
                session_id=session.session_id,
            )
            recall = self._memory_engine.recall(
                household_id=household_id,
                user_id=user_id,
                query=message,
                session_history=session.history,
                persona_prompt=persona_prompt,
                memory_budget_tokens=max(128, int(budget.input_budget * 0.25)),
            )
            base_prompt_tokens = (
                estimate_tokens(SAFETY_POLICY)
                + estimate_tokens(persona_prompt)
                + estimate_message_tokens(session.history)
                + estimate_tokens(message)
                + recall.memory_tokens
            )

        llm_messages = self._build_llm_messages(
            safety_policy=SAFETY_POLICY,
            recall_fragments=recall.prompt_fragments,
            history=session.history,
            user_message=message,
        )
        credential = self._store.get_oauth_credential(user_id=user_id, provider="openai")
        llm_result = self._llm.generate(messages=llm_messages, model=model, credential=credential)
        reply = llm_result.text

        history = session.history + [{"role": "user", "content": message}, {"role": "assistant", "content": reply}]
        # Guard session growth with rolling trimming.
        if len(history) > 60:
            history = history[-60:]
        self._store.set_session_history(session.session_id, history)

        ingested_nodes = self._memory_engine.ingest_text(
            household_id=household_id,
            user_id=user_id,
            text=message,
            modality="text",
            source="chat",
        )
        self._persona_service.auto_adapt(
            household_id=household_id,
            subject_id="agent",
            user_message=message,
            assistant_message=reply,
        )

        prompt_tokens = base_prompt_tokens
        completion_tokens = llm_result.completion_tokens
        total_tokens = prompt_tokens + completion_tokens
        self._store.log_usage(
            household_id=household_id,
            user_id=user_id,
            session_id=session.session_id,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            memory_tokens=recall.memory_tokens,
            total_tokens=total_tokens,
            context_limit=budget.context_limit,
            compression_level=level,
        )
        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "memory_tokens": recall.memory_tokens,
            "total_tokens": total_tokens,
            "context_limit": budget.context_limit,
            "compression_level": level,
        }
        return ChatResult(
            session_id=session.session_id,
            reply=reply,
            usage=usage,
            compression_applied=compression_applied,
            memory_saved=len(ingested_nodes),
        )

    def recall_only(self, household_id: str, user_id: str, query: str, session_id: str | None = None) -> dict[str, Any]:
        session = self._store.get_or_create_session(household_id=household_id, user_id=user_id, session_id=session_id)
        persona = self._persona_service.get_profile(household_id=household_id, subject_id="agent")
        packet = self._memory_engine.recall(
            household_id=household_id,
            user_id=user_id,
            query=query,
            session_history=session.history,
            persona_prompt=render_persona_prompt(persona),
            memory_budget_tokens=2200,
        )
        return {"items": packet.items, "memory_tokens": packet.memory_tokens}

    def ingest_text(self, household_id: str, user_id: str, text: str, modality: str, source: str) -> list[str]:
        return self._memory_engine.ingest_text(
            household_id=household_id,
            user_id=user_id,
            text=text,
            modality=modality,
            source=source,
        )

    def reinforce(self, memory_id: str, signal: str, amount: float) -> None:
        self._memory_engine.reinforce(memory_id=memory_id, signal=signal, amount=amount)

    def forget(self, household_id: str, user_id: str, memory_id: str, requested_by: str, reason: str) -> bool:
        return self._store.delete_memory_hard(
            memory_id=memory_id,
            household_id=household_id,
            subject_id=user_id,
            requested_by=requested_by,
            reason=reason,
        )

    def list_memories(self, household_id: str, user_id: str, limit: int = 10) -> list[dict[str, Any]]:
        nodes = self._store.list_memory_nodes(household_id=household_id, subject_id=user_id, limit=max(1, min(100, limit)))
        return nodes[:limit]

    def compress(
        self,
        household_id: str,
        cycle: str,
        user_id: str | None = None,
        session_id: str | None = None,
        mode: str = "soft",
    ) -> dict[str, Any]:
        if cycle == "session":
            if not session_id:
                raise ValueError("session_id is required for session compression")
            return self._compression_service.compress_session(session_id=session_id, mode=mode)
        return self._compression_service.compress_cycle(household_id=household_id, cycle=cycle, user_id=user_id)

    def new_chat(self, household_id: str, user_id: str, session_id: str | None = None) -> dict[str, str]:
        if session_id:
            self._compression_service.compress_session(session_id=session_id, mode="full")
        session = self._store.create_session(household_id=household_id, user_id=user_id, title="new_chat")
        return {"session_id": session.session_id}

    def usage_tail(self, usage: dict[str, Any]) -> str:
        return (
            f"TOKENS in {usage['prompt_tokens']} | out {usage['completion_tokens']} | "
            f"mem {usage['memory_tokens']} | total {usage['total_tokens']}/{usage['context_limit']} | "
            f"compress {usage['compression_level']}"
        )

    def _build_llm_messages(
        self,
        safety_policy: str,
        recall_fragments: list[str],
        history: list[dict[str, str]],
        user_message: str,
    ) -> list[dict[str, str]]:
        memory_context = "\n".join(recall_fragments)
        messages = [
            {"role": "system", "content": safety_policy},
            {"role": "system", "content": f"Memory Context\n{memory_context}"},
        ]
        if history:
            messages.extend(history[-20:])
        messages.append({"role": "user", "content": user_message})
        return messages

    @staticmethod
    def now_timestamp() -> datetime:
        return datetime.now(timezone.utc)

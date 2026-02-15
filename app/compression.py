from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any

from app.memory_engine import MemoryEngine
from app.store import SQLiteStore
from app.token_policy import estimate_tokens


class CompressionService:
    def __init__(self, store: SQLiteStore, memory_engine: MemoryEngine) -> None:
        self._store = store
        self._memory_engine = memory_engine

    def compress_session(self, session_id: str, mode: str = "soft") -> dict[str, Any]:
        state = self._store.get_session(session_id)
        if not state:
            return {"compressed": 0, "artifact_ids": [], "summary": ""}
        history = state.history
        if not history:
            return {"compressed": 0, "artifact_ids": [], "summary": ""}
        summary = self._summarize_history(history, mode=mode)
        source_message_count = len(history)
        artifact_id = self._store.save_compression_artifact(
            household_id=state.household_id,
            subject_id=state.user_id,
            cycle="session",
            summary=summary,
            source_ids=[],
        )
        # Extract high-value facts before dropping raw history.
        stored = 0
        for message in history:
            if message.get("role") == "user":
                stored += len(
                    self._memory_engine.ingest_text(
                        household_id=state.household_id,
                        user_id=state.user_id,
                        text=message.get("content", ""),
                        source="compression_session",
                    )
                )
        self._store.clear_session_history(session_id)
        # Keep only compact digest for continuity.
        digest = {"role": "system", "content": f"Session digest: {summary[:500]}"}
        self._store.set_session_history(session_id, [digest])
        return {
            "compressed": source_message_count,
            "artifact_ids": [artifact_id],
            "summary": summary,
            "memory_saved": stored,
        }

    def compress_cycle(
        self,
        household_id: str,
        cycle: str,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        if cycle not in {"daily", "weekly", "monthly", "yearly"}:
            raise ValueError(f"unsupported cycle: {cycle}")
        decay_result = self._memory_engine.decay_pass(household_id=household_id, subject_id=user_id)
        grouped = self._group_nodes(household_id=household_id, user_id=user_id)
        artifact_ids: list[str] = []
        for subject_id, nodes in grouped.items():
            summary = self._summarize_nodes(nodes, cycle=cycle)
            if not summary:
                continue
            artifact_ids.append(
                self._store.save_compression_artifact(
                    household_id=household_id,
                    subject_id=subject_id,
                    cycle=cycle,
                    summary=summary,
                    source_ids=[node["id"] for node in nodes[:40]],
                )
            )
        return {
            "compressed": len(artifact_ids),
            "artifact_ids": artifact_ids,
            "decay": decay_result,
        }

    def _group_nodes(self, household_id: str, user_id: str | None) -> dict[str, list[dict[str, Any]]]:
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        if user_id:
            nodes = self._store.list_memory_nodes(household_id=household_id, subject_id=user_id, limit=2000)
            grouped[user_id].extend(nodes)
            return grouped
        seen_users: set[str] = set()
        for session in self._store.list_sessions(household_id=household_id, limit=500):
            if session.user_id in seen_users:
                continue
            seen_users.add(session.user_id)
            nodes = self._store.list_memory_nodes(
                household_id=household_id,
                subject_id=session.user_id,
                limit=1500,
            )
            if nodes:
                grouped[session.user_id].extend(nodes)
        return grouped

    def _summarize_history(self, history: list[dict[str, str]], mode: str) -> str:
        important_lines: list[str] = []
        for message in history:
            if message.get("role") != "user":
                continue
            text = message.get("content", "").strip()
            if not text:
                continue
            if any(marker in text.lower() for marker in ["prefer", "remember", "my", "i like", "我", "记住"]):
                important_lines.append(text[:180])
            elif len(text) > 80:
                important_lines.append(text[:150])
        if not important_lines:
            important_lines = [msg.get("content", "")[:120] for msg in history[-4:]]
        max_lines = 12 if mode == "full" else 6
        summary_lines = important_lines[:max_lines]
        return " | ".join(summary_lines)

    def _summarize_nodes(self, nodes: list[dict[str, Any]], cycle: str) -> str:
        if not nodes:
            return ""
        now = datetime.now(timezone.utc)
        window_days = {"daily": 1, "weekly": 7, "monthly": 30, "yearly": 365}[cycle]
        threshold = now - timedelta(days=window_days)
        selected = []
        for node in nodes:
            try:
                created = datetime.fromisoformat(node["created_at"])
            except ValueError:
                created = now
            if created < threshold:
                continue
            rank = (0.5 * float(node["importance"])) + (0.3 * float(node["strength"])) + (
                0.2 * float(node["confidence"])
            )
            selected.append((rank, node))
        if not selected:
            selected = [
                (
                    (0.5 * float(node["importance"])) + (0.3 * float(node["strength"])) + (0.2 * float(node["confidence"])),
                    node,
                )
                for node in nodes[:120]
            ]
        selected.sort(key=lambda pair: pair[0], reverse=True)
        chunks: list[str] = []
        budget = 1200 if cycle in {"daily", "weekly"} else 1800
        used = 0
        for _, node in selected[:60]:
            sentence = node["summary"] or node["content"][:200]
            tokens = estimate_tokens(sentence)
            if used + tokens > budget:
                break
            chunks.append(sentence)
            used += tokens
        return " | ".join(chunks)

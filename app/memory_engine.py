from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from app.store import SQLiteStore
from app.token_policy import estimate_tokens


def _normalize(text: str) -> list[str]:
    cleaned = re.sub(r"[^a-zA-Z0-9\u4e00-\u9fff\s]", " ", text.lower())
    return [part for part in cleaned.split() if len(part) > 1]


def _cosine(a: str, b: str) -> float:
    tokens_a = _normalize(a)
    tokens_b = _normalize(b)
    if not tokens_a or not tokens_b:
        return 0.0
    ca = Counter(tokens_a)
    cb = Counter(tokens_b)
    common = set(ca) & set(cb)
    dot = sum(ca[token] * cb[token] for token in common)
    na = math.sqrt(sum(value * value for value in ca.values()))
    nb = math.sqrt(sum(value * value for value in cb.values()))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def _sentence_split(text: str) -> list[str]:
    parts = re.split(r"[。！？!?;\n]", text)
    return [part.strip() for part in parts if part.strip()]


@dataclass(slots=True)
class RecallPacket:
    items: list[dict[str, Any]]
    memory_tokens: int
    prompt_fragments: list[str]


class MemoryEngine:
    def __init__(self, store: SQLiteStore) -> None:
        self._store = store

    def ingest_text(
        self,
        household_id: str,
        user_id: str,
        text: str,
        modality: str = "text",
        source: str = "chat",
    ) -> list[str]:
        existing = self._store.list_memory_nodes(household_id=household_id, subject_id=user_id, limit=200)
        out: list[str] = []
        for sentence in _sentence_split(text):
            importance = self._importance_score(sentence)
            if importance < 0.55:
                continue
            novelty = self._novelty_score(sentence, existing)
            confidence = self._confidence_score(sentence, source)
            strength = min(1.0, 0.35 + 0.35 * importance + 0.30 * confidence)
            memory_type = self._memory_type(sentence)
            retention_class = "long" if memory_type in {"semantic", "persona"} else "medium"
            decay_lambda = 0.01 if retention_class == "long" else 0.03
            node_id = self._store.insert_memory_node(
                {
                    "household_id": household_id,
                    "subject_id": user_id,
                    "type": memory_type,
                    "modality": modality,
                    "content": sentence,
                    "summary": sentence[:180],
                    "source_refs": [{"source": source}],
                    "importance": round(importance, 4),
                    "confidence": round(confidence, 4),
                    "strength": round(strength, 4),
                    "novelty": round(novelty, 4),
                    "emotional_weight": self._emotional_score(sentence),
                    "decay_lambda": decay_lambda,
                    "retention_class": retention_class,
                    "visibility": "private",
                    "status": "active",
                    "tokens": estimate_tokens(sentence),
                }
            )
            out.append(node_id)
        return out

    def recall(
        self,
        household_id: str,
        user_id: str,
        query: str,
        session_history: list[dict[str, str]],
        persona_prompt: str,
        memory_budget_tokens: int,
    ) -> RecallPacket:
        items: list[dict[str, Any]] = []
        tokens_used = 0
        fragments: list[str] = []

        # L0 Persona Core (always included)
        l0_text = persona_prompt.strip()
        l0_tokens = estimate_tokens(l0_text)
        if l0_tokens <= memory_budget_tokens:
            items.append({"layer": "L0", "text": l0_text, "score": 1.0, "memory_id": None})
            tokens_used += l0_tokens
            fragments.append(l0_text)

        # L1 Recent Context
        recent = session_history[-6:]
        for message in recent:
            snippet = f"Recent {message['role']}: {message['content'][:220]}"
            tk = estimate_tokens(snippet)
            if tokens_used + tk > memory_budget_tokens:
                break
            items.append({"layer": "L1", "text": snippet, "score": 0.8, "memory_id": None})
            tokens_used += tk
            fragments.append(snippet)

        # L2 Episodic TopK
        candidates = self._store.list_memory_nodes(household_id=household_id, subject_id=user_id, limit=200)
        scored: list[tuple[float, dict[str, Any]]] = []
        for node in candidates:
            relevance = _cosine(query, node["content"])
            if relevance < 0.05:
                continue
            score = (0.55 * relevance) + (0.30 * float(node["strength"])) + (0.15 * float(node["importance"]))
            scored.append((score, node))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        for score, node in scored[:12]:
            snippet = f"Memory({node['type']}): {node['summary'] or node['content'][:200]}"
            tk = estimate_tokens(snippet)
            if tokens_used + tk > memory_budget_tokens:
                break
            items.append({"layer": "L2", "text": snippet, "score": round(score, 4), "memory_id": node["id"]})
            tokens_used += tk
            fragments.append(snippet)
            self._store.touch_memory(node["id"], strength_delta=0.03 * float(node["confidence"]))

        # L3 Semantic Summary from compression artifacts
        if tokens_used < memory_budget_tokens:
            artifacts = self._store.list_compression_artifacts(
                household_id=household_id,
                subject_id=user_id,
                cycle="weekly",
                limit=3,
            )
            for artifact in artifacts:
                snippet = f"Weekly summary: {artifact['summary'][:240]}"
                tk = estimate_tokens(snippet)
                if tokens_used + tk > memory_budget_tokens:
                    break
                items.append({"layer": "L3", "text": snippet, "score": 0.55, "memory_id": artifact["id"]})
                tokens_used += tk
                fragments.append(snippet)

        # L4 Archive only when needed.
        if (not scored or scored[0][0] < 0.25) and tokens_used < memory_budget_tokens:
            archived = self._store.list_memory_nodes(
                household_id=household_id,
                subject_id=user_id,
                include_suppressed=True,
                limit=50,
            )
            for node in archived:
                if node["status"] == "active":
                    continue
                snippet = f"Archived memory hint: {node['summary'][:180]}"
                tk = estimate_tokens(snippet)
                if tokens_used + tk > memory_budget_tokens:
                    break
                items.append({"layer": "L4", "text": snippet, "score": 0.2, "memory_id": node["id"]})
                tokens_used += tk
                fragments.append(snippet)

        return RecallPacket(items=items, memory_tokens=tokens_used, prompt_fragments=fragments)

    def decay_pass(self, household_id: str, subject_id: str | None = None) -> dict[str, int]:
        nodes = self._store.list_memory_nodes(
            household_id=household_id,
            subject_id=subject_id,
            include_suppressed=False,
            limit=5000,
        )
        suppressed = 0
        updated = 0
        now = datetime.now(timezone.utc)
        for node in nodes:
            try:
                last_access = datetime.fromisoformat(node["last_access_at"])
            except ValueError:
                last_access = now
            delta_days = max(0.0, (now - last_access).total_seconds() / 86400.0)
            decay_lambda = float(node["decay_lambda"])
            new_strength = float(node["strength"]) * math.exp(-decay_lambda * delta_days)
            self._store.set_memory_strength(node["id"], new_strength)
            updated += 1
            threshold = 0.10 if node["retention_class"] == "long" else 0.06
            if new_strength < threshold and float(node["importance"]) < 0.7:
                self._store.set_memory_status(node["id"], "suppressed")
                suppressed += 1
        return {"updated": updated, "suppressed": suppressed}

    def reinforce(self, memory_id: str, signal: str, amount: float) -> None:
        base = {
            "positive_feedback": 0.10,
            "task_success": 0.12,
            "repeat_mention": 0.08,
            "manual_confirm": 0.15,
        }.get(signal, 0.1)
        self._store.touch_memory(memory_id, strength_delta=max(0.0, min(0.3, base * amount)))

    def _importance_score(self, sentence: str) -> float:
        lower = sentence.lower()
        score = 0.25
        semantic_markers = [
            "i like",
            "i prefer",
            "always",
            "never",
            "remember",
            "my name is",
            "我的名字",
            "我喜欢",
            "我不喜欢",
            "记住",
            "以后",
            "角色",
            "性格",
            "口癖",
            "偏好",
            "习惯",
            "承诺",
        ]
        for marker in semantic_markers:
            if marker in lower:
                score += 0.12
        if len(sentence) >= 24:
            score += 0.08
        if any(char.isdigit() for char in sentence):
            score += 0.05
        return min(1.0, score)

    def _novelty_score(self, sentence: str, existing: list[dict[str, Any]]) -> float:
        if not existing:
            return 1.0
        similarities = [_cosine(sentence, node["content"]) for node in existing[:80]]
        max_sim = max(similarities, default=0.0)
        return max(0.0, 1.0 - max_sim)

    def _confidence_score(self, sentence: str, source: str) -> float:
        score = 0.6
        if source == "manual":
            score += 0.2
        if "?" in sentence:
            score -= 0.1
        return max(0.1, min(1.0, score))

    def _emotional_score(self, sentence: str) -> float:
        score = 0.0
        if "!" in sentence or "！" in sentence:
            score += 0.1
        if any(token in sentence.lower() for token in ["love", "hate", "angry", "sad", "开心", "生气", "难过"]):
            score += 0.2
        return min(1.0, score)

    def _memory_type(self, sentence: str) -> str:
        lower = sentence.lower()
        if any(marker in lower for marker in ["role", "persona", "character", "口癖", "性格", "设定"]):
            return "persona"
        if any(marker in lower for marker in ["i like", "prefer", "always", "never", "我喜欢", "我不喜欢", "偏好"]):
            return "semantic"
        if any(marker in lower for marker in ["will", "promise", "todo", "承诺", "计划"]):
            return "procedural"
        return "episodic"

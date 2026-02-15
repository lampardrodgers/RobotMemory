from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal


CompressionLevel = Literal["none", "soft", "medium", "hard", "emergency"]


TOKEN_RE = re.compile(r"\S+")


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    word_like = len(TOKEN_RE.findall(text))
    return max(1, int(word_like * 1.3))


def estimate_message_tokens(messages: list[dict[str, str]]) -> int:
    total = 0
    for message in messages:
        total += estimate_tokens(message.get("role", ""))
        total += estimate_tokens(message.get("content", ""))
        total += 2
    return total


@dataclass(slots=True)
class Budget:
    context_limit: int
    output_reserve: int
    input_budget: int


def compute_budget(context_limit: int, output_reserve_ratio: float, min_output_reserve: int) -> Budget:
    output_reserve = max(min_output_reserve, int(context_limit * output_reserve_ratio))
    input_budget = max(1, context_limit - output_reserve)
    return Budget(context_limit=context_limit, output_reserve=output_reserve, input_budget=input_budget)


def classify_compression_level(input_tokens: int, input_budget: int, thresholds: dict[str, float | int]) -> CompressionLevel:
    if input_budget <= 0:
        return "emergency"
    ratio = input_tokens / input_budget
    if ratio >= float(thresholds["emergency"]):
        return "emergency"
    if ratio >= float(thresholds["hard"]):
        return "hard"
    if ratio >= float(thresholds["medium"]):
        return "medium"
    if ratio >= float(thresholds["soft"]):
        return "soft"
    return "none"


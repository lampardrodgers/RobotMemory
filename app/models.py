from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


CompressionLevel = Literal["none", "soft", "medium", "hard", "emergency"]


class UsageReport(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    memory_tokens: int
    total_tokens: int
    context_limit: int
    compression_level: CompressionLevel


class ChatRequest(BaseModel):
    household_id: str = Field(min_length=1)
    user_id: str = Field(min_length=1)
    message: str = Field(min_length=1)
    session_id: str | None = None
    model: str | None = None


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    usage: UsageReport
    compression_applied: bool
    memory_saved: int
    timestamp: datetime


class RecallRequest(BaseModel):
    household_id: str
    user_id: str
    query: str
    session_id: str | None = None


class RecallItem(BaseModel):
    layer: str
    text: str
    score: float
    memory_id: str | None = None


class RecallResponse(BaseModel):
    items: list[RecallItem]
    memory_tokens: int


class IngestRequest(BaseModel):
    household_id: str
    user_id: str
    text: str
    modality: Literal["text", "voice", "vision"] = "text"
    source: str = "manual"


class IngestResponse(BaseModel):
    stored: int
    node_ids: list[str]


class ReinforceRequest(BaseModel):
    memory_id: str
    signal: Literal["positive_feedback", "task_success", "repeat_mention", "manual_confirm"] = (
        "manual_confirm"
    )
    amount: float = 0.1


class ForgetRequest(BaseModel):
    household_id: str
    user_id: str
    requested_by: str
    reason: str = "user_request"


class CompressionRequest(BaseModel):
    household_id: str
    user_id: str | None = None
    session_id: str | None = None
    cycle: Literal["session", "daily", "weekly", "monthly", "yearly"] = "session"
    mode: Literal["soft", "full"] = "soft"


class CompressionResponse(BaseModel):
    cycle: str
    compressed: int
    artifacts: list[str]


class ThresholdUpdateRequest(BaseModel):
    household_id: str
    scope: Literal["global", "session"] = "global"
    session_id: str | None = None
    soft: float | None = None
    medium: float | None = None
    hard: float | None = None
    emergency: float | None = None


class ThresholdConfig(BaseModel):
    soft: float
    medium: float
    hard: float
    emergency: float
    context_window: int


class PersonaProfile(BaseModel):
    household_id: str
    subject_id: str
    core_traits: list[str] = []
    speaking_style: str = ""
    catchphrases: list[str] = []
    taboo: list[str] = []
    boundaries: list[str] = []
    adaptation_mode: Literal["manual", "light_auto", "full_auto"] = "light_auto"

class TelegramCommandResponse(BaseModel):
    handled: bool
    text: str
    metadata: dict[str, Any] = {}

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, Query

from app.agent_service import AgentService
from app.codex_auth import CodexAuthService
from app.compression import CompressionService
from app.config import load_settings
from app.llm import LLMAdapter
from app.memory_engine import MemoryEngine
from app.models import (
    ChatRequest,
    ChatResponse,
    CompressionRequest,
    CompressionResponse,
    ForgetRequest,
    IngestRequest,
    IngestResponse,
    PersonaProfile,
    RecallRequest,
    RecallResponse,
    ReinforceRequest,
    ThresholdConfig,
    ThresholdUpdateRequest,
    UsageReport,
)
from app.oauth_service import OAuthService
from app.persona import PersonaService
from app.scheduler import CompressionScheduler
from app.store import SQLiteStore
from app.telegram_service import TelegramService


settings = load_settings()
store = SQLiteStore(settings=settings)
memory_engine = MemoryEngine(store=store)
persona_service = PersonaService(store=store)
compression_service = CompressionService(store=store, memory_engine=memory_engine)
llm_adapter = LLMAdapter(settings=settings)
oauth_service = OAuthService(settings=settings, store=store)
codex_auth_service = CodexAuthService(settings=settings)
agent_service = AgentService(
    settings=settings,
    store=store,
    memory_engine=memory_engine,
    persona_service=persona_service,
    compression_service=compression_service,
    llm=llm_adapter,
)
telegram_service = TelegramService(
    settings=settings,
    store=store,
    agent=agent_service,
    persona_service=persona_service,
    codex_auth_service=codex_auth_service,
    oauth_service=oauth_service,
)
scheduler = CompressionScheduler(store=store, agent=agent_service)

app = FastAPI(title="Memory Agent", version="0.1.0")


@app.on_event("startup")
def startup() -> None:
    scheduler.start()


@app.on_event("shutdown")
def shutdown() -> None:
    scheduler.stop()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "time": datetime.now(timezone.utc).isoformat()}


@app.get("/v1/auth/codex/status")
def codex_login_status() -> dict[str, Any]:
    status = codex_auth_service.login_status()
    return {"logged_in": status.logged_in, "message": status.message}


@app.post("/v1/chat/respond", response_model=ChatResponse)
def respond(req: ChatRequest) -> ChatResponse:
    result = agent_service.chat(
        household_id=req.household_id,
        user_id=req.user_id,
        message=req.message,
        session_id=req.session_id,
        model=req.model,
    )
    return ChatResponse(
        session_id=result.session_id,
        reply=result.reply,
        usage=UsageReport(**result.usage),
        compression_applied=result.compression_applied,
        memory_saved=result.memory_saved,
        timestamp=agent_service.now_timestamp(),
    )


@app.post("/v1/memory/recall", response_model=RecallResponse)
def memory_recall(req: RecallRequest) -> RecallResponse:
    result = agent_service.recall_only(
        household_id=req.household_id,
        user_id=req.user_id,
        query=req.query,
        session_id=req.session_id,
    )
    return RecallResponse(items=result["items"], memory_tokens=result["memory_tokens"])


@app.post("/v1/memory/ingest", response_model=IngestResponse)
def memory_ingest(req: IngestRequest) -> IngestResponse:
    node_ids = agent_service.ingest_text(
        household_id=req.household_id,
        user_id=req.user_id,
        text=req.text,
        modality=req.modality,
        source=req.source,
    )
    return IngestResponse(stored=len(node_ids), node_ids=node_ids)


@app.post("/v1/memory/reinforce")
def memory_reinforce(req: ReinforceRequest) -> dict[str, str]:
    agent_service.reinforce(memory_id=req.memory_id, signal=req.signal, amount=req.amount)
    return {"status": "ok"}


@app.get("/v1/memory/list")
def memory_list(
    household_id: str = Query(...),
    user_id: str = Query(...),
    limit: int = Query(10, ge=1, le=100),
) -> dict[str, Any]:
    return {"items": agent_service.list_memories(household_id=household_id, user_id=user_id, limit=limit)}


@app.delete("/v1/memory/{memory_id}")
def memory_forget(memory_id: str, req: ForgetRequest) -> dict[str, Any]:
    ok = agent_service.forget(
        household_id=req.household_id,
        user_id=req.user_id,
        memory_id=memory_id,
        requested_by=req.requested_by,
        reason=req.reason,
    )
    return {"deleted": ok}


@app.post("/v1/memory/compress", response_model=CompressionResponse)
def memory_compress(req: CompressionRequest) -> CompressionResponse:
    result = agent_service.compress(
        household_id=req.household_id,
        cycle=req.cycle,
        user_id=req.user_id,
        session_id=req.session_id,
        mode=req.mode,
    )
    return CompressionResponse(
        cycle=req.cycle,
        compressed=result.get("compressed", 0),
        artifacts=result.get("artifact_ids", []),
    )


@app.post("/v1/thresholds")
def threshold_update(req: ThresholdUpdateRequest) -> dict[str, str]:
    store.update_thresholds(
        household_id=req.household_id,
        scope=req.scope,
        session_id=req.session_id,
        soft=req.soft,
        medium=req.medium,
        hard=req.hard,
        emergency=req.emergency,
    )
    return {"status": "ok"}


@app.get("/v1/thresholds/{household_id}", response_model=ThresholdConfig)
def threshold_get(household_id: str, session_id: str | None = None) -> ThresholdConfig:
    values = store.get_thresholds(household_id=household_id, session_id=session_id)
    return ThresholdConfig(**values)


@app.put("/v1/persona/profile", response_model=PersonaProfile)
def persona_set(profile: PersonaProfile) -> PersonaProfile:
    saved = persona_service.set_profile(
        household_id=profile.household_id,
        subject_id=profile.subject_id,
        profile=profile.model_dump(),
    )
    return PersonaProfile(**saved)


@app.get("/v1/persona/profile/{household_id}/{subject_id}", response_model=PersonaProfile)
def persona_get(household_id: str, subject_id: str) -> PersonaProfile:
    profile = persona_service.get_profile(household_id=household_id, subject_id=subject_id)
    return PersonaProfile(**profile)


@app.post("/v1/persona/import")
def persona_import(
    household_id: str = Query(...),
    subject_id: str = Query("agent"),
    query: str = Query(...),
) -> dict[str, Any]:
    imported = persona_service.import_from_web(query)
    profile = persona_service.update_profile(
        household_id=household_id,
        subject_id=subject_id,
        patch=imported.profile_patch,
    )
    return {"profile": profile, "source_excerpt": imported.source_excerpt}


@app.post("/telegram/webhook")
def telegram_webhook(payload: dict[str, Any]) -> dict[str, Any]:
    return telegram_service.handle_update(payload)


@app.post("/v1/tasks/run-scheduler")
def run_scheduler() -> dict[str, int]:
    return scheduler.run_due_cycles()

"""
ResearchAgent Research Routes
─────────────────────────────
POST /research/start                        – Start a new research session
POST /research/{id}/cancel                  – Request cancellation
POST /research/{id}/retry                   – Retry a failed/cancelled session
POST /research/{id}/resume                  – Alias for retry
DELETE /research/{id}                       – Delete a session
GET  /research/{id}/status                  – Session status
GET  /research/{id}/detail                  – Rich session metadata
GET  /research/{id}/paper                   – Completed paper content
GET  /research/{id}/chat                    – Chat history
POST /research/{id}/chat                    – Chat with session context
GET  /research/{id}/timeline                – Timeline events
GET  /research/{id}/export                  – Full export bundle (MD/BibTeX/JSON)
GET  /research/{id}/paper.pdf               – PDF download
POST /research/{id}/ws-ticket               – Short-lived WebSocket auth ticket
GET  /research/sessions/list                – List all sessions
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, WebSocket
from fastapi.responses import Response
from pydantic import BaseModel, Field, field_validator

from app.core.agents import _canonical_citations, _debate_snippet, _strip_reference_tail
from app.core.config import settings
from app.core.auth import AuthenticatedUser, create_ws_ticket, get_current_user
from app.core.llm_budget import activate_budget, current_budget, deactivate_budget
from app.core.llm_client import llm_client
from app.core.rate_limit import enforce_rate_limit
from app.core.supabase import supabase_repository
from app.services.pdf_export import generate_research_pdf
from app.services.upload_evidence import NoOutcomeEvidence, evidence_chunks
from app.services.supabase_vectors import query_uploaded_documents

logger = logging.getLogger("research_agent.api.research")

router = APIRouter(prefix="/research", tags=["research"])

ALLOWED_SOURCES = {"arxiv", "semantic_scholar", "openalex", "crossref", "github_repo", "web_tavily"}


# ── Pydantic Models ───────────────────────────────────────────────────────

class StartResearchRequest(BaseModel):
    topic: str = Field(min_length=1, max_length=500)
    uploaded_paper_ids: list[str] = Field(default_factory=list)
    max_debate_rounds: int | None = Field(default=None, ge=0, le=5)
    strict_mode: bool | None = None
    paper_format: Literal["academic", "ieee", "apa", "acm", "mla"] | None = "academic"
    paper_type: Literal["experimental", "survey", "system", "position"] | None = "experimental"
    depth: Literal["quick", "standard", "deep"] | None = "standard"
    year_from: int | None = Field(default=None, ge=1900, le=2100)
    include_sources: list[str] | None = None
    exclude_sources: list[str] | None = None

    @field_validator("topic")
    @classmethod
    def _clean_topic(cls, value: str) -> str:
        topic = value.strip()
        if not topic:
            raise ValueError("Topic cannot be empty")
        return topic

    @field_validator("uploaded_paper_ids")
    @classmethod
    def _validate_uploaded_ids(cls, value: list[str]) -> list[str]:
        if len(value) > settings.max_documents_per_user:
            raise ValueError("Too many documents")
        return list(dict.fromkeys(str(uuid.UUID(item)) for item in value))

    @field_validator("include_sources", "exclude_sources")
    @classmethod
    def _validate_sources(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return value
        unknown = sorted({source for source in value if source not in ALLOWED_SOURCES})
        if unknown:
            raise ValueError(f"Unknown sources: {', '.join(unknown)}")
        return value


class StartResearchResponse(BaseModel):
    session_id: str
    message: str


class SessionStatus(BaseModel):
    session_id: str
    status: str
    current_step: str
    paper_available: bool


class SessionActionResponse(BaseModel):
    session_id: str
    status: str
    message: str


class ResearchChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)


class ResearchChatMessage(BaseModel):
    role: str
    content: str
    timestamp: str


class ResearchChatResponse(BaseModel):
    session_id: str
    answer: str
    history: list[ResearchChatMessage]


# Only active attempts live here. Reads always go to the authoritative database.
active_sessions: dict[str, dict[str, Any]] = {}
ws_connections: dict[str, list[WebSocket]] = {}
_workers: dict[str, asyncio.Task] = {}


def _safe_session_segment(session_id: str) -> str:
    try:
        return str(uuid.UUID(session_id))
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid session id") from None


async def _save_progress(session: dict, checkpoint: dict | None = None) -> None:
    data = {key: session[key] for key in ("current_step", "timeline", "metrics")}
    if checkpoint:
        data["checkpoint"] = checkpoint
    if not await supabase_repository.write_attempt(session, "running", data):
        raise asyncio.CancelledError


async def shutdown_workers() -> None:
    tasks = list(_workers.values())
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


async def _heartbeat(session: dict, task: asyncio.Task) -> None:
    while True:
        await asyncio.sleep(20)
        try:
            if not await supabase_repository.write_attempt(session, "running"):
                task.cancel()
                return
        except Exception:
            logger.warning("Lease renewal failed, stopping worker")
            task.cancel()
            return


# ── Timeline / Broadcast ──────────────────────────────────────────────────

def _timeline_event(session_id: str, message: dict[str, Any]) -> None:
    session = active_sessions.get(session_id)
    if not session:
        return
    timeline = session.setdefault("timeline", [])
    timeline.append({
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "type": message.get("type", "status"),
        "message": message.get("message", ""),
        "data": message.get("data", {}),
    })
    if len(timeline) > 700:
        del timeline[: len(timeline) - 700]


def _infer_step(message: str) -> str:
    lower = message.lower()
    if "planning" in lower or "query" in lower:
        return "planner"
    if "searching academic databases" in lower or "retrieved" in lower:
        return "retrieval"
    if "summariz" in lower:
        return "summarizer"
    if "draft" in lower:
        return "proposer"
    if "peer review" in lower:
        return "critic"
    if "gap" in lower:
        return "gap_analysis"
    if "assembling" in lower or "paper complete" in lower:
        return "paper_architect"
    return ""


async def broadcast_to_session(session_id: str, message: dict[str, Any]) -> None:
    session = active_sessions.get(session_id)
    if session:
        session["updated_at"] = datetime.now(timezone.utc).isoformat()
        metrics = session.setdefault("metrics", {})
        if message.get("type") == "status":
            data = message.setdefault("data", {})
            step = str((data or {}).get("node", "")).strip() or _infer_step(str(message.get("message", "")))
            if step:
                data["node"] = step
                session["current_step"] = step
            if "token_estimate" in data:
                metrics["token_estimate"] = int(data.get("token_estimate") or 0)
        _timeline_event(session_id, message)

    connections = ws_connections.get(session_id, [])
    dead: list[WebSocket] = []
    for ws in connections:
        try:
            await asyncio.wait_for(ws.send_json(message), timeout=3)
        except Exception as exc:
            logger.debug("WebSocket send failed for session %s, removing dead connection: %s", session_id, type(exc).__name__)
            dead.append(ws)
    for ws in dead:
        if ws in connections:
            connections.remove(ws)



async def _emit_node_status(session_id: str, node: str, message: str, data: dict[str, Any] | None = None) -> None:
    payload_data = {"node": node}
    if data:
        payload_data.update(data)
    await broadcast_to_session(session_id, {
        "type": "status",
        "message": message,
        "data": payload_data,
    })


def _session_elapsed_seconds(session: dict[str, Any]) -> int:
    started = session.get("started_at")
    if not started:
        return 0
    try:
        start_dt = datetime.fromisoformat(started.replace("Z", "+00:00"))
        end_raw = session.get("finished_at")
        end_dt = datetime.fromisoformat(end_raw.replace("Z", "+00:00")) if end_raw else datetime.now(timezone.utc)
        return max(0, int((end_dt - start_dt).total_seconds()))
    except Exception:
        return 0


# ── Export Bundle ─────────────────────────────────────────────────────────

def _build_export_bundle(session_id: str, session: dict[str, Any]) -> dict[str, Any]:
    result = session.get("result", {})
    paper = str(result.get("final_paper", "") or "")
    analysis = str(result.get("research_analysis", "") or "")
    final_draft = str(result.get("final_draft", paper) or "")
    bibliography = result.get("bibliography", [])
    evidence = {
        "citation_quality": result.get("citation_quality", {}),
        "citation_verification": result.get("citation_verification", {}),
        "claim_to_evidence_map": result.get("claim_to_evidence_map", []),
        "duplicate_clusters": result.get("duplicate_clusters", []),
        "source_counts": result.get("source_counts", {}),
    }
    from app.services.citation_engine import generate_bibtex_database
    from app.services.manuscript_builder import build_semantic_manuscript
    doc = build_semantic_manuscript(
        topic=session["topic"], markdown=result.get("source_markdown") or paper,
        bibliography_data=bibliography,
    )
    return {
        "session_id": session_id,
        "markdown": paper,
        "analysis_markdown": analysis,
        "final_draft_markdown": final_draft,
        "bibtex": generate_bibtex_database(doc.references),
        "evidence_json": evidence,
        "chat_history": session.get("chat_history", []),
        "timeline": session.get("timeline", []),
    }


# ── Pipeline Runner ───────────────────────────────────────────────────────

async def run_research_pipeline(
    session_id: str,
    topic: str,
    uploaded_paper_ids: list[str],
    controls: dict[str, Any],
) -> None:
    budget_token = None
    try:
        session = active_sessions[session_id]
        budget_token = activate_budget(session_id, str(session.get("owner_id", "")))
        session["status"] = "running"
        session["current_step"] = "planner"
        session["started_at"] = session.get("started_at", datetime.now(timezone.utc).isoformat())
        session["updated_at"] = datetime.now(timezone.utc).isoformat()
        session["finished_at"] = None
        session["controls"] = controls
        await _save_progress(session)

        async def ws_callback(msg: dict[str, Any]) -> None:
            if active_sessions.get(session_id) is session:
                await broadcast_to_session(session_id, msg)

        initial_state: dict[str, Any] = {
            "topic": topic,
            "uploaded_paper_ids": uploaded_paper_ids,
            "session_id": session_id,
            "owner_id": session.get("owner_id", ""),
            "retrieved_papers": [],
            "vector_results": [],
            "paper_summaries": {},
            "debate_log": [],
            "identified_gaps": [],
            "bibliography": [],
            "strict_mode": bool(controls.get("strict_mode", settings.strict_synthesis_mode)),
            "max_debate_rounds": int(controls.get("max_debate_rounds", settings.max_debate_rounds)),
            "paper_format": str(controls.get("paper_format", "academic")),
            "paper_type": str(controls.get("paper_type", "experimental")),
            "planner_constraints": {
                "depth": controls.get("depth", "standard"),
                "year_from": controls.get("year_from"),
                "include_sources": controls.get("include_sources", []),
                "exclude_sources": controls.get("exclude_sources", []),
            },
        }

        from app.core.graph import build_research_graph
        from app.core.agents import debate_should_continue

        # Save only completed stages. Session deletion also removes its checkpoint.
        checkpoint = session.get("checkpoint") or {}
        graph = build_research_graph(checkpoint.get("next", "planner"))
        config = {"configurable": {"ws_callback": ws_callback}, "recursion_limit": 40}
        next_node = {"planner": "retrieval", "retrieval": "summarizer", "summarizer": "proposer",
                     "critic": "proposer", "cross_paper": "gap_analysis", "gap_analysis": "paper_architect"}
        completed = None
        final_state = {}
        async for mode, event in graph.astream(checkpoint.get("state", initial_state), config=config,
                                              stream_mode=["updates", "values"]):
            if mode == "updates":
                completed = next(iter(event))
                continue
            final_state = event
            if completed and completed != "paper_architect":
                if completed == "proposer":
                    stage = "critic" if debate_should_continue(event) == "critic" else "cross_paper"
                else:
                    stage = next_node[completed]
                await _save_progress(session, {"state": event, "next": stage})

        if not final_state.get("final_paper_markdown"):
            raise ValueError("Incomplete research result")
        debate_log = final_state.get("debate_log", [])
        proposer_entries = [d for d in debate_log if isinstance(d, str) and d.startswith("[PROPOSER]")]
        critic_entries = [d for d in debate_log if isinstance(d, str) and d.startswith("[CRITIC]")]

        result = {
            "source_markdown": final_state["source_markdown"],
            "final_paper": final_state.get("final_paper_markdown", ""),
            "research_analysis": final_state.get("research_analysis_markdown", ""),
            "final_draft": final_state.get("final_draft_markdown", final_state.get("final_paper_markdown", "")),
            "gaps": final_state.get("identified_gaps", []),
            "gap_candidates": final_state.get("generated_gap_candidates", []),
            "gap_critique": final_state.get("gap_critique", ""),
            "bibliography": final_state.get("bibliography", []),
            "debate_log": debate_log,
            "paper_summaries": final_state.get("paper_summaries", {}),
            "literature_review": final_state.get("literature_review_draft", ""),
            "cross_paper_analysis": final_state.get("cross_paper_analysis", {}),
            "citation_quality": final_state.get("citation_quality", {}),
            "citation_verification": final_state.get("citation_verification", {}),
            "source_counts": final_state.get("source_counts", {}),
            "duplicate_clusters": final_state.get("duplicate_clusters", []),
            "claim_to_evidence_map": final_state.get("claim_to_evidence_map", []),
            "debate_rounds": final_state.get("debate_rounds", len(critic_entries)),
            "verified_citations": final_state.get("verified_citations", 0),
            "paper_format": controls.get("paper_format", "academic"),
            "format_compliance": final_state.get("format_compliance", {}),
        }

        budget = current_budget()
        measured_tokens = (budget.input_tokens + budget.output_tokens) if budget else 0

        session.update({
            "status": "complete",
            "current_step": "complete",
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "result": result,
            "metrics": {
                "elapsed_seconds": _session_elapsed_seconds(session),
                "token_estimate": measured_tokens,
                "input_tokens": budget.input_tokens if budget else 0,
                "output_tokens": budget.output_tokens if budget else 0,
                "cache_read_tokens": budget.cache_read_tokens if budget else 0,
                "llm_calls": budget.calls if budget else 0,
                "error_count": 0,
            },
        })

        if budget:
            for model, usage in budget.usage_by_model.items():
                await supabase_repository.insert_llm_usage({
                    "session_id": session_id,
                    "owner_id": session["owner_id"],
                    "agent": "pipeline",
                    "model": model,
                    **usage,
                })

        # Replay debate entries over WebSocket for any connected clients
        for idx, _entry in enumerate(proposer_entries, start=1):
            await broadcast_to_session(session_id, {
                "type": "debate",
                "message": f"Debate round {idx}: proposer draft prepared",
                "data": {
                    "round": idx,
                    "speaker": "proposer",
                    "node": "proposer",
                    "snippet": _debate_snippet(_entry),
                },
            })
            if idx <= len(critic_entries):
                await broadcast_to_session(session_id, {
                    "type": "debate",
                    "message": f"Debate round {idx}: critic feedback delivered",
                    "data": {
                        "round": idx,
                        "speaker": "critic",
                        "node": "critic",
                        "snippet": _debate_snippet(critic_entries[idx - 1]),
                    },
                })

        if not await supabase_repository.write_attempt(session, "complete", {
            "result": result, "metrics": session["metrics"], "timeline": session["timeline"],
        }):
            raise asyncio.CancelledError
        await broadcast_to_session(session_id, {
            "type": "complete",
            "message": "Research complete! Paper is ready.",
            "data": {
                "paper_length": len(result["final_paper"]),
                "num_gaps": len(result["gaps"]),
                "num_references": len(result["bibliography"]),
                "node": "complete",
                "token_estimate": session.get("metrics", {}).get("token_estimate", 0),
                "debate_rounds": result.get("debate_rounds", 0),
                "verified_citations": result.get("verified_citations", 0),
                "format_compliance_score": (result.get("format_compliance", {}) or {}).get("score", 0.0),
            },
        })

    except asyncio.CancelledError:
        # HTTP cancellation already closed the attempt. On shutdown or lease loss
        # mark an otherwise active attempt interrupted, without reviving it.
        await supabase_repository.write_attempt(session, "error", {"error": "Worker interrupted. Retry research."})
        raise
    except Exception as exc:
        # Log the failure site without exception text that may contain user data.
        origin = exc.__traceback__
        while origin.tb_next:
            origin = origin.tb_next
        logger.error("Pipeline stopped (%s) at %s:%d", type(exc).__name__,
                     Path(origin.tb_frame.f_code.co_filename).name, origin.tb_lineno)
        message = "Research could not finish. Check available sources and retry."
        if isinstance(exc, NoOutcomeEvidence):
            message = "Only fictional or no-results material was found. Try a broader question or a PDF reporting findings."
        if await supabase_repository.write_attempt(session, "error", {"error": message}):
            await broadcast_to_session(session_id, {
                "type": "error", "message": message, "data": {"node": "error"},
            })
    finally:
        if budget_token is not None:
            deactivate_budget(budget_token)


async def _get_owned_session(session_id: str, user: AuthenticatedUser, *, fields: str = "*") -> dict[str, Any]:
    session = await supabase_repository.get_session(_safe_session_segment(session_id), user.id, fields=fields)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    return session


async def _enqueue(session_id: str, owner_id: str, record: dict | None = None, *, resume=False) -> None:
    attempt = await supabase_repository.enqueue(session_id, owner_id, record, resume=resume)
    errors = {
        "conflict": (409, "Only failed or cancelled sessions can be retried"),
        "documents": (409, "An uploaded document is no longer available"),
        "daily": (429, "Daily research limit reached"),
        "busy": (429, "Concurrent research limit reached"),
    }
    if attempt in errors:
        code, message = errors[attempt]
        raise HTTPException(status_code=code, detail=message)

    task = asyncio.create_task(_run_in_process_job(attempt, session_id, owner_id))
    _workers[attempt] = task

    def finished(done: asyncio.Task) -> None:
        _workers.pop(attempt, None)
        if not done.cancelled() and done.exception():
            logger.error("Worker failed to persist state (%s)", type(done.exception()).__name__)

    task.add_done_callback(finished)


@router.post("/start", response_model=StartResearchResponse)
async def start_research(
    request: StartResearchRequest,
    user: AuthenticatedUser = Depends(get_current_user),
) -> StartResearchResponse:
    if not request.topic.strip():
        raise HTTPException(status_code=400, detail="Topic cannot be empty")

    if request.uploaded_paper_ids:
        documents = await supabase_repository.get_documents(request.uploaded_paper_ids, user.id)
        if len(documents) != len(set(request.uploaded_paper_ids)):
            raise HTTPException(status_code=403, detail="One or more uploaded documents do not belong to you")
        if any(doc.get("status") != "ready" for doc in documents):
            raise HTTPException(status_code=409, detail="Uploaded documents are still processing or failed")

    session_id = str(uuid.uuid4())
    requested_rounds = (
        int(request.max_debate_rounds)
        if request.max_debate_rounds is not None
        else int(settings.max_debate_rounds)
    )
    controls = {
        "max_debate_rounds": max(0, min(5, requested_rounds)),
        "strict_mode": bool(request.strict_mode) if request.strict_mode is not None else bool(settings.strict_synthesis_mode),
        "paper_format": (request.paper_format or "academic").strip().lower(),
        "paper_type": (request.paper_type or "experimental").strip().lower(),
        "depth": request.depth or "standard",
        "year_from": request.year_from,
        "include_sources": request.include_sources or [],
        "exclude_sources": request.exclude_sources or [],
    }
    await _enqueue(session_id, user.id, {
        "topic": request.topic, "uploaded_paper_ids": request.uploaded_paper_ids, "controls": controls,
    })
    return StartResearchResponse(session_id=session_id, message="Research queued")


async def _run_in_process_job(job_id: str, session_id: str, owner_id: str) -> None:
    if not await supabase_repository.claim_job(job_id):
        return
    session = await supabase_repository.get_session(session_id, owner_id)
    if not session or session["attempt_id"] != job_id or session["status"] != "queued":
        return
    active_sessions[session_id] = session
    heartbeat = asyncio.create_task(_heartbeat(session, asyncio.current_task()))
    try:
        await run_research_pipeline(session_id, session["topic"], session["uploaded_paper_ids"], session["controls"])
    finally:
        heartbeat.cancel()
        await asyncio.gather(heartbeat, return_exceptions=True)
        if active_sessions.get(session_id) is session:
            active_sessions.pop(session_id, None)


@router.post("/{session_id}/cancel", response_model=SessionActionResponse)
async def cancel_session(session_id: str, user: AuthenticatedUser = Depends(get_current_user)):
    session = await _get_owned_session(session_id, user)
    if session["status"] != "cancelled":
        if not await supabase_repository.write_attempt(session, "cancelled"):
            raise HTTPException(status_code=409, detail="Session is no longer running")
        task = _workers.get(session["attempt_id"])
        if task:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await broadcast_to_session(session_id, {
            "type": "status", "message": "Research cancelled.", "data": {"node": "cancelled"},
        })
    return SessionActionResponse(session_id=session_id, status="cancelled", message="Research cancelled")


@router.post("/{session_id}/retry", response_model=SessionActionResponse)
async def retry_session(session_id: str, user: AuthenticatedUser = Depends(get_current_user)):
    await _get_owned_session(session_id, user)
    await _enqueue(session_id, user.id)
    return SessionActionResponse(session_id=session_id, status="queued", message="Retry queued")


@router.post("/{session_id}/resume", response_model=SessionActionResponse)
async def resume_session(session_id: str, user: AuthenticatedUser = Depends(get_current_user)):
    await _get_owned_session(session_id, user)
    await _enqueue(session_id, user.id, resume=True)
    return SessionActionResponse(session_id=session_id, status="queued", message="Resume queued")


@router.delete("/{session_id}", response_model=SessionActionResponse)
async def delete_session(session_id: str, user: AuthenticatedUser = Depends(get_current_user)):
    await _get_owned_session(session_id, user)
    if not await supabase_repository.delete_session(session_id, user.id):
        raise HTTPException(status_code=409, detail="Cancel running research before deleting it")
    for socket in ws_connections.pop(session_id, []):
        await socket.close()
    return SessionActionResponse(session_id=session_id, status="deleted", message="Session deleted")


@router.get("/{session_id}/status", response_model=SessionStatus)
async def get_session_status(
    session_id: str, user: AuthenticatedUser = Depends(get_current_user),
) -> SessionStatus:
    session = await _get_owned_session(session_id, user)
    return SessionStatus(
        session_id=session_id,
        status=session.get("status", "unknown"),
        current_step=session.get("current_step", "unknown"),
        paper_available=bool(session.get("result", {}).get("final_paper")),
    )


@router.post("/{session_id}/ws-ticket")
async def create_session_ws_ticket(
    session_id: str, user: AuthenticatedUser = Depends(get_current_user),
) -> dict[str, str]:
    """Return a 60-second HMAC ticket for WebSocket auth (never expose Supabase JWT in WS URL)."""
    await _get_owned_session(session_id, user, fields="id")
    return {"ticket": create_ws_ticket(user_id=user.id, session_id=session_id), "expires_in": "60"}


@router.get("/{session_id}/detail")
async def get_session_detail(
    session_id: str, user: AuthenticatedUser = Depends(get_current_user),
) -> dict[str, Any]:
    session = await _get_owned_session(
        session_id, user, fields="id,topic,status,current_step,started_at,finished_at,error,metrics,"
        "controls,uploaded_paper_ids,source_counts:result->source_counts,duplicate_clusters:result->duplicate_clusters",
    )
    metrics = session.get("metrics", {})
    return {
        "session_id": session_id,
        "topic": session.get("topic", ""),
        "status": session.get("status", "unknown"),
        "current_step": session.get("current_step", "unknown"),
        "started_at": session.get("started_at"),
        "finished_at": session.get("finished_at"),
        "elapsed_seconds": _session_elapsed_seconds(session),
        "source_counts": session.get("source_counts") or {},
        "duplicate_clusters": session.get("duplicate_clusters") or [],
        "error": session.get("error"),
        "error_badge": "none" if not session.get("error") else "present",
        "token_estimate": metrics.get("token_estimate", 0),
        "controls": session.get("controls", {}),
        "uploaded_paper_ids": session.get("uploaded_paper_ids", []),
        "resource_files": [],
    }


@router.get("/{session_id}/paper")
async def get_paper(
    session_id: str, user: AuthenticatedUser = Depends(get_current_user),
) -> dict[str, Any]:
    session = await _get_owned_session(session_id, user)
    if session.get("status") != "complete":
        raise HTTPException(status_code=400, detail=f"Session is {session.get('status')}, paper not ready")
    result = session.get("result", {})
    return {
        "session_id": session_id,
        "paper": str(result.get("final_paper", "") or ""),
        "analysis": str(result.get("research_analysis", "") or ""),
        "final_draft": str(result.get("final_draft", result.get("final_paper", "")) or ""),
        "gaps": result.get("gaps", []),
        "bibliography": result.get("bibliography", []),
        "debate_log": result.get("debate_log", []),
        "timeline": session.get("timeline", []),
        "cross_paper_analysis": result.get("cross_paper_analysis", {}),
        "gap_candidates": result.get("gap_candidates", []),
        "gap_critique": result.get("gap_critique", ""),
        "citation_quality": result.get("citation_quality", {}),
        "citation_verification": result.get("citation_verification", {}),
        "claim_to_evidence_map": result.get("claim_to_evidence_map", []),
        "source_counts": result.get("source_counts", {}),
        "duplicate_clusters": result.get("duplicate_clusters", []),
        "debate_rounds": result.get("debate_rounds", 0),
        "verified_citations": result.get("verified_citations", 0),
        "paper_format": result.get("paper_format", session.get("controls", {}).get("paper_format", "academic")),
        "format_compliance": result.get("format_compliance", {}),
    }


@router.get("/{session_id}/chat")
async def get_chat_history(
    session_id: str, user: AuthenticatedUser = Depends(get_current_user),
) -> dict[str, Any]:
    session = await _get_owned_session(session_id, user)
    return {"session_id": session_id, "history": session.get("chat_history", [])}


@router.post("/{session_id}/chat", response_model=ResearchChatResponse)
async def chat_with_research(
    session_id: str,
    request: ResearchChatRequest,
    user: AuthenticatedUser = Depends(get_current_user),
) -> ResearchChatResponse:
    await enforce_rate_limit(
        key=f"chat:{user.id}", limit=20, window_seconds=3600,
        message="Hourly research-chat limit reached",
    )
    session = await _get_owned_session(session_id, user)
    user_message = request.message.strip()
    if not user_message:
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    history = session.setdefault("chat_history", [])
    now_iso = datetime.now(timezone.utc).isoformat()
    history.append({"role": "user", "content": user_message, "timestamp": now_iso})

    recent_turns = history[-8:]
    conversation_text = "\n".join(
        f"{m.get('role', 'user').upper()}: {str(m.get('content', '')).strip()[:700]}"
        for m in recent_turns
        if str(m.get("content", "")).strip()
    )

    # RAG over uploaded documents via Supabase pgvector
    rag_context = ""
    uploaded_ids = session.get("uploaded_paper_ids", [])
    if uploaded_ids:
        chunks = await query_uploaded_documents(
            owner_id=user.id, document_ids=uploaded_ids, query=user_message, n_results=10,
        )
        supported = evidence_chunks(chunks)
        if len(supported) != len(chunks):
            rag_context = "Some uploads were excluded because they disclaim real results.\n"
        if supported:
            rag_context += "Relevant excerpts from uploaded documents:\n"
            for c in supported:
                rag_context += f"- {c['text']}\n"

    result = session.get("result", {}) or {}
    context_payload = {
        "topic": session.get("topic", ""),
        "status": session.get("status", "unknown"),
        "paper_ready": bool(result.get("final_paper")),
        "literature_review": str(result.get("literature_review", ""))[:5000],
        "analysis": str(result.get("research_analysis", ""))[:5000],
        "cross_paper_analysis": result.get("cross_paper_analysis", {}),
        "gaps": result.get("gaps", []),
        "source_counts": result.get("source_counts", {}),
        "format_compliance": result.get("format_compliance", {}),
    }

    system_prompt = (
        "You are ResearchAgent Discussion Assistant. You answer questions about the selected research session. "
        "Stay grounded in the provided session context and the relevant RAG document excerpts. Be concrete and analytical. "
        "If information is missing in session context, clearly say it is not available yet."
    )
    user_prompt = (
        "Session context:\n"
        f"{json.dumps(context_payload, ensure_ascii=False, indent=2)}\n\n"
        f"{rag_context}\n\n"
        "Recent conversation:\n"
        f"{conversation_text}\n\n"
        "User question:\n"
        f"{user_message}\n\n"
        "Respond with a practical, concise answer focused on this research."
    )

    answer = await llm_client.generate_with_system(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=0.3,
        max_output_tokens=1500,
    )
    cleaned_answer = (answer or "").strip() or "I could not generate a response for this question."
    history.append({
        "role": "assistant",
        "content": cleaned_answer,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    })
    if len(history) > 80:
        del history[: len(history) - 80]

    session["updated_at"] = datetime.now(timezone.utc).isoformat()
    await supabase_repository.save_chat(session_id, user.id, history)

    return ResearchChatResponse(
        session_id=session_id,
        answer=cleaned_answer,
        history=[
            ResearchChatMessage(
                role=str(m.get("role", "assistant")),
                content=str(m.get("content", "")),
                timestamp=str(m.get("timestamp", "")),
            )
            for m in history
        ],
    )


@router.get("/{session_id}/timeline")
async def get_timeline(
    session_id: str, user: AuthenticatedUser = Depends(get_current_user),
) -> dict[str, Any]:
    session = await _get_owned_session(session_id, user, fields="timeline")
    return {"session_id": session_id, "timeline": session.get("timeline", [])}


@router.get("/{session_id}/export")
async def export_session_bundle(
    session_id: str, user: AuthenticatedUser = Depends(get_current_user),
) -> dict[str, Any]:
    session = await _get_owned_session(session_id, user)
    if session.get("status") != "complete":
        raise HTTPException(status_code=400, detail="Session not complete")
    async with _export_slots:
        return await asyncio.to_thread(_build_export_bundle, session_id, session)


_export_slots = asyncio.Semaphore(2)


def _export_markdown(result: dict) -> str:
    """Recover citation keys from older drafts that stored only display numbers."""
    if result.get("source_markdown"):
        return result["source_markdown"]
    draft = result.get("final_draft") or result.get("final_paper")
    if not draft:
        raise ValueError("Missing manuscript")
    refs = result.get("bibliography")
    if not refs:
        return draft

    body = _strip_reference_tail(draft)
    keys = [str(ref.get("citation_key") or "").casefold() for ref in refs]
    if not all(keys) or len(set(keys)) != len(keys):
        raise ValueError("Missing or ambiguous citation keys")

    # The saved numbered list is an independent check on the bibliography order.
    # Never count its labels as citations or silently bind them to a different paper.
    tail = draft[len(body):]
    for label, entry in re.findall(r"^\[(\d+)\][ \t]+(.+)$", tail, re.MULTILINE):
        index = int(label) - 1
        if not 0 <= index < len(refs):
            raise ValueError("Unknown reference number")
        title = (refs[index].get("title") or "").strip().rstrip(".")
        if not title or title.casefold() not in entry.casefold():
            raise ValueError("Reference order does not match bibliography")
    # Older math cleanup stripped the star in e.g. "$$x^* = \arg\min_x ...$$".
    # Only restore an empty exponent at the start of an optimization equation.
    body = re.sub(r"(\${1,2}\s*(?:\\[A-Za-z]+|[A-Za-z])\^)(?=\s*=\s*\\arg\s*\\(?:min|max)(?![A-Za-z]))",
                  r"\1*", body)
    return _canonical_citations(body, refs)


def _render_download(session: dict, style: str, latex: bool) -> bytes:
    """Keep every intermediate file inside the worker's temporary directory."""
    import zipfile
    from app.services.document_qa import validate_and_repair_manuscript
    from app.services.latex_exporter import export_latex_bundle
    from app.services.manuscript_builder import build_semantic_manuscript

    result = session["result"]
    markdown = _export_markdown(result)
    with tempfile.TemporaryDirectory(prefix="delve_export_") as tmp:
        folder = Path(tmp)
        options = dict(
            topic=session["topic"], paper_format=style,
            paper_type=session["controls"].get("paper_type", "experimental"),
            resource_dir=folder, bibliography_data=result.get("bibliography", []),
        )
        if not latex:
            return generate_research_pdf(
                session_id=session["id"], final_markdown=markdown, analysis_markdown="",
                out_path=folder / "paper.pdf", **options,
            ).read_bytes()
        doc = build_semantic_manuscript(markdown=markdown, **options)
        doc, qa = validate_and_repair_manuscript(doc)
        if not qa.passed:
            raise ValueError("Unresolved source references")
        export_latex_bundle(doc, folder)
        with zipfile.ZipFile(folder / "paper.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            for name in ("main.tex", "refs.bib"):
                archive.write(folder / name, arcname=name)
        return (folder / "paper.zip").read_bytes()


async def _download(session_id: str, user: AuthenticatedUser, style: str | None, *, latex: bool):
    session = await _get_owned_session(session_id, user)
    if session["status"] != "complete":
        raise HTTPException(status_code=409, detail="Paper is not ready")
    await enforce_rate_limit(key=f"exports:{user.id}", limit=30, window_seconds=3600,
                             message="Hourly download limit reached")
    style = (style or session.get("controls", {}).get("paper_format") or "ieee").lower()
    if style not in {"ieee", "acm", "apa", "mla"}:
        style = "ieee"
    try:
        async with _export_slots:
            content = await asyncio.to_thread(_render_download, session, style, latex)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Check the manuscript and citation sources before exporting.") from exc
    except Exception as exc:
        logger.error("Export failed (%s)", type(exc).__name__)
        raise HTTPException(status_code=500, detail="Could not prepare the download") from exc
    ext = "zip" if latex else "pdf"
    return Response(content, media_type=f"application/{ext}", headers={
        "Content-Disposition": f'attachment; filename="paper-{style}.{ext}"',
        "Cache-Control": "private, no-store",
    })


@router.get("/{session_id}/paper.pdf")
async def download_paper_pdf(session_id: str, format: str | None = None,
                             user: AuthenticatedUser = Depends(get_current_user)):
    return await _download(session_id, user, format, latex=False)


@router.get("/{session_id}/latex")
async def download_paper_latex(session_id: str, format: str | None = None,
                               user: AuthenticatedUser = Depends(get_current_user)):
    return await _download(session_id, user, format, latex=True)


@router.get("/{session_id}/slides")
async def get_presentation_slides(
    session_id: str, user: AuthenticatedUser = Depends(get_current_user),
) -> None:
    await _get_owned_session(session_id, user)
    raise HTTPException(status_code=410, detail="Slides are temporarily disabled for security hardening")


@router.get("/sessions/list")
async def list_sessions(user: AuthenticatedUser = Depends(get_current_user),
                        limit: int = Query(30, ge=1, le=100), offset: int = Query(0, ge=0)) -> dict:
    sessions = []
    rows = await supabase_repository.list_sessions(user.id, limit + 1, offset)
    for data in rows[:limit]:
        sid = str(data["id"])
        effective_status = data["status"]
        sessions.append({
            "session_id": sid,
            "topic": data.get("topic", ""),
            "status": effective_status,
            "current_step": data.get("current_step", "unknown"),
            "created_at": data.get("started_at", ""),
            "updated_at": data.get("updated_at", ""),
            "token_estimate": data.get("metrics", {}).get("token_estimate", 0),
        })
    # DB already returns sessions ordered by updated_at DESC via PostgREST `order` param.
    return {"sessions": sessions, "has_more": len(rows) > limit}


@router.get("/quota")
async def get_quota(user: AuthenticatedUser = Depends(get_current_user)) -> dict[str, Any]:
    """Lifetime completions are unlimited. Admission limits still apply to starts."""
    try:
        counts = await supabase_repository.get_quota(user.id)
    except Exception as exc:
        raise HTTPException(503, "Paper count unavailable") from exc
    return {
        "papers_generated": counts.get("papers_generated", 0),
        "last_paper_at": counts.get("last_paper_at"),
        "papers_allowed": None, "papers_remaining": None,
        "has_quota": True, "unlimited": True,
    }

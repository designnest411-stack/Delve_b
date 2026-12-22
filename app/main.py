"""
ResearchAgent – Multi-Agent Deep Research System
═════════════════════════════════════════════════
Main FastAPI application with WebSocket support.

Endpoints:
  POST   /research/start          – Start a new research session
  GET    /research/{id}/status    – Get session status
  GET    /research/{id}/paper     – Get completed paper
  GET    /research/sessions/list  – List all sessions
  POST   /upload/pdf              – Upload a PDF for inclusion
  WS     /ws/{session_id}         – Live progress updates
  GET    /health                  – Health check
"""

import asyncio
import json
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import settings
from app.core.auth import verify_ws_ticket
from app.core.supabase import supabase_repository
from app.core.llm_client import llm_client
from app.api.routes.research import (
    router as research_router,
    ws_connections,
    shutdown_workers,
)
from app.api.routes.upload import router as upload_router

# ── Logging Setup ─────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(name)-25s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
for provider in ("httpx", "arxiv", "tavily"):
    logging.getLogger(provider).setLevel(logging.WARNING)
logger = logging.getLogger("research_agent.main")


def _validate_configuration() -> None:
    """Refuse to boot with missing security boundaries (production/staging only)."""
    if not settings.is_production:
        logger.info("APP_ENVIRONMENT=%s — skipping production configuration check", settings.app_environment)
        return
    required = {
        "GEMINI_API_KEY": settings.effective_gemini_api_key,
        "SUPABASE_URL": settings.supabase_url,
        "SUPABASE_SERVICE_ROLE_KEY": settings.supabase_service_role_key,
        "WS_TICKET_SECRET": settings.ws_ticket_secret,
    }
    missing = [name for name, value in required.items() if not value]
    if len(settings.ws_ticket_secret) < 32 and "WS_TICKET_SECRET" not in missing:
        missing.append("WS_TICKET_SECRET (32 or more characters)")
    if not settings.frontend_origins or "*" in settings.frontend_origins:
        missing.append("FRONTEND_ORIGINS (explicit browser origins)")
    if missing:
        raise RuntimeError(f"Deployment configuration is incomplete: {', '.join(missing)}")


# ── Lifecycle ─────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("=" * 60)
    logger.info("  ResearchAgent – Autonomous Multi-Agent Deep Research System")
    logger.info("=" * 60)
    _validate_configuration()

    app.state.database_ready = False
    app.state.model_ready = False

    async def monitor():
        while True:
            try:
                await supabase_repository.recover()
                app.state.database_ready = True
            except Exception:
                app.state.database_ready = False
                logger.warning("Database unavailable or pending migration")
            if app.state.database_ready:
                try:
                    await supabase_repository.expire_uploads()
                except Exception:
                    logger.warning("Document cleanup will retry")
            await asyncio.sleep(45)

    async def validate_model():
        while not app.state.model_ready:
            app.state.model_ready = await llm_client.validate_api_key()
            if not app.state.model_ready:
                await asyncio.sleep(120)

    tasks = [asyncio.create_task(monitor()), asyncio.create_task(validate_model())]
    try:
        yield
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    await shutdown_workers()
    await llm_client.close()
    logger.info("ResearchAgent shut down cleanly")


# ── FastAPI App ───────────────────────────────────────────────────────────

app = FastAPI(
    title="ResearchAgent API",
    description="Autonomous Multi-Agent Deep Research & Paper Drafting System",
    version="1.0.4",
    lifespan=lifespan,
)

class UploadSizeLimit:
    """Reject oversized bodies before multipart spooling, including chunked requests."""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"].rstrip("/") != "/upload/pdf":
            return await self.app(scope, receive, send)
        from starlette.responses import JSONResponse
        limit = settings.max_upload_bytes + 65536
        declared = dict(scope["headers"]).get(b"content-length", b"0")
        if not declared.isdigit() or len(declared) > 15 or int(declared) > limit:
            return await JSONResponse({"detail": "Upload too large"}, 413)(scope, receive, send)

        async def bounded():
            nonlocal limit
            message = await receive()
            limit -= len(message.get("body", b""))
            if limit < 0:
                raise HTTPException(413, detail="Upload too large")
            return message

        await self.app(scope, bounded, send)


app.add_middleware(UploadSizeLimit)

# ── CORS ──────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.frontend_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)


@app.middleware("http")
async def security_headers(request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; base-uri 'self'; frame-ancestors 'none'; object-src 'none'"
    )
    response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    return response


# ── Include Routers ───────────────────────────────────────────────────────
app.include_router(research_router)
app.include_router(upload_router)

@app.get("/")
async def root():
    return {
        "status": "online",
        "service": "ResearchAgent — Autonomous Multi-Agent Deep Research System",
        "version": app.version,
        "docs": "/docs",
    }


# ── WebSocket Endpoint ────────────────────────────────────────────────────

@app.websocket("/ws/{session_id}")
async def websocket_endpoint(websocket: WebSocket, session_id: str):
    """
    WebSocket endpoint for live research progress updates.

    Clients must include a short-lived ticket obtained from POST /research/{id}/ws-ticket.
    Messages sent by the server:
      {"type": "status",      "message": "..."}
      {"type": "paper_found", "data": {...}}
      {"type": "gap",         "data": {...}}
      {"type": "complete",    "message": "...", "data": {...}}
      {"type": "error",       "message": "..."}
      {"type": "heartbeat"}
    """
    origin = websocket.headers.get("origin")
    if origin and origin not in settings.frontend_origins:
        await websocket.close(code=4403)
        return
    await websocket.accept()
    try:
        ticket = await asyncio.wait_for(websocket.receive_text(), timeout=5)
        user = await verify_ws_ticket(ticket, session_id=session_id)
        session = await supabase_repository.get_session(session_id, user.id, fields="id")
        if not session:
            await websocket.close(code=4403)
            return
    except Exception:
        await websocket.close(code=4401)
        return

    logger.info("WebSocket connected: session=%s", session_id)

    if session_id not in ws_connections:
        ws_connections[session_id] = []
    ws_connections[session_id].append(websocket)

    try:
        await websocket.send_json({
            "type": "connected",
            "message": f"Connected to session {session_id}",
        })

        while True:
            try:
                data = await asyncio.wait_for(websocket.receive_text(), timeout=30.0)
                try:
                    msg = json.loads(data)
                    if msg.get("type") == "ping":
                        await websocket.send_json({"type": "pong"})
                except Exception:
                    pass
            except asyncio.TimeoutError:
                try:
                    await websocket.send_json({"type": "heartbeat"})
                except Exception:
                    break

    except WebSocketDisconnect:
        logger.info("WebSocket disconnected: session=%s", session_id)
    except Exception as e:
        logger.error("WebSocket error for session %s: %s", session_id, type(e).__name__)
    finally:
        if session_id in ws_connections and websocket in ws_connections[session_id]:
            ws_connections[session_id].remove(websocket)
            if not ws_connections[session_id]:
                ws_connections.pop(session_id, None)


# ── Health Check ──────────────────────────────────────────────────────────

@app.get("/ready")
async def ready():
    if not (getattr(app.state, "database_ready", False) and getattr(app.state, "model_ready", False)):
        raise HTTPException(status_code=503, detail="Research dependencies are unavailable")
    return {"status": "ready"}


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "service": "ResearchAgent",
        "version": app.version,
    }


# ── Main Entry Point ──────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=False,
        log_level="info",
    )

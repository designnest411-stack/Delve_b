"""Authentication and short-lived WebSocket tickets for hosted ResearchAgent."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import logging
import time
import uuid
from dataclasses import dataclass
from typing import Any

import httpx
import jwt
from fastapi import HTTPException, Request, status

from app.core.config import settings
from app.core.supabase import supabase_repository

logger = logging.getLogger("research_agent.auth")


@dataclass(frozen=True)
class AuthenticatedUser:
    id: str
    email: str | None = None


_jwks_cache: tuple[float, dict[str, Any]] | None = None
_JWKS_CACHE_SECONDS = 600
_jwks_lock = asyncio.Lock()


def _b64url_encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode("ascii")


def _b64url_decode(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


async def _get_jwks(kid: str) -> dict[str, Any]:
    async with _jwks_lock:
        now = time.time()
        if _jwks_cache and _jwks_cache[0] > now:
            expires, keys = _jwks_cache
            # Allow rotation on a cache miss, bounded even for unknown key IDs.
            if expires - now > _JWKS_CACHE_SECONDS - 30 or any(
                key.get("kid") == kid for key in keys.get("keys", [])
            ):
                return keys
        return await _fetch_jwks(now)


async def _fetch_jwks(now: float) -> dict[str, Any]:
    global _jwks_cache
    if not settings.supabase_url:
        raise HTTPException(status_code=503, detail="Authentication is not configured")
    async with httpx.AsyncClient(timeout=10.0) as client:
        response = await client.get(f"{settings.supabase_url.rstrip('/')}/auth/v1/.well-known/jwks.json")
        response.raise_for_status()
        payload = response.json()
    _jwks_cache = (now + _JWKS_CACHE_SECONDS, payload)
    return payload


async def _decode_access_token(token: str) -> dict[str, Any]:
    try:
        if not settings.supabase_url:
            raise jwt.InvalidTokenError("Missing authentication configuration")
        if settings.supabase_jwt_secret:
            key = settings.supabase_jwt_secret
            algorithm = "HS256"
        else:
            kid = jwt.get_unverified_header(token).get("kid")
            if not isinstance(kid, str) or not kid:
                raise jwt.InvalidTokenError("Missing signing key")
            jwks = await _get_jwks(kid)
            jwk = next((item for item in jwks.get("keys", []) if kid and item.get("kid") == kid), None)
            if not jwk or jwk.get("kty") not in {"EC", "RSA"}:
                raise jwt.InvalidTokenError("Signing key not found")
            algorithm = "ES256" if jwk["kty"] == "EC" else "RS256"
            if jwk.get("alg", algorithm) != algorithm or jwk.get("use", "sig") != "sig":
                raise jwt.InvalidTokenError("Unexpected signing key")
            key = jwt.PyJWK.from_dict(jwk, algorithm=algorithm).key
        return jwt.decode(
            token, key, algorithms=[algorithm],
            audience=settings.supabase_jwt_audience,
            issuer=settings.supabase_url.rstrip("/") + "/auth/v1",
            options={"require": ["sub", "iss", "exp", "aud"]},
        )
    except Exception as exc:
        logger.warning("Authentication rejected (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired access token",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


async def get_current_user(request: Request) -> AuthenticatedUser:
    """Validate a Supabase access token; never trust a client supplied user id."""
    header = request.headers.get("Authorization", "")
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
            headers={"WWW-Authenticate": "Bearer"},
        )
    claims = await _decode_access_token(token)
    subject = str(claims.get("sub", "")).strip()
    if not subject:
        raise HTTPException(status_code=401, detail="Access token has no subject")
    return AuthenticatedUser(id=subject, email=claims.get("email"))


def create_ws_ticket(*, user_id: str, session_id: str, ttl_seconds: int = 60) -> str:
    """Sign a short-lived ticket for the first socket message."""
    if not settings.ws_ticket_secret:
        raise HTTPException(status_code=503, detail="WebSocket authentication is not configured")
    payload = {
        "sub": user_id,
        "sid": session_id,
        "jti": str(uuid.uuid4()),
        "exp": int(time.time()) + ttl_seconds,
    }
    encoded = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signature = hmac.new(
        settings.ws_ticket_secret.encode("utf-8"), encoded.encode("ascii"), hashlib.sha256
    ).digest()
    return f"{encoded}.{_b64url_encode(signature)}"


async def verify_ws_ticket(ticket: str, *, session_id: str) -> AuthenticatedUser:
    if not settings.ws_ticket_secret:
        raise HTTPException(status_code=503, detail="WebSocket authentication is not configured")
    try:
        encoded, signature = ticket.split(".", 1)
        expected = hmac.new(
            settings.ws_ticket_secret.encode("utf-8"), encoded.encode("ascii"), hashlib.sha256
        ).digest()
        if not hmac.compare_digest(_b64url_decode(signature), expected):
            raise ValueError("Signature mismatch")
        payload = json.loads(_b64url_decode(encoded))
        if payload.get("sid") != session_id or int(payload.get("exp", 0)) < time.time():
            raise ValueError("Ticket expired or belongs to another session")
        user_id = str(payload.get("sub", "")).strip()
        if not user_id:
            raise ValueError("Ticket subject missing")
        if not await supabase_repository.consume_ticket(payload["jti"], payload["exp"]):
            raise ValueError("Ticket already used")
        return AuthenticatedUser(id=user_id)
    except (ValueError, TypeError, KeyError) as exc:
        raise HTTPException(status_code=401, detail="Invalid WebSocket ticket") from exc

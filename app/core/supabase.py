"""Small async Supabase REST/Storage adapter used by the FastAPI service."""

from __future__ import annotations

import logging
from typing import Any
from urllib.parse import quote
from datetime import datetime, timezone, timedelta

import httpx

from app.core.config import settings

logger = logging.getLogger("research_agent.supabase")


class SupabaseRepository:
    """Server-side-only data access. The service-role key never reaches clients."""

    async def consume_ticket(self, nonce: str, expiry: int) -> bool:
        return await self._rest("POST", "rpc/consume_ws_ticket",
                                payload={"p_nonce": nonce, "p_exp": expiry}) is True

    def _require_configured(self) -> None:
        if not settings.supabase_url or not settings.supabase_service_role_key:
            raise RuntimeError("Supabase server configuration is missing")

    def _headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        self._require_configured()
        return {
            "apikey": settings.supabase_service_role_key,
            "Authorization": f"Bearer {settings.supabase_service_role_key}",
            **(extra or {}),
        }

    async def _rest(
        self,
        method: str,
        table: str,
        *,
        params: dict[str, str] | None = None,
        payload: Any | None = None,
        prefer: str = "return=representation",
    ) -> Any:
        headers = self._headers({"Content-Type": "application/json", "Prefer": prefer})
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.request(
                method,
                f"{settings.supabase_rest_url}/{table}",
                params=params,
                headers=headers,
                json=payload,
            )
        if response.status_code >= 400:
            raise RuntimeError(f"Supabase {table} request failed ({response.status_code})")
        if not response.content:
            return []
        result = response.json()
        return result if result is not None else []

    async def enqueue(self, session_id: str, owner_id: str, record: dict | None = None,
                      *, resume: bool = False) -> str:
        return await self._rest("POST", "rpc/enqueue_research", payload={
            "p_id": session_id, "p_owner": owner_id, "p_record": record, "p_resume": resume,
            "p_parallel": settings.max_concurrent_jobs_per_user,
            "p_daily": settings.max_research_jobs_per_day,
        })

    async def write_attempt(self, session: dict, status: str, data: dict | None = None) -> bool:
        return await self._rest("POST", "rpc/write_research", payload={
            "p_id": session["id"], "p_owner": session["owner_id"],
            "p_attempt": session["attempt_id"], "p_status": status, "p_data": data,
        }) is True

    async def recover(self) -> None:
        await self._rest("POST", "rpc/recover_research", payload={})

    async def save_chat(self, session_id: str, owner_id: str, history: list) -> None:
        await self._rest("PATCH", "research_sessions",
                         params={"id": f"eq.{session_id}", "owner_id": f"eq.{owner_id}"},
                         payload={"chat_history": history[-100:]}, prefer="return=minimal")

    async def get_session(self, session_id: str, owner_id: str, *, fields: str = "*") -> dict[str, Any] | None:
        rows = await self._rest(
            "GET", "research_sessions",
            params={"id": f"eq.{session_id}", "owner_id": f"eq.{owner_id}", "select": fields},
        )
        return rows[0] if rows else None

    async def get_quota(self, owner_id: str) -> dict:
        rows = await self._rest("GET", "user_paper_quotas", params={
            "user_id": f"eq.{owner_id}", "select": "papers_generated,last_paper_at",
        })
        return rows[0] if rows else {}

    async def list_sessions(self, owner_id: str, limit: int = 31, offset: int = 0) -> list[dict[str, Any]]:
        return await self._rest(
            "GET", "research_sessions",
            params={
                "owner_id": f"eq.{owner_id}",
                "select": "id,owner_id,topic,status,current_step,metrics,started_at,updated_at,finished_at,error",
                "order": "updated_at.desc,id.asc", "limit": str(limit), "offset": str(offset),
            },
        )

    async def delete_session(self, session_id: str, owner_id: str) -> bool:
        rows = await self._rest(
            "DELETE", "research_sessions",
            params={"id": f"eq.{session_id}", "owner_id": f"eq.{owner_id}",
                    "status": "not.in.(queued,running)", "select": "id"},
        )
        return bool(rows)

    async def claim_job(self, job_id: str) -> dict[str, Any] | None:
        rows = await self._rest("POST", "rpc/claim_research_job", payload={"p_job_id": job_id})
        return rows[0] if rows else None

    async def insert_llm_usage(self, usage: dict[str, Any]) -> None:
        """Persist the measured usage returned by the LLM provider."""
        await self._rest("POST", "llm_usage", payload=usage, prefer="return=minimal")

    async def put_document(self, *, path: str, content: bytes, content_type: str) -> None:
        self._require_configured()
        safe_path = quote(path, safe="/")
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                f"{settings.supabase_storage_url}/object/{settings.supabase_storage_bucket}/{safe_path}",
                headers=self._headers({"Content-Type": content_type, "x-upsert": "true"}),
                content=content,
            )
        if response.status_code >= 400:
            raise RuntimeError(f"Supabase Storage upload failed ({response.status_code})")

    async def reserve_document(self, doc_id: str, owner: str, filename: str, size: int) -> bool:
        return await self._rest("POST", "rpc/reserve_document", payload={
            "p_id": doc_id, "p_owner": owner, "p_name": filename,
            "p_bytes": size, "p_limit": settings.max_documents_per_user,
        }) is True

    async def list_documents(self, owner: str) -> list[dict]:
        return await self._rest("GET", "research_documents", params={
            "owner_id": f"eq.{owner}", "status": "in.(ready,error,deleted)",
            "select": "id,filename,status,page_count", "order": "created_at.desc",
        })

    async def remove_document(self, doc_id: str, owner: str) -> str:
        state = await self._rest("POST", "rpc/detach_document",
                                 payload={"p_id": doc_id, "p_owner": owner})
        if state != "deleted":
            return state
        # Derive the object path from authenticated IDs, never mutable document metadata.
        path = f"{owner}/uploads/{doc_id}.pdf"
        async with httpx.AsyncClient(timeout=20) as client:
            response = await client.request(
                "DELETE", f"{settings.supabase_storage_url}/object/{settings.supabase_storage_bucket}",
                headers=self._headers(), json={"prefixes": [path]},
            )
            response.raise_for_status()
        await self._rest("DELETE", "research_documents",
                         params={"id": f"eq.{doc_id}", "owner_id": f"eq.{owner}", "status": "eq.deleted"},
                         prefer="return=minimal")
        return state

    async def expire_uploads(self) -> None:
        cutoff = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
        await self._rest("PATCH", "research_documents",
                         params={"status": "eq.processing", "created_at": f"lt.{cutoff}"},
                         payload={"status": "error"}, prefer="return=minimal")
        rows = await self._rest("GET", "research_documents", params={
            "status": "in.(deleted,error)", "select": "id,owner_id", "limit": "10",
        })
        for row in rows:
            await self.remove_document(row["id"], row["owner_id"])

    async def insert_document_chunks(self, chunks: list[dict[str, Any]]) -> None:
        # PostgREST accepts batch inserts; bounded chunks keep payloads friendly
        # to Supabase and avoid a huge single request for a long PDF.
        for start in range(0, len(chunks), 100):
            await self._rest(
                "POST", "document_chunks", payload=chunks[start:start + 100], prefer="return=minimal"
            )

    async def update_document(self, document_id: str, owner_id: str, values: dict[str, Any]) -> None:
        await self._rest(
            "PATCH", "research_documents",
            params={"id": f"eq.{document_id}", "owner_id": f"eq.{owner_id}"},
            payload=values, prefer="return=minimal",
        )

    async def get_documents(self, document_ids: list[str], owner_id: str) -> list[dict[str, Any]]:
        if not document_ids:
            return []
        return await self._rest(
            "GET", "research_documents",
            params={"id": f"in.({','.join(document_ids)})", "owner_id": f"eq.{owner_id}", "select": "*"},
        )

    async def match_document_chunks(
        self, *, owner_id: str, document_ids: list[str], embedding: list[float], n_results: int = 5
    ) -> list[dict[str, Any]]:
        if not document_ids:
            return []
        vector = "[" + ",".join(f"{value:.8f}" for value in embedding) + "]"
        return await self._rest(
            "POST", "rpc/match_document_chunks",
            payload={
                "p_owner_id": owner_id,
                "p_document_ids": document_ids,
                "p_query_embedding": vector,
                "p_match_count": n_results,
            },
        )


supabase_repository = SupabaseRepository()

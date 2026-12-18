"""
Delve PDF Upload Route
───────────────────────
POST /upload/pdf – Upload a PDF, extract text, chunk, embed, and store in Supabase pgvector.
"""

import asyncio
import logging
import uuid

from fastapi import APIRouter, Depends, File, UploadFile, HTTPException
from pydantic import BaseModel

from app.core.auth import AuthenticatedUser, get_current_user
from app.core.config import settings
from app.core.rate_limit import enforce_rate_limit
from app.core.supabase import supabase_repository
from app.services.upload_evidence import disclaims_results
from app.services.parsing import inspect_pdf, chunk_text
from app.services.vector_store import vector_store

logger = logging.getLogger("research_agent.api.upload")

router = APIRouter(prefix="/upload", tags=["upload"])
_processing = asyncio.Semaphore(1)
READ_CHUNK_BYTES = 1024 * 1024


class UploadResponse(BaseModel):
    file_id: str
    filename: str
    chunks_stored: int
    total_characters: int


@router.post("/pdf", response_model=UploadResponse)
async def upload_pdf(
    file: UploadFile = File(...),
    user: AuthenticatedUser = Depends(get_current_user),
):
    """
    Upload a PDF file.

    Extracts text, splits into overlapping chunks, and stores
    vector embeddings in Supabase pgvector for RAG retrieval during research.
    """
    # Validate file type
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted")

    await enforce_rate_limit(
        key=f"upload:{user.id}", limit=10, window_seconds=3600,
        message="Hourly upload limit reached",
    )
    if _processing.locked():
        # Multipart parsing already spooled the file. Wait without copying it into RAM.
        logger.debug("Waiting for PDF worker")
    async with _processing:
        return await _process(file, user)


async def _process(file: UploadFile, user: AuthenticatedUser):
    contents = bytearray()
    while True:
        chunk = await file.read(READ_CHUNK_BYTES)
        if not chunk:
            break
        if len(contents) + len(chunk) > settings.max_upload_bytes:
            raise HTTPException(status_code=400, detail="File too large for this deployment")
        contents.extend(chunk)

    if len(contents) == 0:
        raise HTTPException(status_code=400, detail="File is empty")
    if not bytes(contents[:5]).startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="File does not look like a PDF")

    # The document id is generated server-side and is never shared across users.
    file_id = str(uuid.uuid4())
    storage_path = f"{user.id}/uploads/{file_id}.pdf"

    if not await supabase_repository.reserve_document(file_id, user.id, file.filename[:255], len(contents)):
        raise HTTPException(status_code=429, detail="Delete a saved document before adding another")
    completed = False
    try:
        pages = await inspect_pdf(bytes(contents), settings.max_upload_pages, settings.max_extracted_text_bytes)
        context_only = disclaims_results(" ".join(pages))
        chunks = [(page, chunk) for page, text in enumerate(pages, 1) for chunk in chunk_text(text)]
        if not chunks:
            raise ValueError("No readable text in this PDF")
        await supabase_repository.put_document(
            path=storage_path, content=bytes(contents), content_type="application/pdf"
        )
        for start in range(0, len(chunks), 64):
            batch = chunks[start:start + 64]
            embeddings = await asyncio.to_thread(vector_store.embed, [text for _, text in batch])
            await supabase_repository.insert_document_chunks([
                {"document_id": file_id, "owner_id": user.id, "chunk_index": index,
                 "content": text, "metadata": {"filename": file.filename[:255], "page": page,
                                               "document_id": file_id, "context_only": context_only}, "embedding": vector}
                for index, ((page, text), vector) in enumerate(zip(batch, embeddings, strict=True), start)
            ])
        characters = sum(map(len, pages))
        await supabase_repository.update_document(file_id, user.id, {
            "status": "ready", "page_count": len(pages), "extracted_characters": characters,
        })
        completed = True
        return UploadResponse(file_id=file_id, filename=file.filename[:255],
                              chunks_stored=len(chunks), total_characters=characters)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="PDF unreadable or exceeds processing limits") from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail="PDF processing unavailable") from exc
    finally:
        if not completed:
            try:
                await supabase_repository.update_document(file_id, user.id, {"status": "error"})
                await supabase_repository.remove_document(file_id, user.id)
            except Exception:
                logger.warning("Upload cleanup pending")


@router.get("/documents")
async def list_documents(user: AuthenticatedUser = Depends(get_current_user)):
    return {"documents": await supabase_repository.list_documents(user.id)}


@router.delete("/documents/{doc_id}")
async def delete_document(doc_id: uuid.UUID, user: AuthenticatedUser = Depends(get_current_user)):
    try:
        state = await supabase_repository.remove_document(str(doc_id), user.id)
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Document cleanup pending. Retry deletion.") from exc
    if state == "missing":
        raise HTTPException(status_code=404, detail="Document not found")
    if state == "busy":
        raise HTTPException(status_code=409, detail="Cancel or finish active research before deleting this file")
    return {"status": "deleted"}

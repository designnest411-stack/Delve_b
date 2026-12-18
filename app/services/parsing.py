"""
ResearchAgent PDF Parsing Service
─────────────────────────────────
Extracts text from uploaded PDFs and splits into chunks.
"""

import logging
import io
import asyncio
import json
import sys
from pathlib import Path

from pypdf import PdfReader

logger = logging.getLogger("research_agent.parsing")

# ── Constants ─────────────────────────────────────────────────────────────
CHUNK_SIZE = 1000       # characters per chunk
CHUNK_OVERLAP = 200     # overlap between consecutive chunks


def _extract_pages(data: bytes, max_pages: int, max_bytes: int) -> list[str]:
    reader = PdfReader(io.BytesIO(data))
    if len(reader.pages) > max_pages:
        raise ValueError("Page limit exceeded")
    pages = []
    for page in reader.pages:
        text = (page.extract_text() or "").replace("\\x00", "")
        max_bytes -= len(text.encode())
        if max_bytes < 0:
            raise ValueError("Text limit exceeded")
        pages.append(text)
    return pages


async def inspect_pdf(data: bytes, max_pages: int, max_bytes: int) -> list[str]:
    """A stalled or memory-hungry parser must not take down the API process."""
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-I", str(Path(__file__).resolve()), str(max_pages), str(max_bytes),
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        output, _ = await asyncio.wait_for(process.communicate(data), 45)
    except asyncio.TimeoutError as exc:
        raise ValueError("PDF processing timed out") from exc
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
    if process.returncode:
        raise ValueError("Unreadable PDF or document processing limit exceeded")
    return json.loads(output)


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    Split text into overlapping chunks.

    Args:
        text: Full text to split.
        chunk_size: Target size for each chunk.
        overlap: Number of overlapping characters between chunks.

    Returns:
        List of text chunks.
    """
    if not 0 <= overlap < chunk_size // 2:
        raise ValueError("Invalid chunk overlap")
    if not text.strip():
        return []

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size

        # Try to break at a sentence boundary
        if end < len(text):
            # Look for a period, newline, or other break near the boundary
            for sep in [". ", ".\n", "\n\n", "\n", " "]:
                idx = text.rfind(sep, start + chunk_size // 2, end + 100)
                if idx != -1:
                    end = idx + len(sep)
                    break

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break
        start = end - overlap

    logger.info("Split text into %d chunks (size=%d, overlap=%d)", len(chunks), chunk_size, overlap)
    return chunks

if __name__ == "__main__":
    if sys.platform == "linux":
        import resource
        memory = 512 * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
        resource.setrlimit(resource.RLIMIT_CPU, (35, 35))
    pages = _extract_pages(sys.stdin.buffer.read(), int(sys.argv[1]), int(sys.argv[2]))
    sys.stdout.buffer.write(json.dumps(pages, ensure_ascii=False).encode())

"""Keep explicit demonstration material out of research results."""
import re
from typing import Any


class NoOutcomeEvidence(ValueError):
    """The only retrieved material explicitly disclaims real findings."""


_DISCLAIMER = re.compile(
    r"\b(?:fictional|synthetic|mock)\s+(?:qa\s+|test\s+)?(?:fixture|example study|demo document)\b"
    r"|\b(?:this|a)\s+(?:is (?:a )?)?fictional (?:study|example|trial)\b"
    r"|\b(?:study |trial )?protocol only\b"
    r"|\bno (?:participants,? (?:measurements? (?:or |and )?)?)?(?:real |actual |empirical |study )?"
    r"(?:results|outcomes|measurements) (?:are |were |have been )?(?:yet )?(?:reported|collected|available)\b"
    r"(?=\s*(?:[.!?]|$))",
    re.IGNORECASE,
)


def disclaims_results(text: str) -> bool:
    return bool(_DISCLAIMER.search(" ".join(text.split())))


def evidence_chunks(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # Older uploads lack a document-wide flag. Group their retrieved excerpts.
    def document(chunk):
        meta = chunk.get("metadata") or {}
        return meta.get("document_id") or meta.get("filename") or id(chunk)

    excluded = {
        document(chunk) for chunk in chunks
        if (chunk.get("metadata") or {}).get("context_only") or disclaims_results(chunk.get("text") or "")
    }
    return [chunk for chunk in chunks if document(chunk) not in excluded]

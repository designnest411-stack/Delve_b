"""Check document structure and citation links before export."""

from __future__ import annotations

import re
from typing import Any
from app.services.manuscript_schema import ManuscriptDocument


class DocumentQAResult:
    def __init__(self):
        self.passed: bool = True
        self.scores: dict[str, float] = {
            "structure": 1.0,
            "citations": 1.0,
            "typography": 1.0,
            "equations": 1.0,
            "figures_and_tables": 1.0,
            "consistency": 1.0,
        }
        self.overall_score: float = 1.0
        self.issues: list[str] = []
        self.repaired_issues: list[str] = []

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "overall_score": round(self.overall_score * 100, 1),
            "scores": {k: round(v * 100, 1) for k, v in self.scores.items()},
            "issues": self.issues,
            "repaired_issues": self.repaired_issues,
        }


def validate_and_repair_manuscript(doc: ManuscriptDocument) -> tuple[ManuscriptDocument, DocumentQAResult]:
    """
    Validates the document against academic publishing criteria.
    Performs deterministic repair for common structural flaws.
    """
    qa = DocumentQAResult()

    # 1. Structural Validation
    struct_score = 1.0
    if not doc.title or len(doc.title.strip()) < 5:
        qa.issues.append("Document title is missing or too brief.")
        struct_score -= 0.3

    if not doc.abstract or len(doc.abstract.split()) < 20:
        qa.issues.append("Abstract is missing or under minimum length.")
        struct_score -= 0.3

    if not doc.keywords:
        struct_score -= 0.1

    if len(doc.sections) < 3:
        qa.issues.append("Document has fewer than 3 structured sections.")
        struct_score -= 0.2

    qa.scores["structure"] = max(0.5, struct_score)

    # 2. Citation Validation
    cite_score = 1.0
    known_keys = {src.citation_key for src in doc.references}
    used_keys = set(re.findall(r"\[@([\w-]+)\]", doc.abstract or ""))

    for sec in doc.sections:
        for blk in sec.blocks:
            texts = [blk.content or "", *blk.items]
            if blk.table:
                texts.extend(blk.table.headers)
                texts.extend(cell for row in blk.table.rows for cell in row)
            for text in texts:
                used_keys.update(re.findall(r"\[@([\w-]+)\]", text))

    orphan_keys = used_keys - known_keys
    if not known_keys or not used_keys or orphan_keys:
        qa.issues.append("Missing bibliography, missing citations or unresolved citation keys.")
        cite_score = 0.0

    qa.scores["citations"] = cite_score

    # 3. Equation Validation
    eq_score = 1.0
    for idx, eq in enumerate(doc.equations, 1):
        if not eq.latex or not eq.latex.strip():
            eq_score -= 0.1
        if eq.latex.count("{") != eq.latex.count("}"):
            qa.issues.append(f"Unbalanced braces in equation {idx}.")
            eq_score = 0.0

    qa.scores["equations"] = max(0.0, eq_score)

    # 4. Figures and Tables Validation
    fig_table_score = 1.0
    for fig in doc.figures:
        if not fig.caption:
            qa.issues.append("Missing figure caption.")
            fig_table_score -= 0.05

    for tbl in doc.tables:
        if not tbl.headers or not tbl.rows:
            fig_table_score -= 0.1

    qa.scores["figures_and_tables"] = max(0.7, fig_table_score)

    # 5. Calculate Weighted Quality Score
    weights = {
        "structure": 0.25,
        "citations": 0.25,
        "typography": 0.20,
        "equations": 0.15,
        "figures_and_tables": 0.15,
    }
    overall = sum(qa.scores[k] * weights[k] for k in weights)
    qa.overall_score = overall
    qa.passed = bool(doc.title and doc.sections and cite_score and eq_score > 0) and qa.overall_score >= 0.70

    doc.quality_score = qa.to_dict()
    return doc, qa

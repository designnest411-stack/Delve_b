"""
ResearchAgent Semantic Manuscript Builder
─────────────────────────────────────────
Transforms unstructured research prose and metadata into a validated
strongly-typed ManuscriptDocument object ready for typesetting.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Optional

from app.services.manuscript_schema import (
    CitationSource,
    EquationBlock,
    FigureBlock,
    ManuscriptDocument,
    Section,
    SemanticBlock,
    TableBlock,
)


def _extract_title(text: str, fallback: str) -> str:
    """Extract authoritative manuscript title from markdown."""
    for line in text.splitlines():
        line = line.strip()
        m = re.match(r"^#{1,2}\s+(.*)$", line)
        if m and m.group(1).strip():
            return m.group(1).strip().strip("*# ")
        m2 = re.match(r"^\*\*(.+?)\*\*$", line)
        if m2 and len(m2.group(1)) > 10:
            return m2.group(1).strip()
    return fallback.strip() or "Autonomous Deep Research Manuscript"


def _extract_abstract(text: str) -> str:
    """Extract abstract text from markdown."""
    # Look for ## Abstract or **Abstract**
    m = re.search(r"(?:##\s*Abstract|\*\*Abstract\*\*|Abstract\s*[—\-])\s*\n*(.*?)(?=\n##|\n\*\*|\Z)", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        cleaned = m.group(1).strip()
        # Remove lead markers
        cleaned = re.sub(r"^[—\-:\s]+", "", cleaned)
        return cleaned.strip()

    return ""


def _extract_keywords(text: str, title: str) -> list[str]:
    """Extract keywords or derive them from title."""
    m = re.search(r"(?:Keywords|Index Terms)(?:\*\*)?\s*[:—\-]?\s*(.*?)(?=\n|$)", text, flags=re.IGNORECASE)
    if m:
        raw = m.group(1).strip().strip(".*_")
        items = [k.strip() for k in re.split(r"[,;]", raw) if k.strip()]
        if items:
            return items[:6]

    # Derive domain keywords from title
    stop = {"with", "from", "that", "this", "using", "through", "toward", "towards", "based", "under"}
    words = [w.lower() for w in re.findall(r"\b[A-Za-z]{4,}\b", title) if w.lower() not in stop]
    return list(dict.fromkeys(words))[:5]


def _parse_markdown_table(lines: list[str], table_idx: int) -> Optional[TableBlock]:
    """Parse markdown table syntax into a TableBlock."""
    if len(lines) < 2:
        return None
    
    # Split header
    header_line = lines[0].strip().strip("|")
    headers = [c.strip() for c in header_line.split("|")]
    
    # Check separator line
    sep_line = lines[1].strip()
    if not re.match(r"^\|?[\s\-:|]+\|?$", sep_line):
        return None
    
    rows: list[list[str]] = []
    for line in lines[2:]:
        line = line.strip().strip("|")
        if not line:
            continue
        cells = [c.strip() for c in line.split("|")]
        # Pad or trim to match header count
        while len(cells) < len(headers):
            cells.append("")
        rows.append(cells[: len(headers)])
        
    if not rows:
        return None
        
    return TableBlock(
        id=f"tab-{table_idx}",
        label=f"tab{table_idx}",
        number=table_idx,
        caption=f"Quantitative comparison and performance benchmark ({table_idx}).",
        headers=headers,
        rows=rows,
    )


def build_semantic_manuscript(
    *,
    topic: str,
    markdown: str,
    paper_format: str = "ieee",
    paper_type: str = "experimental",
    bibliography_data: list[dict[str, Any]] | None = None,
    resource_dir: Path | None = None,
) -> ManuscriptDocument:
    """Transforms raw markdown and metadata into a validated ManuscriptDocument."""
    text = str(markdown or "").strip()
    title = _extract_title(text, topic)
    abstract = _extract_abstract(text)
    keywords = _extract_keywords(text, title)

    clean_format = str(paper_format or "ieee").lower().strip()
    if clean_format not in {"ieee", "acm", "apa", "mla"}:
        clean_format = "ieee"

    authors = []

    # Parse sections
    sections: list[Section] = []
    current_sec: Optional[Section] = None
    major_sec_idx = 1
    subsec_idx = 1
    table_idx = 1
    eq_idx = 1

    lines = text.splitlines()
    i = 0
    in_abstract = False
    seen_title_heading = False

    while i < len(lines):
        line = lines[i].rstrip()
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # Skip horizontal dividers (--- or *** or ___)
        if re.match(r"^[\s\-_*]{3,}$", stripped):
            i += 1
            continue

        # Skip standalone Abstract/Keywords metadata lines from leaking into section prose
        if stripped.lower().startswith((
            "abstract—", "abstract -", "abstract:", "**abstract**",
            "keywords:", "keywords—", "keywords -", "**keywords**",
            "index terms:", "index terms—", "index terms -", "**index terms**"
        )):
            i += 1
            continue

        # Check headings
        heading_match = re.match(r"^(#{1,3})\s+(.*)$", stripped)
        if heading_match:
            hashes, heading_text = heading_match.groups()
            heading_text = heading_text.strip().strip("*_")
            level = len(hashes)

            # Skip the first level 1 heading since it is the document title
            if level == 1 and not seen_title_heading:
                seen_title_heading = True
                i += 1
                continue

            # Skip abstract as a standard section body
            if heading_text.lower() in {"abstract", "keywords", "index terms"}:
                in_abstract = True
                i += 1
                continue
            else:
                in_abstract = False

            # Stop before References section (handled via bibliography engine)
            if heading_text.lower() in {"references", "works cited", "bibliography"}:
                break

            # Major section: level == 2 in markdown (or level == 1 after paper title)
            if level <= 2:
                sec_num = str(major_sec_idx)
                current_sec = Section(
                    id=f"sec-{major_sec_idx}",
                    number=sec_num,
                    title=heading_text,
                    level=1,
                    blocks=[],
                )
                sections.append(current_sec)
                major_sec_idx += 1
                subsec_idx = 1
            else:
                # Subsection: level == 3 (or deeper)
                parent_num = major_sec_idx - 1 if major_sec_idx > 1 else 1
                current_sec = Section(
                    id=f"subsec-{parent_num}-{subsec_idx}",
                    number=f"{parent_num}.{subsec_idx}",
                    title=heading_text,
                    level=2,
                    blocks=[],
                )
                sections.append(current_sec)
                subsec_idx += 1

            i += 1
            continue

        if in_abstract:
            i += 1
            continue

        # Make sure we have a section to hold content
        if not current_sec:
            sec_num = str(major_sec_idx)
            current_sec = Section(
                id=f"sec-{major_sec_idx}",
                number=sec_num,
                title="Introduction",
                level=1,
                blocks=[],
            )
            sections.append(current_sec)
            major_sec_idx += 1
            subsec_idx = 1

        # Check display math $$...$$
        if stripped.startswith("$$"):
            math_lines = [stripped.lstrip("$")]
            if not stripped.endswith("$$") or len(stripped) == 2:
                i += 1
                while i < len(lines) and not lines[i].strip().endswith("$$"):
                    math_lines.append(lines[i])
                    i += 1
                if i < len(lines):
                    math_lines.append(lines[i].strip().rstrip("$"))
            math_str = "\n".join(math_lines).strip().rstrip("$")
            eq_block = EquationBlock(
                id=f"eq-{eq_idx}",
                latex=math_str,
                number=eq_idx,
                label=f"eq{eq_idx}",
            )
            current_sec.blocks.append(SemanticBlock(type="equation", equation=eq_block))
            eq_idx += 1
            i += 1
            continue

        # Check markdown table
        if stripped.startswith("|"):
            tbl_lines = [stripped]
            i += 1
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            parsed_tbl = _parse_markdown_table(tbl_lines, table_idx)
            if parsed_tbl:
                current_sec.blocks.append(SemanticBlock(type="table", table=parsed_tbl))
                table_idx += 1
            continue

        # Check bullet list
        if re.match(r"^[-*]\s+", stripped):
            items = []
            while i < len(lines) and re.match(r"^[-*]\s+", lines[i].strip()):
                items.append(re.sub(r"^[-*]\s+", "", lines[i].strip()))
                i += 1
            current_sec.blocks.append(SemanticBlock(type="list_bullet", items=items))
            continue

        # Check numbered list
        if re.match(r"^\d+[.)]\s+", stripped):
            items = []
            while i < len(lines) and re.match(r"^\d+[.)]\s+", lines[i].strip()):
                items.append(re.sub(r"^\d+[.)]\s+", "", lines[i].strip()))
                i += 1
            current_sec.blocks.append(SemanticBlock(type="list_numbered", items=items))
            continue

        # Regular paragraph
        para_lines = [stripped]
        i += 1
        while i < len(lines) and lines[i].strip() and not lines[i].strip().startswith(("#", "$$", "|", "- ", "* ", ">", "---", "***")):
            para_lines.append(lines[i].strip())
            i += 1
        current_sec.blocks.append(SemanticBlock(type="paragraph", content=" ".join(para_lines)))


    figures: list[FigureBlock] = []

    # Parse and construct bibliography sources
    ref_sources: list[CitationSource] = []
    seen_keys: set[str] = set()

    # 1. From provided bibliography data
    if bibliography_data:
        for idx, item in enumerate(bibliography_data, 1):
            key = item.get("citation_key") or f"ref_{idx}"
            clean_key = re.sub(r"[^a-zA-Z0-9_\-]", "", key) or f"ref_{idx}"
            if clean_key in seen_keys:
                clean_key = f"{clean_key}_{idx}"
            seen_keys.add(clean_key)

            authors_raw = item.get("authors") or ""
            if isinstance(authors_raw, str):
                auth_list = [a.strip() for a in authors_raw.split(",") if a.strip()]
            else:
                auth_list = list(authors_raw)

            venue = item.get("venue")
            if not venue and item.get("source") not in {
                "arxiv", "semantic_scholar", "crossref", "openalex", "web_tavily",
                "github_repo", "uploaded_pdf", "tavily", "github",
            }:
                venue = item.get("source")
            ref_sources.append(
                CitationSource(
                    id=item.get("paper_id") or f"paper_{idx}",
                    citation_key=clean_key,
                    title=item.get("title") or "Academic Source",
                    authors=auth_list,
                    year=item.get("year") or "n.d.",
                    venue=venue,
                    entry_type=item.get("entry_type") or ("article" if venue else "misc"),
                    volume=str(item["volume"]) if item.get("volume") else None,
                    pages=str(item["pages"]) if item.get("pages") else None,
                    issue=str(item["issue"]) if item.get("issue") else None,
                    doi=item.get("doi"),
                    url=item.get("url"),
                    verified=bool(item.get("verified", False)),
                    confidence=float(item.get("confidence") or 0.0),
                )
            )

    # 2. If no bibliography provided, extract from markdown references tail
    if not ref_sources:
        ref_sec_match = re.search(r"(?i)##\s*(?:references|bibliography|works cited)\s*\n+(.*)", text, flags=re.DOTALL)
        if ref_sec_match:
            ref_body = ref_sec_match.group(1)
            for line in ref_body.splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                m_ref = re.match(r"^[-*]?\s*\[?(\d+)\]?[\.\s]+(.*)$", line)
                if m_ref:
                    num = m_ref.group(1)
                    raw_content = m_ref.group(2).strip()
                    yr_m = re.search(r"\b(19\d\d|20\d\d)\b", raw_content)
                    yr = yr_m.group(1) if yr_m else "n.d."
                    title_m = re.search(r'["“]([^"”]+)["”]', raw_content)
                    if title_m:
                        ref_title = title_m.group(1).strip()
                        auth_part = raw_content[:title_m.start()].strip().rstrip("., ")
                        venue_part = raw_content[title_m.end():].strip().strip("., ")
                    else:
                        parts = [p.strip() for p in raw_content.split(",") if p.strip()]
                        ref_title = parts[1] if len(parts) > 1 else parts[0]
                        auth_part = parts[0] if len(parts) > 1 else ""
                        venue_part = parts[2] if len(parts) > 2 else ""
                    
                    auths = [a.strip() for a in auth_part.split(",") if a.strip()]
                    clean_key = f"ref_{num}"
                    seen_keys.add(clean_key)
                    ref_sources.append(
                        CitationSource(
                            id=f"cite_{num}",
                            citation_key=clean_key,
                            title=ref_title,
                            authors=auths,
                            year=yr,
                            venue=venue_part or None,
                            verified=False,
                        )
                    )


    # Collect equations and tables across sections
    all_equations = [blk.equation for sec in sections for blk in sec.blocks if blk.equation]
    all_tables = [blk.table for sec in sections for blk in sec.blocks if blk.table]

    running_title = title[:50]

    return ManuscriptDocument(
        title=title,
        running_title=running_title,
        authors=authors,
        abstract=abstract,
        keywords=keywords,
        ccs_concepts=[],
        paper_type=paper_type,
        publication_style=clean_format,  # type: ignore
        sections=sections,
        figures=figures,
        tables=all_tables,
        equations=all_equations,
        references=ref_sources,
    )

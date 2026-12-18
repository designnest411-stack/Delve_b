import unittest
from unittest.mock import AsyncMock, patch

from app.core import agents
from app.services.document_qa import validate_and_repair_manuscript
from app.services.manuscript_builder import build_semantic_manuscript


class IntegrityTests(unittest.IsolatedAsyncioTestCase):
    async def test_uploaded_only(self):
        state = {"retrieved_papers": [], "vector_results": [
            {"text": "Measured outcome", "metadata": {"filename": "original.pdf", "page": 2}}
        ]}
        result = await agents.summarizer_node(state, {})
        self.assertIn("Measured outcome", str(result["paper_summaries"]))
        self.assertIn("original.pdf", str(result["paper_summaries"]))

    async def test_no_results_disclaimer_applies_to_whole_document(self):
        chunks = [
            {"text": "The primary outcome is recall after seven days.", "metadata": {"document_id": "demo"}},
            {"text": "No participants, measurements or real results are reported.", "metadata": {"document_id": "demo"}},
            {"text": "Proposed outcomes", "metadata": {"document_id": "fixture", "context_only": True}},
        ]
        with self.assertRaises(agents.NoOutcomeEvidence):
            await agents.summarizer_node({"vector_results": chunks}, {})
        chunks.append({"text": "The team reported a measured outcome.", "metadata": {"document_id": "study"}})
        result = await agents.summarizer_node({"vector_results": chunks}, {})
        self.assertEqual(len(result["paper_summaries"]), 1)
        self.assertIn("measured outcome", str(result["paper_summaries"]))

    async def test_draft_keeps_key_identity_and_disambiguates(self):
        state = {"topic": "Topic", "paper_format": "ieee", "paper_type": "survey",
                 "paper_summaries": {
                     "A": {"title": "Zeta", "authors": "A Smith", "year": "2020"},
                     "B": {"title": "Alpha", "authors": "A Smith", "year": "2020"},
                 }}
        draft = "# Review\n\n" + "\n\n".join(
            f"## {n}. Findings\n\nZeta [1] and Alpha [@smith2020_2] differ." for n in range(1, 10)
        )
        with patch.object(agents, "_generate_final_paper", AsyncMock(return_value=draft)) as writer:
            result = await agents.paper_architect_node(state, {})
        self.assertEqual(result["bibliography"][0]["title"], "Zeta")
        self.assertIn("smith2020_2", writer.await_args.kwargs["citation_text"])
        self.assertIn("Zeta [1] and Alpha [2]", result["final_paper_markdown"])
        self.assertIn("Zeta [@smith2020]", result["source_markdown"])

    def test_no_phantom_source_or_false_repair(self):
        doc = build_semantic_manuscript(topic="Urban trees", markdown="# Urban trees\n\n## Methods\n\nUnknown [@missing].",
                                        paper_format="ieee", bibliography_data=[])
        _, qa = validate_and_repair_manuscript(doc)
        self.assertEqual(doc.references, [])
        self.assertFalse(qa.passed)
        self.assertNotIn("Resolved orphan", str(qa.repaired_issues))

    def test_math_and_missing_key(self):
        self.assertEqual(agents._normalize_latex_math("$D^*$"), "$D^*$")
        with self.assertRaises(ValueError):
            agents._normalize_citations_for_format("Unsupported [@missing]", "ieee", [])

    async def test_paper_types_and_citations_survive_author_date_rendering(self):
        draft = "# Review\n\n" + "\n\n".join(
            f"## {n}. Findings\n\nThis study measures a specific outcome under controlled conditions [@smith2020]."
            for n in range(1, 10)
        )
        draft += "\n\n## References\n\nThe following long reference should never appear as a claim [@smith2020]."
        prompts = set()
        for kind in ("survey", "system", "experimental", "position"):
            state = {"topic": "Topic", "paper_format": "apa", "paper_type": kind,
                     "paper_summaries": {"A": {"title": "Study", "authors": "A Smith", "year": "2020"}}}
            with patch.object(agents, "_generate_final_paper", AsyncMock(return_value=draft)) as writer:
                result = await agents.paper_architect_node(state, {})
            prompts.add(writer.await_args.kwargs["citation_text"])
            self.assertIn("(Smith, 2020)", result["final_paper_markdown"])
            claims = result["claim_to_evidence_map"]
            self.assertTrue(claims)
            self.assertTrue(all(c["paper_id"] == "A" and "long reference" not in c["claim"] for c in claims))
        self.assertEqual(4, len(prompts))

    def test_undated_upload_does_not_invent_metadata(self):
        from app.services.citation_engine import generate_bibtex_database
        sources = [{"title": "Records, page 3", "source": "uploaded_pdf", "year": "", "authors": "",
                    "citation_key": "unknownnd"}]
        references = agents._render_references_section("ieee", sources)
        self.assertIn("Author not listed", references)
        self.assertIn("n.d.", references)
        doc = build_semantic_manuscript(topic="Records", markdown="# Records", bibliography_data=sources)
        bib = generate_bibtex_database(doc.references)
        self.assertIn("@misc{unknownnd", bib)
        self.assertNotIn("author =", bib)
        self.assertNotIn("journal =", bib)
        self.assertNotIn("year =", bib)

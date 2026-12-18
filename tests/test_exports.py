import io
import re
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from pypdf import PdfReader

from app.api.routes.research import _render_download
from app.core.agents import _canonical_citations
from test_generate_four_papers import BIBLIOGRAPHY, MANUSCRIPT_MARKDOWN, TOPIC


class ExportTests(unittest.TestCase):
    def test_downloads_use_real_sources_and_clean_up(self):
        session = {"id": "test", "controls": {}, "topic": TOPIC, "result": {
            "source_markdown": _canonical_citations(MANUSCRIPT_MARKDOWN, BIBLIOGRAPHY),
            "bibliography": BIBLIOGRAPHY,
        }}
        with tempfile.TemporaryDirectory() as tmp, patch("tempfile.tempdir", tmp):
            for style in ("ieee", "acm", "apa", "mla"):
                with self.subTest(style=style):
                    pdf = PdfReader(io.BytesIO(_render_download(session, style, False)))
                    text = "".join(page.extract_text() for page in pdf.pages).lower()
                    self.assertTrue("references" in text or "works cited" in text)
                    self.assertNotIn("academic synthesis conference", text)
                    with zipfile.ZipFile(io.BytesIO(_render_download(session, style, True))) as bundle:
                        self.assertEqual(sorted(bundle.namelist()), ["main.tex", "refs.bib"])
                        tex = bundle.read("main.tex").decode()
                        self.assertIn(r"\begin{tabular}", tex)
                        self.assertIn(r"\cite{lewis2020rag}", tex)
                        self.assertIn(r"\mathcal{D}^*", tex)
                        self.assertIn("Pass@1", tex)
                        self.assertIn(r"22.2\%", tex)
                    self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_fallback_retains_bibliography(self):
        session = {"id": "test", "controls": {}, "topic": TOPIC, "result": {
            "source_markdown": _canonical_citations(MANUSCRIPT_MARKDOWN, BIBLIOGRAPHY),
            "bibliography": BIBLIOGRAPHY,
        }}
        with patch("app.services.typst_renderer.compile_manuscript_to_pdf", side_effect=RuntimeError()):
            pdf = PdfReader(io.BytesIO(_render_download(session, "ieee", False)))
        text = " ".join(page.extract_text() for page in pdf.pages)
        self.assertIn("References", text)
        self.assertIn("Lewis", text)
        self.assertNotIn("[@lewis2020rag]", text)

    def test_undated_uploads_use_styled_renderer(self):
        bibliography = [dict(row, source="uploaded_pdf", title=f"Document page {i}",
                             authors="", year="", url="", doi="")
                        for i, row in enumerate(BIBLIOGRAPHY, 1)]
        session = {"id": "test", "controls": {}, "topic": TOPIC, "result": {
            "source_markdown": _canonical_citations(MANUSCRIPT_MARKDOWN, bibliography),
            "bibliography": bibliography,
        }}
        with patch("app.services.pdf_export._build_styles", side_effect=AssertionError("Unexpected fallback")):
            for style in ("ieee", "acm", "apa", "mla"):
                with self.subTest(style=style):
                    pdf = PdfReader(io.BytesIO(_render_download(session, style, False)))
                    text = "".join(page.extract_text() for page in pdf.pages)
                    self.assertIn("document page", text.lower())
                    self.assertNotIn("[@", text)

    def test_anonymous_keys_and_punctuation_are_tex_safe(self):
        keys = ["unknownnd_2", "unknownnd2", "delvekey" + "unknownnd_2".encode().hex()]
        refs = [dict(BIBLIOGRAPHY[0], paper_id=str(i), title=f"Reader’s page {i}",
                     year="", authors="", citation_key=key, url="", doi="") for i, key in enumerate(keys)]
        session = {"id": "test", "controls": {}, "topic": TOPIC, "result": {
            "source_markdown": "# Study\n\n## Methods\n\nReader’s notes " + " ".join(f"[@{k}]" for k in keys),
            "bibliography": refs,
        }}
        for style in ("acm", "apa"):
            with zipfile.ZipFile(io.BytesIO(_render_download(session, style, True))) as bundle:
                tex = bundle.read("main.tex").decode()
                bib = bundle.read("refs.bib").decode()
                self.assertNotIn("’", tex + bib)
                self.assertNotIn("unknownnd_2", tex + bib)
                citations = re.findall(r"\\cite\{([a-z0-9]+)\}", tex)
                self.assertEqual(len(set(citations)), 3)
                for key in citations:
                    self.assertIn("{" + key + ",", bib)

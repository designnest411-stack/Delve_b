import unittest
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import httpx

from app.api.routes import upload
from app.core.auth import AuthenticatedUser, get_current_user
from app.core.config import settings
from app.main import app
from app.services.parsing import chunk_text


class UploadTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.owner = str(uuid4())
        app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(self.owner)
        self.addCleanup(app.dependency_overrides.pop, get_current_user)
        self.repo = AsyncMock()
        self.enterContext(patch.object(upload, "supabase_repository", self.repo))
        self.client = await self.enterAsyncContext(httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ))

    async def test_failed_upload_releases_reservation(self):
        response = await self.client.post("/upload/pdf", files={"file": ("broken.pdf", b"%PDF-broken")})
        self.assertEqual(400, response.status_code)
        doc_id = self.repo.reserve_document.await_args.args[0]
        self.repo.put_document.assert_not_awaited()
        self.repo.remove_document.assert_awaited_once_with(doc_id, self.owner)

    async def test_processing_preserves_owner_and_page(self):
        with patch.object(upload, "inspect_pdf", AsyncMock(return_value=["", "text"])), \
                patch.object(upload.vector_store, "embed", return_value=[[0.1] * 384]):
            response = await self.client.post("/upload/pdf", files={"file": ("book.pdf", b"%PDF-test")})
        self.assertEqual(200, response.status_code)
        chunk = self.repo.insert_document_chunks.await_args.args[0][0]
        self.assertEqual(self.owner, chunk["owner_id"])
        self.assertEqual(2, chunk["metadata"]["page"])
        self.assertEqual(response.json()["file_id"], chunk["document_id"])

    async def test_disclaimer_tags_every_page(self):
        pages = ["This fictional QA fixture describes a study design.", "The primary outcome is recall."]
        with patch.object(upload, "inspect_pdf", AsyncMock(return_value=pages)), patch.object(
            upload.vector_store, "embed", return_value=[[0.1] * 384 for _ in pages]
        ):
            response = await self.client.post("/upload/pdf", files={"file": ("demo.pdf", b"%PDF-test")})
        self.assertEqual(200, response.status_code)
        chunks = self.repo.insert_document_chunks.await_args.args[0]
        self.assertEqual(len(chunks), 2)
        self.assertTrue(all(chunk["metadata"]["context_only"] for chunk in chunks))

    async def test_delete_is_owner_scoped(self):
        doc = str(uuid4())
        for result, code in [("missing", 404), ("busy", 409), ("deleted", 200)]:
            self.repo.remove_document.return_value = result
            response = await self.client.delete(f"/upload/documents/{doc}?owner_id=other")
            self.assertEqual(code, response.status_code)
            self.repo.remove_document.assert_awaited_with(doc, self.owner)

    async def test_upload_limit_and_origin(self):
        response = await self.client.post("/upload/pdf", headers={
            "content-length": str(settings.max_upload_bytes + 65537),
        })
        self.assertEqual(413, response.status_code)
        self.repo.reserve_document.assert_not_awaited()
        response = await self.client.options("/upload/pdf", headers={
            "origin": "https://unconfigured-preview.vercel.app", "access-control-request-method": "POST"
        })
        self.assertNotIn("access-control-allow-origin", response.headers)

    def test_no_duplicate_tail(self):
        self.assertEqual(["abcdefgh"], chunk_text("abcdefgh", 8, 2))

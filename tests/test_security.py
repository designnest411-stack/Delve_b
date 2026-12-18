import asyncio
import time
import unittest
from unittest.mock import AsyncMock, patch

import httpx
import jwt
from fastapi import HTTPException

from app.core import auth, llm_budget
from app.core.config import settings
from app.core.llm_client import GeminiClient


class SecurityTests(unittest.IsolatedAsyncioTestCase):
    async def test_provider_key_never_in_urls_or_logs(self):
        marker = "synthetic-key-only"
        client = GeminiClient()
        seen = []
        def respond(request):
            seen.append(request)
            return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "ok"}]}}]})
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as mock:
            client._client = mock
            with patch.object(settings, "gemini_api_key", marker), self.assertLogs(level="INFO") as logs:
                self.assertTrue(await client.validate_api_key())
                await client.generate_content("hello")
        self.assertNotIn(marker, str(logs.output))
        for request in seen:
            self.assertNotIn(marker, str(request.url))
            self.assertEqual(marker, request.headers["x-goog-api-key"])

    async def test_missing_key_does_not_consume_slots(self):
        client = GeminiClient()
        with patch.object(settings, "gemini_api_key", ""), patch.object(settings, "llm_api_key", ""), patch.object(llm_budget, "_global_semaphore", asyncio.Semaphore(1)):
            for _ in range(2):
                with self.assertRaises(RuntimeError):
                    await asyncio.wait_for(client.generate_content("hello"), 1)
        await client.close()

    async def test_tokens_require_issuer_and_expiry(self):
        key = "unit-test-only-" * 4
        valid = dict(iss="https://test.invalid/auth/v1", sub="test", exp=int(time.time()) + 60, aud="authenticated")
        with patch.object(settings, "supabase_url", "https://test.invalid"), patch.object(settings, "supabase_jwt_secret", key):
            await auth._decode_access_token(jwt.encode(valid, key))
            for field in ("exp", "iss", "sub"):
                with self.assertRaises(HTTPException):
                    await auth._decode_access_token(jwt.encode({k:v for k,v in valid.items() if k != field}, key))

    async def test_ticket_single_use(self):
        with patch.object(settings, "ws_ticket_secret", "unit-test"), patch.object(auth, "supabase_repository", create=True) as repo:
            repo.consume_ticket = AsyncMock(side_effect=[True, False])
            ticket = auth.create_ws_ticket(user_id="u", session_id="id")
            with self.assertRaises(HTTPException):
                await auth.verify_ws_ticket(ticket, session_id="wrong")
            self.assertEqual("u", (await auth.verify_ws_ticket(ticket, session_id="id")).id)
            with self.assertRaises(HTTPException):
                await auth.verify_ws_ticket(ticket, session_id="id")
            self.assertEqual(repo.consume_ticket.await_args_list[0], repo.consume_ticket.await_args_list[1])

    async def test_expired_ticket_never_consumed(self):
        with patch.object(settings, "ws_ticket_secret", "unit-test"), patch.object(auth, "supabase_repository") as repo:
            ticket = auth.create_ws_ticket(user_id="u", session_id="id", ttl_seconds=-1)
            with self.assertRaises(HTTPException):
                await auth.verify_ws_ticket(ticket, session_id="id")
            repo.consume_ticket.assert_not_called()

    async def test_rotation_refresh_is_bounded(self):
        now = time.time()
        cache = (now + auth._JWKS_CACHE_SECONDS, {"keys": [{"kid": "old"}]})
        with patch.object(auth, "_jwks_cache", cache), patch.object(auth, "_fetch_jwks", AsyncMock()) as fetch:
            await auth._get_jwks("new")
            fetch.assert_not_awaited()
            with patch.object(auth.time, "time", return_value=now + 31):
                await auth._get_jwks("old")
                fetch.assert_not_awaited()
                await auth._get_jwks("new")
                fetch.assert_awaited_once()

    async def test_fallback_counts_against_attempt_budget(self):
        token = llm_budget.activate_budget("job", "owner")
        self.addCleanup(llm_budget.deactivate_budget, token)
        client = GeminiClient()
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(429))) as mock:
            client._client = mock
            with patch.object(settings, "gemini_api_key", "test"), \
                    patch.object(settings, "gemini_fallback_models", ["alternative"]), \
                    patch.object(settings, "max_llm_calls_per_job", 1), \
                    patch.object(llm_budget, "_global_semaphore", asyncio.Semaphore(1)):
                with self.assertRaisesRegex(RuntimeError, "safety limit"):
                    await client.generate_content("test")
                self.assertEqual(1, llm_budget.current_budget().calls)
                self.assertFalse(llm_budget._global_semaphore.locked())

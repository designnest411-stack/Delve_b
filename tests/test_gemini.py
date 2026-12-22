import asyncio
import unittest
from unittest.mock import patch

import httpx

from app.core import llm_budget
from app.core.config import Settings
from app.core.llm_client import GeminiClient


class GeminiTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        with patch.dict("os.environ", clear=True):
            self.settings = Settings(_env_file=None, gemini_api_key="test")
        self.enterContext(patch("app.core.llm_client.settings", self.settings))
        self.enterContext(patch.object(llm_budget, "_global_semaphore", asyncio.Semaphore(1)))
        self.client = GeminiClient()
        self.addAsyncCleanup(self.client.close)
        self.requests = []
        self.statuses = []
        self.now = 1000.0
        self.starts = []
        clock = self.enterContext(patch("app.core.llm_client.time"))
        clock.monotonic.side_effect = lambda: self.now
        yield_control = asyncio.sleep

        async def sleep(seconds):
            self.now += seconds
            await yield_control(0)

        self.enterContext(patch("app.core.llm_client.asyncio.sleep", sleep))

        def respond(request):
            self.starts.append(self.now)
            model = request.url.path.split("/")[-1].split(":")[0]
            self.requests.append(model)
            status = self.statuses.pop(0) if self.statuses else 200
            if isinstance(status, httpx.RequestError):
                raise status
            return httpx.Response(status, json={
                "candidates": [{"content": {"parts": [{"text": "ok"}]}}],
                "usageMetadata": {"promptTokenCount": 8, "candidatesTokenCount": 2},
            })

        self.client._client = httpx.AsyncClient(transport=httpx.MockTransport(respond))

    async def test_default_fallback_after_429(self):
        self.statuses = [429, 200]
        self.assertEqual(await self.client.generate_content("test"), "ok")
        self.assertEqual(self.requests, ["gemini-3.1-flash-lite", "gemini-3.5-flash-lite"])

    async def test_read_timeout_uses_next_model(self):
        self.statuses = [httpx.ReadTimeout("primary timed out"), 200]
        self.assertEqual(await self.client.generate_content("test"), "ok")
        self.assertEqual(self.requests, ["gemini-3.1-flash-lite", "gemini-3.5-flash-lite"])

    async def test_usage_follows_the_responding_model(self):
        token = llm_budget.activate_budget("job", "owner")
        self.addCleanup(llm_budget.deactivate_budget, token)
        self.statuses = [429, 200, 200]
        await self.client.generate_content("first")
        await self.client.generate_content("second")
        budget = llm_budget.current_budget()
        self.assertEqual((budget.calls, budget.input_tokens, budget.output_tokens), (3, 16, 4))
        self.assertEqual(budget.usage_by_model, {
            "gemini-3.5-flash-lite": {"input_tokens": 16, "output_tokens": 4, "cache_read_tokens": 0}
        })

    async def test_startup_can_use_fallback_after_unavailable_primary(self):
        self.statuses = [404, 200]
        self.assertTrue(await self.client.validate_api_key())
        self.assertEqual(self.requests, ["gemini-3.1-flash-lite", "gemini-3.5-flash-lite"])

    async def test_all_rate_limited_stops_without_repeating_requests(self):
        self.statuses = [429, 429]
        for _ in range(2):
            with self.assertRaises(RuntimeError):
                await self.client.generate_content("test")
        self.assertEqual(self.requests, ["gemini-3.1-flash-lite", "gemini-3.5-flash-lite"])
        self.now += 60
        self.assertEqual(await self.client.generate_content("test"), "ok")
        self.assertEqual(self.requests[-1], "gemini-3.1-flash-lite")

    async def test_temporary_failures_try_alternatives_before_one_retry(self):
        self.statuses = [503] * 4
        with self.assertRaisesRegex(RuntimeError, "HTTP 503"):
            await self.client.generate_content("test")
        self.assertEqual(self.requests, ["gemini-3.1-flash-lite", "gemini-3.5-flash-lite"] * 2)

    async def test_explicit_blank_disables_default_fallback(self):
        self.settings.gemini_fallback_models = Settings(
            _env_file=None, gemini_fallback_models=""
        ).gemini_fallback_models
        self.statuses = [429]
        with self.assertRaisesRegex(RuntimeError, "HTTP 429"):
            await self.client.generate_content("test")
        self.assertEqual(self.requests, ["gemini-3.1-flash-lite"])

    async def test_queued_request_observes_new_cooldown(self):
        started = asyncio.Event()
        release = asyncio.Event()

        async def respond(request):
            if "gemini-3.1-flash-lite" in request.url.path:
                started.set()
                await release.wait()
                return httpx.Response(429)
            return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "ok"}]}}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as mock:
            await self.client.close()
            self.client._client = mock
            first = asyncio.create_task(self.client.generate_content("first"))
            await asyncio.wait_for(started.wait(), 1)
            self.now += 5
            second = asyncio.create_task(self.client.generate_content("second"))
            await asyncio.sleep(0)
            release.set()
            self.assertEqual(await asyncio.gather(first, second), ["ok", "ok"])

    async def test_concurrent_requests_share_each_models_minute_limit(self):
        await asyncio.gather(*(self.client.generate_content("test") for _ in range(31)))
        self.assertEqual(len(self.requests), 31)
        self.assertEqual(set(self.requests[:2]), {"gemini-3.1-flash-lite", "gemini-3.5-flash-lite"})
        for model in set(self.requests):
            times = [t for m, t in zip(self.requests, self.starts) if m == model]
            for first, sixteenth in zip(times, times[15:]):
                self.assertGreaterEqual(sixteenth - first, 60)

"""Gemini requests with configurable fallback, pacing and usage accounting."""

import asyncio
import logging
import time
from typing import Any

import httpx

from app.core.config import settings
from app.core.llm_budget import llm_slots, record_usage, reserve_llm_call

logger = logging.getLogger("research_agent.llm")

# Per-model limits from the project's free-tier quota dashboard.
_MODEL_RPM = {
    "gemini-3.1-flash-lite": 15,
    "gemini-3.5-flash-lite": 15,
    "gemini-3.8-flash": 5,
    "gemini-3.6-flash": 5,
}


class GeminiClient:
    """Async client for Google Gemini v1beta REST API with multi-model fallback."""

    def __init__(self):
        self._client: httpx.AsyncClient | None = None
        self._client_lock = asyncio.Lock()
        self._model_cooldowns: dict[str, float] = {}
        self._next_request: dict[str, float] = {}
        self._pacer_lock = asyncio.Lock()

    async def _reserve_request(self, models: list[str]) -> str | None:
        """Choose the first ready model, rechecking cooldowns after queued waits."""
        async with self._pacer_lock:
            while True:
                now = time.monotonic()
                available = [m for m in models if self._model_cooldowns.get(m, 0) <= now]
                if not available:
                    return None
                model = min(available, key=lambda m: max(now, self._next_request.get(m, 0)))
                delay = self._next_request.get(model, 0) - now
                if delay <= 0:
                    break
                await asyncio.sleep(delay)

            await reserve_llm_call()
            self._next_request[model] = now + 60 / _MODEL_RPM.get(model, 5)
            return model

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            async with self._client_lock:
                if self._client is None or self._client.is_closed:
                    self._client = httpx.AsyncClient(
                        timeout=httpx.Timeout(settings.llm_timeout_seconds)
                    )
        return self._client

    async def close(self):
        if self._client and not self._client.is_closed:
            await self._client.aclose()

    # ── Image Generation Fallback ──────────────────────────────────────────

    async def generate_image(self, prompt: str) -> str:
        """Image generation placeholder."""
        return ""

    # ── Core Generation Methods ────────────────────────────────────────────

    async def generate_content(
        self,
        prompt: str,
        response_mime_type: str = "text/plain",
        temperature: float = 0.4,
        max_output_tokens: int = 8192,
        *args: Any,
        **kwargs: Any,
    ) -> str:
        """Send a prompt to Gemini and return the text response."""
        return await self._generate(
            system_prompt=None,
            user_prompt=prompt,
            response_mime_type=response_mime_type,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )

    async def generate_with_system(
        self,
        system_prompt: str,
        user_prompt: str,
        response_mime_type: str = "text/plain",
        temperature: float = 0.4,
        max_output_tokens: int = 8192,
        *args: Any,
        **kwargs: Any,
    ) -> str:
        """Generate content with a system instruction."""
        return await self._generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_mime_type=response_mime_type,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )

    async def _generate(
        self,
        system_prompt: str | None,
        user_prompt: str,
        response_mime_type: str,
        temperature: float,
        max_output_tokens: int,
        *args: Any,
        **kwargs: Any,
    ) -> str:
        generation_config: dict = {
            "temperature": temperature,
            "maxOutputTokens": max_output_tokens,
        }
        if response_mime_type == "application/json":
            generation_config["responseMimeType"] = "application/json"

        payload: dict = {
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": user_prompt}],
                }
            ],
            "generationConfig": generation_config,
        }

        if system_prompt:
            payload["systemInstruction"] = {
                "parts": [{"text": system_prompt}]
            }

        return await self._send_with_fallback(payload)

    # ── Multi-Model Fallback Engine ────────────────────────────────────────

    async def _send_with_fallback(self, payload: dict, *, validate_only: bool = False) -> str:
        api_key = settings.effective_gemini_api_key
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured in backend/.env.")

        configured = [settings.gemini_primary_model, *settings.gemini_fallback_models]
        models = list(dict.fromkeys(m.strip() for m in configured if m.strip()))
        client = await self._get_client()
        headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
        timeout = 15.0 if validate_only else settings.llm_timeout_seconds
        last_error = "No configured model currently available"
        for attempt in range(2):
            retry = []
            while models:
                async with llm_slots():
                    model = await self._reserve_request(models)
                    if model is None:
                        break
                    models.remove(model)
                    try:
                        resp = await client.post(
                            settings.gemini_endpoint(model), json=payload, headers=headers, timeout=timeout
                        )
                    except httpx.RequestError as exc:
                        last_error = f"{type(exc).__name__} on {model}"
                        logger.warning("Gemini request failed: %s", last_error)
                        continue

                status = resp.status_code
                last_error = f"HTTP {status} on {model}"
                if status == 200:
                    if validate_only:
                        # A four-token ping can succeed without a text candidate.
                        return model
                    try:
                        data = resp.json()
                    except ValueError:
                        last_error = f"Invalid JSON on {model}"
                        logger.warning(last_error)
                        continue
                    usage = data.get("usageMetadata", {})
                    await record_usage(model, {
                        "input_tokens": usage.get("promptTokenCount", 0),
                        "output_tokens": usage.get("candidatesTokenCount", 0),
                        "cache_read_tokens": usage.get("cachedContentTokenCount", 0),
                    })
                    text = self._extract_text(data)
                    if text:
                        return text
                    last_error = f"Empty response on {model}"
                    retry.append(model)
                elif status == 429:
                    self._model_cooldowns[model] = time.monotonic() + 60
                    logger.warning("Gemini %s, cooling down for 60s", last_error)
                    continue
                elif status == 404:
                    self._model_cooldowns[model] = time.monotonic() + 7 * 86400
                elif status in (500, 502, 503, 504):
                    retry.append(model)
                logger.warning("Gemini request failed: %s", last_error)

            if validate_only or not retry or attempt == 1:
                break
            await asyncio.sleep(2.0)
            models = retry

        raise RuntimeError(f"Gemini API failed across all fallback models: {last_error}")

    @staticmethod
    def _extract_text(response_data: dict) -> str:
        """Extract generated text from Gemini candidate parts."""
        try:
            candidates = response_data.get("candidates", [])
            if not candidates:
                return ""
            first = candidates[0]
            content = first.get("content", {})
            parts = content.get("parts", [])
            text_parts = [part.get("text", "") for part in parts if part.get("text")]
            return "".join(text_parts).strip()
        except (KeyError, IndexError, AttributeError) as exc:
            logger.debug("Error extracting text from Gemini response: %s", exc)
            return ""

    # ── API Key Validation ────────────────────────────────────────────────

    async def validate_api_key(self) -> bool:
        """Validate the Gemini API key with a fast, minimal ping call."""
        api_key = settings.effective_gemini_api_key
        if not api_key:
            logger.warning("No GEMINI_API_KEY found in configuration.")
            return False

        payload = {
            "contents": [{"role": "user", "parts": [{"text": "ping"}]}],
            "generationConfig": {"maxOutputTokens": 4},
        }

        try:
            model = await self._send_with_fallback(payload, validate_only=True)
            logger.info("Provider available (model=%s, HTTP 200).", model)
            return True
        except Exception as e:
            logger.error("Provider validation failed (%s)", type(e).__name__)
            return False


# Singleton instance
llm_client = GeminiClient()

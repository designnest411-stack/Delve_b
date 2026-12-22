"""Per-research-call budget accounting that prevents runaway agent loops."""

from __future__ import annotations

import asyncio
import contextvars
from dataclasses import dataclass, field

from app.core.config import settings


@dataclass
class ResearchLLMBudget:
    session_id: str
    owner_id: str
    calls: int = 0
    usage_by_model: dict[str, dict[str, int]] = field(default_factory=dict)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    @property
    def input_tokens(self) -> int:
        return sum(row["input_tokens"] for row in self.usage_by_model.values())

    @property
    def output_tokens(self) -> int:
        return sum(row["output_tokens"] for row in self.usage_by_model.values())

    @property
    def cache_read_tokens(self) -> int:
        return sum(row["cache_read_tokens"] for row in self.usage_by_model.values())


_budget: contextvars.ContextVar[ResearchLLMBudget | None] = contextvars.ContextVar("research_llm_budget", default=None)
_global_semaphore: asyncio.Semaphore | None = None


def activate_budget(session_id: str, owner_id: str) -> contextvars.Token:
    return _budget.set(ResearchLLMBudget(session_id=session_id, owner_id=owner_id))


def deactivate_budget(token: contextvars.Token) -> None:
    _budget.reset(token)


def current_budget() -> ResearchLLMBudget | None:
    return _budget.get()


def llm_slots() -> asyncio.Semaphore:
    """Limit concurrent calls across jobs before selecting a model."""
    global _global_semaphore
    if _global_semaphore is None:
        _global_semaphore = asyncio.Semaphore(settings.max_llm_calls_in_flight)
    return _global_semaphore


async def reserve_llm_call() -> None:
    """Reserve a call before it reaches Gemini API; shared across summary tasks."""
    budget = current_budget()
    if budget:
        async with budget.lock:
            if budget.calls >= settings.max_llm_calls_per_job:
                raise RuntimeError("Research job reached its LLM-call safety limit")
            budget.calls += 1


async def record_usage(model: str, usage: dict) -> None:
    budget = current_budget()
    if not budget:
        return
    async with budget.lock:
        totals = budget.usage_by_model.setdefault(model, {
            "input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0,
        })
        for key in totals:
            totals[key] += int(usage.get(key) or 0)

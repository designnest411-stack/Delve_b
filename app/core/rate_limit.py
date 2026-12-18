"""In-memory rate limiter; zero external Redis dependency."""

from __future__ import annotations

import math
import time
from collections import defaultdict
from fastapi import HTTPException

# Access is synchronous on the API event loop. Windows are per process.
_rate_records: dict[str, list[float]] = defaultdict(list)
_expires: dict[str, float] = {}
_next_cleanup = 0.0


async def enforce_rate_limit(*, key: str, limit: int, window_seconds: int, message: str) -> None:
    """Enforce rate limits using an in-memory sliding window."""
    global _next_cleanup
    now = time.monotonic()
    if now >= _next_cleanup:
        for stale in [k for k, expiry in _expires.items() if expiry <= now]:
            _rate_records.pop(stale, None)
            _expires.pop(stale)
        _next_cleanup = now + 60
    cutoff = now - window_seconds

    # Clean old timestamps
    current_calls = [t for t in _rate_records[key] if t > cutoff]

    if len(current_calls) >= limit:
        raise HTTPException(
            status_code=429,
            detail=message,
            headers={"Retry-After": str(max(1, math.ceil(current_calls[0] - cutoff)))},
        )

    current_calls.append(now)
    _rate_records[key] = current_calls
    _expires[key] = now + window_seconds


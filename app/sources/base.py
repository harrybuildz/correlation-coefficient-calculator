"""Shared utilities for data-source adapters.

- `RateLimitError`: typed exception so main.py can return a proper 503
  rather than a generic 502 when a source (currently just pytrends) is
  being rate-limited. Useful because the recovery advice is different —
  "wait and retry, or switch source".

- `ttl_cache_get` / `ttl_cache_set`: a tiny in-memory TTL cache keyed on
  whatever tuple you pass in. Per-process only; fine for a single-node dev
  setup, and the obvious first thing to graduate to Redis when hosting.
"""

from __future__ import annotations

import threading
import time
from typing import Any


class RateLimitError(RuntimeError):
    """Raised by a source adapter when the upstream service is throttling us.

    Distinct from a generic ValueError/Exception so the API layer can translate
    it to an HTTP 503 with an actionable message.
    """


# Cache storage. Values are (inserted_at_epoch_seconds, cached_value).
# Module-level dict is fine for a single-process dev server; swap for Redis
# (or any shared store) before scaling horizontally.
_CACHE: dict[Any, tuple[float, Any]] = {}
_CACHE_LOCK = threading.Lock()

# One hour. Both Google Trends and Wikipedia pageviews update slowly (weekly
# for Trends, daily for Wikipedia), so stale-by-an-hour is never a real issue.
DEFAULT_TTL_SECONDS = 3600


def ttl_cache_get(key: Any, ttl_seconds: int = DEFAULT_TTL_SECONDS) -> Any | None:
    """Return the cached value for `key`, or None if missing/expired.

    Expired entries are evicted on access (lazy expiry — no background thread).
    """
    with _CACHE_LOCK:
        entry = _CACHE.get(key)
        if entry is None:
            return None
        inserted_at, value = entry
        if time.time() - inserted_at > ttl_seconds:
            _CACHE.pop(key, None)
            return None
        return value


def ttl_cache_set(key: Any, value: Any) -> None:
    """Store `value` under `key` with the current timestamp."""
    with _CACHE_LOCK:
        _CACHE[key] = (time.time(), value)


def ttl_cache_clear() -> None:
    """Drop every cached entry. Handy for tests."""
    with _CACHE_LOCK:
        _CACHE.clear()

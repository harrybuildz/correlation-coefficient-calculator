"""Google Trends adapter.

Uses pytrends (unofficial API) to fetch weekly interest-over-time for a phrase.

Reliability notes
-----------------
Google aggressively rate-limits the pytrends client. Typical failure mode is
HTTP 429 ("TooManyRequests") which pytrends surfaces as
``pytrends.exceptions.ResponseError``. When that happens:

1. We catch it explicitly and re-raise as ``RateLimitError`` so the API layer
   can translate it to HTTP 503 with an actionable message (rather than a
   generic 502).
2. We enable pytrends' built-in retry with backoff for transient flaps.
3. Successful results are cached in-process for an hour, which is the single
   biggest mitigation during development — you often re-run the same query
   several times while iterating on the frontend.

Data-shape notes
----------------
- ``interest_over_time()`` returns a pandas DataFrame indexed by the week
  start date (a Sunday, UTC).
- Values are a 0–100 index where 100 is the peak search interest *within the
  requested window*. The exact numbers aren't comparable across different
  queries with different windows, but that doesn't affect us because we use
  the same window for both topics in a single request.
- An ``isPartial`` column marks the most recent bucket as incomplete. We drop
  those rows so we don't correlate on a half-finished week.
"""

from __future__ import annotations

import logging
from datetime import date, timedelta

from pytrends.exceptions import ResponseError
from pytrends.request import TrendReq

from ..models import DataSource, Series, SeriesPoint, TIMEFRAME_DAYS, Timeframe
from .base import RateLimitError, ttl_cache_get, ttl_cache_set

logger = logging.getLogger(__name__)


def _timeframe_string(tf: Timeframe) -> str:
    """Convert our Timeframe enum into pytrends' explicit 'YYYY-MM-DD YYYY-MM-DD' format.

    Using explicit dates (rather than shortcuts like 'today 5-y') keeps the
    two source adapters in lockstep on the exact window.
    """
    today = date.today()
    start = today - timedelta(days=TIMEFRAME_DAYS[tf])
    return f"{start.isoformat()} {today.isoformat()}"


def _cache_key(phrase: str, timeframe: Timeframe) -> tuple:
    # Case-insensitive so "Coffee" and "coffee" share a cache entry.
    return ("trends", phrase.strip().lower(), timeframe.value)


def fetch(phrase: str, timeframe: Timeframe) -> Series:
    """Fetch weekly Google Trends data for ``phrase`` over ``timeframe``.

    Raises
    ------
    RateLimitError
        When Google returns HTTP 429. Caller should translate to HTTP 503.
    ValueError
        When the phrase is too rare to have any Trends data (legitimate miss).
    """
    key = _cache_key(phrase, timeframe)
    cached = ttl_cache_get(key)
    if cached is not None:
        logger.info("trends cache hit for %r (%s)", phrase, timeframe.value)
        return cached

    # retries=2 + backoff_factor=0.5 means: on a transient failure, pytrends
    # will wait 0.5s then 1.0s before giving up. This helps with the
    # occasional flaky response; it does NOT help with a persistent IP block.
    pytrends = TrendReq(hl="en-US", tz=0, retries=2, backoff_factor=0.5, timeout=(10, 25))

    try:
        pytrends.build_payload([phrase], timeframe=_timeframe_string(timeframe))
        df = pytrends.interest_over_time()
    except ResponseError as e:
        message = str(e)
        if "429" in message or "TooManyRequests" in message:
            logger.warning("Google Trends rate-limited for %r: %s", phrase, message)
            raise RateLimitError(
                "Google Trends is rate-limiting this client (HTTP 429). This is common with "
                "the unofficial pytrends library — Google may block the IP for several "
                "minutes to hours. Please wait and retry, or switch this topic's source to "
                "'Wikipedia pageviews' (more reliable)."
            ) from e
        # Any other pytrends ResponseError is an unexpected upstream issue.
        logger.exception("Google Trends unexpected response error for %r", phrase)
        raise

    if df.empty:
        raise ValueError(
            f"Google Trends returned no data for '{phrase}'. "
            "Try a more common phrase or a different timeframe."
        )

    if "isPartial" in df.columns:
        # Drop weeks still in progress — their values are not comparable.
        df = df[~df["isPartial"].astype(bool)].drop(columns=["isPartial"])

    points = [
        SeriesPoint(date=idx.date().isoformat(), value=float(row[phrase]))
        for idx, row in df.iterrows()
    ]

    series = Series(
        label=phrase,
        source=DataSource.GOOGLE_TRENDS,
        resolved_name=phrase,  # Trends doesn't resolve — what you type is what you get.
        points=points,
    )
    ttl_cache_set(key, series)
    return series

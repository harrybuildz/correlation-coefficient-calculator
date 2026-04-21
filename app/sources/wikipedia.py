"""Wikipedia pageviews adapter.

Two-step process:
1. Resolve the user's phrase to a Wikipedia article title via the MediaWiki
   search API (takes the top search hit).
2. Fetch daily pageviews from Wikimedia's REST pageviews endpoint and
   aggregate into weekly buckets keyed by the Monday of each ISO week.

The resolver is intentionally simple — it picks the top search result, which
is usually correct for well-known topics. Ambiguous phrases ("apple") can
land on the wrong article; surfacing the resolved title in the UI lets users
catch mismatches.
"""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta

import requests

from ..models import DataSource, Series, SeriesPoint, TIMEFRAME_DAYS, Timeframe
from .base import ttl_cache_get, ttl_cache_set

logger = logging.getLogger(__name__)


SEARCH_URL = "https://en.wikipedia.org/w/api.php"
PAGEVIEWS_URL_TEMPLATE = (
    "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
    "en.wikipedia/all-access/user/{article}/daily/{start}/{end}"
)

# Wikimedia asks that all REST API clients identify themselves. A descriptive
# User-Agent reduces the chance of being rate-limited or blocked.
USER_AGENT = (
    "coefficient-calculator/0.1 "
    "(https://github.com/harryclemente/coefficient-calculator; contact: harry.s.clemente@gmail.com)"
)

# Wikipedia pageviews API coverage starts 2015-07-01 — earlier requests 404.
PAGEVIEWS_EPOCH = date(2015, 7, 1)

REQUEST_TIMEOUT_S = 15


def resolve_article(phrase: str) -> str:
    """Resolve a phrase to the most likely Wikipedia article title.

    Uses the MediaWiki search API (no auth needed) and returns the top hit's
    title. Raises ValueError if nothing matches.
    """
    params = {
        "action": "query",
        "list": "search",
        "srsearch": phrase,
        "srlimit": 1,
        "format": "json",
    }
    r = requests.get(
        SEARCH_URL,
        params=params,
        headers={"User-Agent": USER_AGENT},
        timeout=REQUEST_TIMEOUT_S,
    )
    r.raise_for_status()
    hits = r.json().get("query", {}).get("search", [])
    if not hits:
        raise ValueError(f"No Wikipedia article found for '{phrase}'.")
    return hits[0]["title"]


def _date_range(tf: Timeframe) -> tuple[date, date]:
    """Return (start, end) dates for the requested timeframe, clamped to the
    pageviews API's coverage window."""
    today = date.today()
    start = today - timedelta(days=TIMEFRAME_DAYS[tf])
    if start < PAGEVIEWS_EPOCH:
        start = PAGEVIEWS_EPOCH
    return start, today


def _build_pageviews_url(article: str, start: date, end: date) -> str:
    """Build the pageviews URL. Article titles are URL-encoded with spaces
    converted to underscores (Wikipedia's article-URL convention)."""
    encoded = requests.utils.quote(article.replace(" ", "_"), safe="")
    return PAGEVIEWS_URL_TEMPLATE.format(
        article=encoded,
        start=start.strftime("%Y%m%d"),
        end=end.strftime("%Y%m%d"),
    )


def _aggregate_to_weekly(items: list[dict]) -> list[SeriesPoint]:
    """Sum daily pageview counts into weekly buckets keyed by the Monday of
    the ISO week containing each day.

    We drop the first and last weekly bucket because they're likely partial
    (range boundaries rarely land cleanly on Monday/Sunday).
    """
    weekly: dict[str, float] = {}
    for it in items:
        ts = it["timestamp"]  # format: 'YYYYMMDDHH'
        d = datetime.strptime(ts[:8], "%Y%m%d").date()
        # Monday of the ISO week containing d. weekday(): Mon=0 … Sun=6.
        monday = d - timedelta(days=d.weekday())
        key = monday.isoformat()
        weekly[key] = weekly.get(key, 0.0) + float(it["views"])

    points = [SeriesPoint(date=k, value=v) for k, v in sorted(weekly.items())]
    if len(points) > 2:
        points = points[1:-1]  # trim potentially-partial boundary weeks
    return points


def _cache_key(phrase: str, timeframe: Timeframe) -> tuple:
    # Case-insensitive so "Coffee" and "coffee" share a cache entry.
    return ("wikipedia", phrase.strip().lower(), timeframe.value)


def fetch(phrase: str, timeframe: Timeframe) -> Series:
    """Fetch weekly Wikipedia pageviews for ``phrase`` over ``timeframe``.

    Raises
    ------
    ValueError
        If the phrase can't be resolved to an article or there's no pageview data.
    """
    key = _cache_key(phrase, timeframe)
    cached = ttl_cache_get(key)
    if cached is not None:
        logger.info("wikipedia cache hit for %r (%s)", phrase, timeframe.value)
        return cached

    article = resolve_article(phrase)
    start, end = _date_range(timeframe)
    url = _build_pageviews_url(article, start, end)

    r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=REQUEST_TIMEOUT_S)
    if r.status_code == 404:
        raise ValueError(f"No pageview data available for '{article}'.")
    r.raise_for_status()

    items = r.json().get("items", [])
    if not items:
        raise ValueError(f"No pageview data returned for '{article}'.")

    points = _aggregate_to_weekly(items)
    if not points:
        raise ValueError(f"Not enough pageview data to build a weekly series for '{article}'.")

    series = Series(
        label=phrase,
        source=DataSource.WIKIPEDIA,
        resolved_name=article,
        points=points,
    )
    ttl_cache_set(key, series)
    return series

"""FastAPI application entry point.

Routes:
- POST /api/correlate — run the full correlation pipeline for two topics.
- GET  /api/health     — liveness check.
- GET  /               — serve the single-page frontend.

Error handling strategy:
- ValueError from a source           → 400 (user-facing input problem)
- RateLimitError from a source       → 503 (upstream is throttling us; retry later)
- Anything else from a source        → 502 (bad gateway), with full traceback logged
- <2 aligned dates after fetching    → 400 (insufficient overlap)
"""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import stats
from .models import CorrelateRequest, CorrelateResponse, DataSource, Series, Timeframe
from .sources import trends as trends_source
from .sources import wikipedia as wiki_source
from .sources.base import RateLimitError

# Configure a simple stdlib logger. Uvicorn sets up the root logger already;
# this just makes sure our module-level loggers also write to the terminal.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Coefficient Calculator",
    description="Correlation coefficients and p-values for arbitrary topic pairs.",
    version="0.1.0",
)

# CORS is open by default for local dev. Tighten this to your domain(s)
# before deploying publicly — see README "Hosting caveats".
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Route handlers ----------------------------------------------------------


def _fetch_series(phrase: str, source: DataSource, timeframe: Timeframe) -> Series:
    """Dispatch to the right data-source adapter."""
    if source == DataSource.GOOGLE_TRENDS:
        return trends_source.fetch(phrase, timeframe)
    if source == DataSource.WIKIPEDIA:
        return wiki_source.fetch(phrase, timeframe)
    raise ValueError(f"Unknown data source: {source!r}")


@app.post("/api/correlate", response_model=CorrelateResponse)
def correlate(req: CorrelateRequest) -> CorrelateResponse:
    """Run the full pipeline: fetch both series → align → compute stats."""
    try:
        series_a = _fetch_series(req.topic_a, req.source_a, req.timeframe)
        series_b = _fetch_series(req.topic_b, req.source_b, req.timeframe)
    except RateLimitError as e:
        # 503: retry-after style. We don't set Retry-After header because we
        # genuinely don't know when Google will unblock us — could be minutes,
        # could be hours.
        logger.warning("Rate-limited by upstream: %s", e)
        raise HTTPException(status_code=503, detail=str(e))
    except ValueError as e:
        # 400: user-facing problem (e.g., phrase too rare, no article found).
        logger.info("Bad input: %s", e)
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:  # noqa: BLE001 — upstream API or network failure
        # 502: our code is fine, upstream misbehaved in an unexpected way.
        # Log the full traceback so it shows up in the uvicorn terminal.
        logger.exception("Unexpected upstream error")
        raise HTTPException(status_code=502, detail=f"Upstream data source error: {e}")

    dates, aligned_a, aligned_b = stats.align(series_a, series_b)
    if len(dates) < 2:
        raise HTTPException(
            status_code=400,
            detail=(
                "The two series have fewer than 2 overlapping dates. "
                "Try a longer timeframe, or use the same source for both topics."
            ),
        )

    pearson_lv, spearman_lv, pearson_d, warnings = stats.compute(aligned_a, aligned_b)

    return CorrelateResponse(
        series_a=series_a,
        series_b=series_b,
        aligned_dates=dates,
        aligned_a=aligned_a,
        aligned_b=aligned_b,
        pearson_levels=pearson_lv,
        spearman_levels=spearman_lv,
        pearson_diff=pearson_d,
        warnings=warnings,
    )


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


# --- Static frontend ---------------------------------------------------------

# Serve the single-page app from /static/* and explicitly mount index.html at /.
_STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


@app.get("/")
def index() -> FileResponse:
    return FileResponse(_STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=_STATIC_DIR), name="static")

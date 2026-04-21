"""Pydantic models for request/response payloads.

Keeping these in a single module makes it easy to share shapes between the API
layer and the data-source adapters without circular imports.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class DataSource(str, Enum):
    """Which public time-series source a topic should be resolved against."""

    GOOGLE_TRENDS = "google_trends"
    WIKIPEDIA = "wikipedia"


class Timeframe(str, Enum):
    """Supported lookback windows.

    Both sources return weekly-granularity data for these windows, which keeps
    alignment simple. Longer windows would mix granularities (Google Trends
    switches to monthly beyond ~5 years) and are intentionally omitted in v1.
    """

    ONE_YEAR = "1y"
    FIVE_YEARS = "5y"


# Map each Timeframe to its lookback in days. Centralized so both fetchers agree.
TIMEFRAME_DAYS: dict[Timeframe, int] = {
    Timeframe.ONE_YEAR: 365,
    Timeframe.FIVE_YEARS: 5 * 365,
}


class CorrelateRequest(BaseModel):
    """User input: two topics, a source per topic, and a timeframe."""

    topic_a: str = Field(..., min_length=1, max_length=100, description="First topic phrase.")
    topic_b: str = Field(..., min_length=1, max_length=100, description="Second topic phrase.")
    source_a: DataSource = DataSource.GOOGLE_TRENDS
    source_b: DataSource = DataSource.GOOGLE_TRENDS
    timeframe: Timeframe = Timeframe.FIVE_YEARS


class SeriesPoint(BaseModel):
    """One (date, value) observation."""

    date: str  # ISO-8601 date string (YYYY-MM-DD)
    value: float


class Series(BaseModel):
    """A fully-resolved time series for one topic.

    `resolved_name` is what the source actually used. For Wikipedia it's the
    article title the resolver picked (may differ from the user's phrase);
    for Google Trends it's the phrase itself.
    """

    label: str
    source: DataSource
    resolved_name: str
    points: list[SeriesPoint]


class Statistic(BaseModel):
    """One correlation measurement with optional detail fields.

    Required fields are always populated. Optional fields (r_squared,
    t_statistic, degrees_of_freedom) are populated only when meaningful:
    - r_squared: Pearson only (r² has a clean interpretation as "proportion
      of variance explained" for Pearson; for rank correlations it doesn't).
    - t_statistic, degrees_of_freedom: Pearson only. The p-value for
      Pearson's r comes from a t-test on H0: ρ=0 with
        t = r * sqrt((n-2) / (1 - r²))
        df = n - 2
      Exposing these makes the test behind the p-value transparent.
      Spearman uses a different distribution and is omitted.
    """

    name: str
    coefficient: float
    p_value: float
    n: int
    r_squared: float | None = None
    t_statistic: float | None = None
    degrees_of_freedom: int | None = None


class CorrelateResponse(BaseModel):
    """Full response: raw series, aligned parallel arrays, three statistics, caveats."""

    series_a: Series
    series_b: Series
    aligned_dates: list[str]
    aligned_a: list[float]
    aligned_b: list[float]
    pearson_levels: Statistic
    spearman_levels: Statistic
    pearson_diff: Statistic
    warnings: list[str]

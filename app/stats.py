"""Correlation math and series alignment.

Kept deliberately framework-free (no FastAPI/pydantic imports in the math path)
so these functions are unit-testable without spinning up the app.
"""

from __future__ import annotations

from datetime import date as date_cls
from math import isnan, sqrt

import numpy as np
from scipy import stats as scipy_stats

from .models import Series, Statistic


# Two weekly observations can be dated off by a few days depending on whether
# the source indexes weeks by Sunday (Google Trends) or Monday (our Wikipedia
# aggregator). A tolerance of 3 days is wide enough to absorb that without
# accidentally pairing up observations from different weeks.
ALIGN_TOLERANCE_DAYS = 3


def align(
    series_a: Series,
    series_b: Series,
    tolerance_days: int = ALIGN_TOLERANCE_DAYS,
) -> tuple[list[str], list[float], list[float]]:
    """Align two series on near-matching dates.

    Uses a two-pointer merge on date-sorted points. A pair is accepted when
    the two dates are within ``tolerance_days`` of each other, which handles
    small index offsets between sources without requiring an exact match.

    Returns
    -------
    dates : list[str]
        ISO dates (from series_a) of the accepted pairs.
    xs, ys : list[float]
        Parallel value arrays for series_a and series_b respectively.
    """
    a_sorted = sorted(series_a.points, key=lambda p: p.date)
    b_sorted = sorted(series_b.points, key=lambda p: p.date)

    dates: list[str] = []
    xs: list[float] = []
    ys: list[float] = []

    i = j = 0
    while i < len(a_sorted) and j < len(b_sorted):
        da = date_cls.fromisoformat(a_sorted[i].date)
        db = date_cls.fromisoformat(b_sorted[j].date)
        diff = (da - db).days

        if abs(diff) <= tolerance_days:
            # Accept this pair. Use series_a's date as the canonical label.
            dates.append(a_sorted[i].date)
            xs.append(a_sorted[i].value)
            ys.append(b_sorted[j].value)
            i += 1
            j += 1
        elif diff < 0:
            # a is earlier than b — advance a looking for a match.
            i += 1
        else:
            # b is earlier than a — advance b.
            j += 1

    return dates, xs, ys


def _pearson_t_stat(r: float, n: int) -> tuple[float | None, int | None]:
    """Compute the t-statistic and df for Pearson's r under H0: rho = 0.

    Formula: t = r * sqrt((n-2) / (1 - r^2)),  df = n - 2

    Returns (None, None) for the two edge cases where t is undefined:
    - n < 3 (no degrees of freedom)
    - |r| == 1 exactly (division by zero — p-value is effectively 0 anyway)
    """
    if n < 3:
        return None, None
    denom = 1.0 - r * r
    if denom <= 0:
        return None, n - 2
    return r * sqrt((n - 2) / denom), n - 2


def _pearson_stat(a: list[float], b: list[float], name: str) -> Statistic:
    """Wrap scipy's pearsonr in our Statistic shape, handling edge cases.

    Additionally computes r² (coefficient of determination) and the
    underlying t-statistic + degrees of freedom. These fields are what
    scipy computes internally to derive the p-value — surfacing them makes
    the test transparent to the user.
    """
    n = len(a)
    if n < 2:
        return Statistic(name=name, coefficient=float("nan"), p_value=float("nan"), n=n)

    # scipy >= 1.9 returns a named-tuple-like result; tuple-unpacking still works.
    r, p = scipy_stats.pearsonr(a, b)
    r_f = 0.0 if isnan(float(r)) else float(r)
    p_f = 1.0 if isnan(float(p)) else float(p)

    t_stat, df = _pearson_t_stat(r_f, n)

    return Statistic(
        name=name,
        coefficient=r_f,
        p_value=p_f,
        n=n,
        r_squared=r_f * r_f,
        t_statistic=t_stat,
        degrees_of_freedom=df,
    )


def _spearman_stat(a: list[float], b: list[float], name: str) -> Statistic:
    """Wrap scipy's spearmanr in our Statistic shape."""
    if len(a) < 2:
        return Statistic(name=name, coefficient=float("nan"), p_value=float("nan"), n=len(a))
    rho, p = scipy_stats.spearmanr(a, b)
    return Statistic(
        name=name,
        coefficient=0.0 if isnan(float(rho)) else float(rho),
        p_value=1.0 if isnan(float(p)) else float(p),
        n=len(a),
    )


def compute(
    aligned_a: list[float],
    aligned_b: list[float],
) -> tuple[Statistic, Statistic, Statistic, list[str]]:
    """Compute the three correlation statistics and a list of caveats.

    Returns
    -------
    pearson_levels : Pearson on the raw aligned values.
    spearman_levels : Spearman rank correlation on the raw values (robust to
        monotonic non-linearity and outliers).
    pearson_diff : Pearson on the first differences. This is the
        "trend-stripped" measure — if the two series only correlate because
        they both drift upward over time, this will be close to zero.
    warnings : plain-English caveats worth showing the user.
    """
    if len(aligned_a) != len(aligned_b):
        raise ValueError("aligned_a and aligned_b must be the same length")
    if len(aligned_a) < 2:
        raise ValueError("Need at least 2 aligned observations to compute a correlation.")

    pearson_lv = _pearson_stat(aligned_a, aligned_b, "Pearson (levels)")
    spearman_lv = _spearman_stat(aligned_a, aligned_b, "Spearman (levels)")

    # First-differences: correlate week-over-week CHANGES rather than levels.
    # This is the standard trick for removing spurious trend-driven correlation.
    diff_a = list(np.diff(np.asarray(aligned_a, dtype=float)))
    diff_b = list(np.diff(np.asarray(aligned_b, dtype=float)))
    pearson_d = _pearson_stat(diff_a, diff_b, "Pearson (first differences)")

    warnings: list[str] = _build_warnings(pearson_lv, pearson_d, len(aligned_a))
    return pearson_lv, spearman_lv, pearson_d, warnings


def _build_warnings(pearson_lv: Statistic, pearson_d: Statistic, n: int) -> list[str]:
    """Emit human-readable caveats based on the computed statistics."""
    warnings: list[str] = []

    if n < 30:
        warnings.append(
            f"Small sample (n={n}). Correlation coefficients and p-values are unreliable "
            "with this few observations."
        )

    # Trend-driven correlation heuristic:
    # If |r on levels| is meaningfully large but |r on first differences| is
    # much smaller, the correlation is mostly explained by shared trend rather
    # than genuine week-to-week co-movement.
    lv_r = abs(pearson_lv.coefficient)
    dv_r = abs(pearson_d.coefficient)
    if lv_r > 0.5 and dv_r < lv_r * 0.5:
        warnings.append(
            "The correlation appears to be driven by shared trend. The first-difference "
            f"correlation (r={pearson_d.coefficient:.2f}) is much smaller than the levels "
            f"correlation (r={pearson_lv.coefficient:.2f}) — the two series drift together "
            "over time but don't necessarily move together week-to-week."
        )

    # Significance ≠ effect size: with large n, even tiny r values are 'significant'.
    if n > 200 and lv_r < 0.15 and pearson_lv.p_value < 0.05:
        warnings.append(
            "With a sample this large, even a very weak correlation can be 'statistically "
            "significant' (low p-value). Focus on the coefficient (effect size), not the p-value."
        )

    return warnings

# Coefficient Calculator

A small FastAPI web app that computes correlation coefficients (and p-values) between any two user-provided topics, using public time-series data as the underlying signals.

## What it does

1. You enter two topics (e.g., `coffee` and `productivity`) and pick a data source for each.
2. Each topic is mapped to a weekly time series:
   - **Google Trends** — weekly search interest (accepts arbitrary phrases).
   - **Wikipedia pageviews** — weekly aggregate of daily pageviews for the best-matching article.
3. The two series are aligned on their overlapping weeks (with a 3-day tolerance so Trends' Sunday-indexed weeks line up with Wikipedia's Monday-indexed weeks).
4. The app computes three correlation statistics:
   - **Pearson on levels** — the "raw" linear correlation.
   - **Pearson on first differences** — correlation of week-over-week *changes*. Strips out shared trend.
   - **Spearman rank correlation** on levels — robust to outliers and monotonic non-linearity.
5. Results display with a dual-axis chart of the two series and plain-English caveats (small sample, trend-driven correlation, etc.).

## Why first differences?

Two series that both trend upward over time will show an impressive Pearson r on levels even if they're unrelated. Correlating first differences removes the shared trend and tells you whether the two series actually move together week-to-week, not just drift together over a decade. The app shows both numbers so you can see when they diverge — a big gap between the two is the single most important "interpret with caution" signal.

## Project layout

```
coefficient-calculator/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI app & routes
│   ├── models.py            # Pydantic request/response schemas
│   ├── stats.py             # Alignment + correlation math
│   └── sources/
│       ├── __init__.py
│       ├── trends.py        # Google Trends via pytrends
│       └── wikipedia.py     # Wikipedia pageviews via Wikimedia REST API
├── static/
│   └── index.html           # Single-page frontend (vanilla JS + Chart.js)
├── pyproject.toml
├── .gitignore
└── README.md
```

## Setup

Requirements: **Python 3.10+** (3.11+ recommended — matches the stack preferences noted in your personal dotfiles).

```bash
cd coefficient-calculator

# Create a project-local virtual environment (never install into system Python).
python3 -m venv .venv

# Upgrade pip, then install the project in editable mode.
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e . 2>&1 | tee /tmp/pip-install.log
```

If `uvloop` or `httptools` fail to compile on macOS, run `xcode-select --install` and re-run the install. (The `[standard]` extra on uvicorn pulls in C-extension packages that need the command-line toolchain.)

Verify the install:

```bash
.venv/bin/python -c "import app.main; print('ok')"
```

## Run the app

```bash
.venv/bin/python -m uvicorn app.main:app --reload --port 8000
```

Open [http://localhost:8000](http://localhost:8000) in your browser. The API is also directly available at:

- `POST /api/correlate` — JSON body: `{topic_a, topic_b, source_a, source_b, timeframe}`
- `GET  /api/health`
- `GET  /docs` — auto-generated OpenAPI docs (via FastAPI)

### Example API call

```bash
curl -X POST http://localhost:8000/api/correlate \
  -H "Content-Type: application/json" \
  -d '{
    "topic_a": "coffee",
    "topic_b": "productivity",
    "source_a": "google_trends",
    "source_b": "google_trends",
    "timeframe": "5y"
  }'
```

## Statistical caveats surfaced in the UI

- **Small sample** (n < 30): coefficients and p-values are noisy — don't over-interpret.
- **Trend-driven correlation**: when Pearson on levels is high but Pearson on first differences is much smaller, the correlation is largely explained by common trend rather than genuine co-movement.
- **Statistical significance ≠ effect size**: with n > 200, even r = 0.1 gets p < 0.05. Report the coefficient, not just the p-value.

## Known limitations — tighten these before hosting publicly

- **Rate limits.** Google Trends is an unofficial API and will 429 under load. Before hosting, add:
  - In-memory LRU cache keyed on `(source, phrase, timeframe)` for the duration of the session.
  - Optional Redis-backed cache for cross-request reuse. A 24-hour TTL is plenty — both Trends and Wikipedia update slowly.
- **Wikipedia disambiguation.** The current resolver picks the top search hit, which is usually right but can be wrong for ambiguous phrases (e.g., "apple" → Apple Inc. vs. the fruit). A future version should return the candidate list and let the user confirm the article before running.
- **CORS.** `allow_origins=["*"]` is fine for local dev but must be tightened to your actual frontend domain before deploying.
- **No auth / rate limiting on our side.** If you host publicly, add at least per-IP rate limiting (e.g., `slowapi`) to protect the upstream APIs from abuse on your behalf.
- **No persistence.** Every request hits upstream. A background job that pre-warms popular topics, plus the cache mentioned above, would significantly improve perceived latency.
- **Single-region Wikipedia data.** The app queries `en.wikipedia.org` only. Extending to other languages would require a language selector in the UI.

## Future improvements worth considering

- **Lagged correlation.** Does topic A lead topic B by k weeks? One extra pass over the aligned series per lag; trivially added.
- **Rolling correlation.** Is the relationship stable or did it only hold in one era? A rolling-window r over time would be very illustrative on the chart.
- **More data sources.** FRED (economic indicators), NOAA (weather), Yahoo Finance (tickers), data.gov. Each becomes its own adapter in `app/sources/`.
- **Detrending options.** Beyond first differences, offer a "remove linear trend" toggle (residuals from OLS on time) for users who want a different trend-stripping approach.

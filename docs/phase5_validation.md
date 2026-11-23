> ## Correction (Phase 8a)
>
> The text below is kept as originally written. These points in it are wrong or unsupported:
>
> - A percentile "among 1 peer" carries no information; the MCO example does not show that industry comparison works.
> - The Excel download was clicked without error; the downloaded file was not opened.

# Layer 1 Validation — Phase 5 (industry percentile + Streamlit app)

## 1. Scope

Finished the remaining `industry.py` scope from the brief (§4:
*"Comparador de industria: Percentil de la empresa dentro de su código SIC
usando frames"*) — Phase 3 only built the peer **average** (needed for
R&D/Preferred Stock's relative scoring). This phase adds:
- `compute_percentile()` — direction-aware (a `lower_is_better` metric like
  CapEx% ranks a *lower* value as a *higher* percentile, consistently
  "higher percentile = better" regardless of the metric's own direction)
- Percentile + average now attached to **every** metric block in the
  report when `compute_industry=True`, not just the 2 relative-scored ones
- `app.py`, a Streamlit page: ticker input, scorecard with Plotly trend
  charts, red flags, context warnings, JSON/Excel/HTML downloads, and a
  SQLite-backed report history (`src/db.py`'s new `ReportHistory` class,
  per the brief's own `db.py` spec: "caché de EDGAR e historial de reportes")

## 2. Real bugs found by actually running the app (not just unit tests)

Per house rule, UI changes get verified in a real browser, not just
claimed. Doing that caught two bugs unit tests alone would have missed:

1. **`sqlite3.ProgrammingError: SQLite objects created in a thread can
   only be used in that same thread.`** Streamlit reruns the script in a
   different thread than the one that created the cached `EdgarCache`/
   `ReportHistory` connections (`st.cache_resource` shares the object
   across reruns, but not necessarily the thread). Fixed by passing
   `check_same_thread=False` to `sqlite3.connect()` — safe here since
   there's no genuine concurrent access, just a single desktop user whose
   requests land on varying threads.
2. **Unreadable raw values in the UI**: `gross_profit_margin` showing as
   `0.6162574831563797` instead of `61.6%`. Added `format_metric_value()`
   to `report.py` (percentage / dollar / years / multiple formatting by
   metric type) and wired it into `app.py`, `to_excel`, and `to_html` — not
   just the UI, since the same raw-number problem existed in all three
   export formats once actually looked at.

## 3. End-to-end browser verification (screenshots taken, not just assumed)

- KO analyzed → score 21/26 (80.8%), 🟢 GREEN, buyback-distortion warning
  and both red flags from Phase 4 rendered correctly
- WMT analyzed → score 17/28 (60.7%), 🟡 YELLOW, including the `pe_above_40`
  red flag — confirms the live pricing path works end-to-end in the UI
- Gross Profit Margin card expanded → formula, explanation, and a real
  10-year Plotly line chart of KO's actual gross margin history rendered
  correctly
- MCO analyzed with "Compare against industry peers" checked → Gross
  Profit Margin card showed **"Industry: 100th percentile among 1 peers
  (EFX)"** — peer discovery, percentile computation, and the report
  layer all connected correctly in the live app
- Report history persisted **across a full server restart** (the SQLite
  file survives process restarts, as intended) — KO's report from before
  the restart was still in the sidebar afterward
- Clicking a sidebar history entry correctly reloaded that exact report
  without re-fetching data
- Excel download triggered with no error after the formatting fix

## 4. Known minor UX gap

Clicking a history entry in the sidebar loads that report but doesn't
sync the ticker text input box (it still shows whatever was last typed).
Cosmetic only — the loaded report itself is correct — but worth fixing
before this goes in front of an end user.

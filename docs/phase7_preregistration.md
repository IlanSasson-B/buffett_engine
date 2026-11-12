# Phase 7 — Target B pre-registration

Written and committed **before** any Target B model is trained or any
result is seen, so the primary specification cannot be chosen after the
fact. Every specification below is reported in full, whatever its result.

## Primary specification (fixed)

- **Horizon:** 12 months.
- **Entry cadence:** annual — one entry per original 10-K.
- **Benchmark:** S&P 500 total return (SPY adjusted close).
- **Primary model:** LightGBM with the guide's fundamentals plus entry P/E
  (as earnings yield E/P), sigmoid-calibrated.
- **Primary validation:** walk-forward by entry year with date-based purge
  and a 365-day embargo; metrics pooled over all out-of-fold predictions.
- **Primary metric:** AUC with a 95% confidence interval from a two-way
  cluster bootstrap (company × entry year, 1,000 resamples).
- **Primary comparisons:** LightGBM vs. the Buffett-score baseline and vs.
  the P/E-only baseline, as paired bootstrap differences in AUC.

## Robustness specifications (all reported, none promoted)

| Cadence | Horizons |
|---|---|
| Annual | 36, 60 months |
| Quarterly (10-K and 10-Q entries) | 12, 36, 60 months |

Each runs the identical pipeline, models, baselines, and bootstrap.

## Definitions fixed in advance

- **Entry date:** original filing date of the 10-K (or 10-Q) + 3 calendar
  days. Entry price = first trading day on or after the entry date (entry
  dropped if none within 10 days). Only timely original filings count
  (10-K filed ≤150 days after period end, 10-Q ≤90 days), so a period first
  seen as a comparative column in a later filing doesn't create a stale entry.
- **Exit:** entry date + horizon; first trading day on or after it.
- **Return:** total return from adjusted close, company minus SPY over the
  same dates (excess return).
- **Label:** tercile of excess return within the entry cohort (entry year
  for annual, entry year-quarter for quarterly). Top third = 1, bottom
  third = 0, middle third dropped. Cohorts with fewer than 9 companies are
  dropped.
- **Features:** the guide's 16 metrics from the latest annual report known
  on the entry date (as-of-correct, Phase 6) plus entry earnings yield
  (as-filed diluted EPS ÷ un-split entry price). E/P instead of P/E so
  loss years stay defined.
- **Models:** LightGBM with E/P; LightGBM without E/P; logistic regression
  (all features). LightGBM tuned with Optuna (8 trials) inside each training
  fold, then sigmoid-calibrated (3-fold).
- **Baselines:** random; Buffett checklist score (no ML); P/E-only (logistic
  regression on E/P alone); "same as last time" (the company's most recent
  cohort percentile whose window had already closed by the entry date).
- **Folds:** a test fold is one entry year. Training rows must have
  `exit_date + 365 days < first entry in the test year`, and a fold needs at
  least 3 distinct training years.
- **Final holdout:** last 2 entry years, purged the same way, evaluated once.
- **Second validation:** GroupKFold by company (5 folds), reported alongside.
- **Fold rule (brief §6.3):** the model "beats" a baseline if it has lower
  log-loss in the majority of walk-forward folds.
- **Sector breakdown:** primary-spec out-of-fold predictions grouped by SEC
  SIC-derived sector, with the same two-way bootstrap. Descriptive only — no
  sector-relative target in this phase.
- **Sensitivity:** cohort bootstrap (resampling whole entry-year cohorts) for
  the primary spec only.

## Known limitations stated in advance

- **Survivorship bias:** all 60 companies exist today. Delisted companies
  were tested (MON, WFM, TWX, RSH, BBBYQ, SHLDQ) and have no price history in
  yfinance, so they cannot be included. Results likely overstate how well
  any rule picks winners from the full historical universe.
- **Overlapping windows:** quarterly entries and long horizons create
  heavily overlapping returns; the effective sample size is close to the
  number of non-overlapping windows (~159 at 60 months), not the row count.
- **Quarterly cadence** uses the latest annual fundamentals known at entry,
  not trailing-twelve-month fundamentals.

## Amendment 1 (made before any model was trained)

A unit test showed the exit was measured from the *target* entry date
(filing + 3 days) instead of the actual entry trading day. When the target
fell on a weekend, the window came out 1–2 days short of the horizon.
**Exit is now measured from the actual entry trading day**, so every return
window lasts at least the full horizon. No other definition changed, and no
Target B result had been computed when this change was made.

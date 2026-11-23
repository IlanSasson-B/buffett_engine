> ## Correction (Phase 8a)
>
> The text below is kept as originally written. These points in it are wrong or unsupported:
>
> - The inputs had the Phase 8a data bugs, XOM was silently dropped, and GE and MMM were in the wrong sector.
> - Walk-forward was purged against the holdout without need (36m ran 1 fold instead of 5; 60m ran 0 instead of 1), and the explanation given for 60m was wrong.
> - "Almost certainly leakage" was too strong: the sector check was fitted on the labels it predicted. It is an untested hypothesis.
> - P/E-only time-ordered AUCs ranged 0.42–0.64 (not 0.61); adding P/E moved AUC by up to 0.033 (not under 0.03).
> - That survivorship bias makes the results "more optimistic" was not established; its direction here is unknown.
> - Non-overlapping windows overstate the effective sample: companies share years, and there are only 16 annual cohorts.
> - Original tables: `superseded/phase7_results_tables.md`. Corrected rerun: `phase8a_target_b_tables.md`.

# Capa 2 Validation — Phase 7 (Target B: forward returns vs. the S&P 500)

Pre-registration: `docs/phase7_preregistration.md` (committed before any
training, plus one amendment also committed before training). Every number
below comes from `docs/phase7_results_tables.md`, which is generated
directly from the run output by `scripts/render_phase7_tables.py`.

## 1. Bottom line

**No specification shows an edge that holds up when the model is tested
on years it has not seen.** The primary result is a clear null:

| Primary spec: 12 months, annual entries, walk-forward | AUC [95% CI] |
|---|---|
| LightGBM + P/E (primary model) | 0.508 [0.403, 0.623] |
| Baseline: P/E only | 0.546 [0.417, 0.660] |
| Baseline: Buffett score (no ML) | 0.475 [0.352, 0.605] |
| Baseline: random | 0.556 [0.437, 0.671] |

- The primary model does not beat the P/E-only baseline (ΔAUC −0.038
  [−0.201, +0.138]) or the Buffett-score baseline (+0.034 [−0.128, +0.226]).
- The cohort bootstrap (sensitivity) gives the same answer with tighter
  intervals: 0.508 [0.450, 0.582].
- On the untouched final holdout (2024–2025 entries) the primary model
  scores 0.400 [0.205, 0.593].
- **Verdict under the brief's acceptance rule: not accepted.** The model
  must beat every baseline, and it doesn't beat P/E-only (3 of 7 folds).

This matches the brief's own expectation for Target B ("se espera una señal
modesta"), and is weaker than that: with this universe and these features,
there is no measurable signal at 12 months.

## 2. The brief's fold rule passes for a misleading reason

The brief's §6.3 rule counts a "win" when the model has lower log-loss than
a baseline in most folds. The primary model wins 7/7 against the Buffett
score and the random baseline. That does **not** mean it ranks companies
better. LightGBM is sigmoid-calibrated, so its predictions sit close to 0.5
(log-loss ≈ 0.69). The Buffett score (often 0.8+) and random draws aren't
probabilities at all, and log-loss punishes them for that. AUC, the
pre-registered primary metric, measures whether the model ranks winners
above losers, and it shows no difference. Recommendation for future
phases: apply the fold rule to AUC, or calibrate every baseline before
comparing log-loss.

## 3. Robustness specs, all reported

AUC of the primary model [95% CI, two-way bootstrap]:

| Spec | Walk-forward (new years) | Final holdout | GroupKFold (new companies) |
|---|---|---|---|
| **annual 12m (primary)** | **0.508 [0.403, 0.623]**, 7 folds | 0.400 [0.205, 0.593] | 0.508 [0.424, 0.591] |
| annual 36m | 0.637 [0.436, 0.829], 1 fold, n=37 | 0.557 [0.374, 0.734] | 0.726 [0.593, 0.835] |
| annual 60m | no valid folds | 0.458 [0.264, 0.637] | 0.739 [0.566, 0.877] |
| quarterly 12m | 0.521 [0.439, 0.619], 8 folds | 0.509 [0.375, 0.645] | 0.455 [0.379, 0.529] |
| quarterly 36m | 0.680 [0.468, 0.834], 3 folds | 0.592 [0.396, 0.765] | 0.764 [0.653, 0.856] |
| quarterly 60m | no valid folds | 0.489 [0.315, 0.654] | 0.744 [0.607, 0.882] |

Every confidence interval from a time-ordered test (walk-forward or final
holdout) includes 0.5.

**Why the 60-month specs have no walk-forward folds:** each training
window must close plus a 365-day embargo before the test year starts. At
60 months, the earliest test year that still has 3 earlier training years
falls inside the final holdout. The holdout and GroupKFold still ran.

### The GroupKFold results at 36 and 60 months are almost certainly leakage

At long horizons, GroupKFold shows AUC 0.73–0.76, and beats P/E-only with
intervals clear of zero (e.g. annual 36m: +0.239 [+0.074, +0.406]). The
time-ordered tests on the same specs don't. GroupKFold keeps each company
out of its own training set, but the training set still contains *other*
companies from the *same years*. With overlapping 3–5 year windows, the
model can learn which kinds of companies won in a given era, which is
look-ahead in time.

A check supports this. Using just each sector's top-tercile rate over the
pooled sample as the "prediction" (an in-sample upper bound, not a usable
model), GroupKFold reaches AUC 0.70–0.74. That's about what LightGBM scores.
In the final holdout, sector is just as predictive in hindsight (Technology
landed in the top tercile 73–78% of the time in 2020–2023 entries). Yet a
model trained only on earlier years reaches 0.46–0.59. The patterns it
learned did not carry forward in time. **Conclusion: the GroupKFold result
reflects which sectors won over the sample period, not a durable
company-level signal.** For return targets, only time-ordered validation
should count.

## 4. P/E: with vs. without, and P/E alone

- **Adding P/E to LightGBM changes nothing.** The difference is within
  ±0.03 AUC in every spec and every validation, e.g. −0.004 [−0.044, +0.038]
  in the primary.
- **P/E alone** is also near chance in time-ordered tests: 0.546 (primary
  walk-forward), 0.42–0.61 across all walk-forward and holdout results.
- The entry P/E is computed correctly. Yahoo's split-adjusted price is
  un-adjusted back to the actual traded price (AAPL Nov 2019: $255.82, not
  $64), so it is on the same share basis as the as-filed EPS. Without this
  fix, P/E would have been off by a factor of 4 (AAPL) to 40+ (NVDA) for
  every company that split later.

## 5. Calibration (primary spec)

Sigmoid calibration did its job in the narrow sense: the model doesn't
claim confidence it doesn't have. Predictions range from 0.31 to 0.68, and
observed top-tercile rates per quintile run 0.47–0.57, with no consistent
upward slope. There is nothing for calibration to sharpen.

## 6. By sector (primary spec, descriptive only)

No sector shows a reliable result. The widest sector (Technology, 75
out-of-sample rows, 16 companies) reaches 0.574 [0.326, 0.798]; every
sector interval includes 0.5. Several sectors have under 30 rows and
intervals spanning almost the whole 0–1 range, so they can't support any
sector-level claim. A sector-relative target is the next phase (brief §12).

## 7. Sample actually used

| Spec | Labeled rows | Companies | Non-overlapping windows |
|---|---|---|---|
| annual 12m (primary) | 585 | 59 | 835 |
| annual 36m | 508 | 59 | 269 |
| annual 60m | 430 | 59 | 158 |
| quarterly 12m | 2,335 | 59 | 884 |
| quarterly 36m | 2,021 | 59 | 278 |
| quarterly 60m | 1,706 | 59 | 164 |

These differ slightly from the preliminary count reported before the run
(e.g. 159 → 158 non-overlapping windows at 60m) because the final pipeline
drops non-timely first filings, per the pre-registration. 59 of the 60
companies have usable entries. Every sample above has the survivorship
bias documented in brief §9, which likely makes these results **more
optimistic**, not less.

## 8. What was built

- `src/prices.py`: daily history with `adj_close` (total return) and
  `raw_close` (split un-adjusted, for P/E); `first_on_or_after` never looks
  backward in time.
- `src/normalizer.py`: `get_original_filing_events` — original 10-K/10-Q
  filing dates, timely filings only.
- `src/target_b.py`: entries, excess returns vs. SPY, cohort terciles,
  as-of features, "same as last time" baseline that only uses cohorts that
  had fully closed.
- `src/ml/cv.py`: walk-forward and holdout purged by actual dates (exit
  date + 365-day embargo).
- `src/ml/bootstrap.py`: two-way (company × entry year) and cohort
  bootstraps, with paired model comparisons.
- `src/ml/train.py`: sigmoid-calibrated LightGBM, single-feature baseline.
- `src/ml/evaluate_b.py`: models, baselines, out-of-fold predictions, fold
  rule.
- `src/sectors.py`, `config/sic_sectors.json`: SIC → sector.
- `scripts/run_phase7_target_b.py`, `scripts/render_phase7_tables.py`.

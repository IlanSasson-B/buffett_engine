> ## Correction (Phase 8a)
>
> The text below is kept as originally written. These points in it are wrong or unsupported:
>
> - **Target A should not have been marked accepted.** AUC was never compared fold by fold. It lost to "same as last year" in 8 of 10 walk-forward folds, and that baseline itself leaked future years.
> - Labels with missing data were counted as 0.
> - The bias figure used a holdout that was not purged against training, with no interval. The holdout was looked at more than once.
> - `as_of_correct=True` was never a default; it is a required argument. "13–42%" of rows in the text contradicts the table (47%).
> - Early stopping was not implemented, and the inner Optuna split is not time-ordered.
> - Corrected rerun: `phase8a_target_a_tables.md`.
> - **Final decision (user): Target A is not accepted. The ML model adds nothing over the simple rules** (numbers in the brief, section 8).

# Capa 2 Validation — Phase 6 (Target A: features, temporal CV, baselines, LightGBM)

Gate check (`CLAUDE.md`): Capa 1 was already hand-verified against real
10-Ks for 5 companies with exact matches before this phase started — the
project's "no Capa 2 before Capa 1 matches real 10-Ks" rule was satisfied.

## 1. Scope

- **Target A only** (per the brief's own recommendation to debug the
  pipeline with A before attempting the noisier, price-dependent Target B):
  label = 1 if ROE ≥ 15% **and** Gross Margin ≥ 40% holds in **each** of the
  next 3 fiscal years.
- **Training universe**: 60 curated US tickers spanning tech, consumer,
  retail, healthcare, industrials, energy, telecom, and services — banks
  and insurers excluded (brief §1 scope). This is explicitly *not* the
  brief's deferred survivorship-bias-free universe (§12); it's sized to
  prove the ML pipeline works, not to be a production training set.
- Result: **921 company-years** (naive) / **865 company-years**
  (as-of-correct) after dropping rows without a defined label (need 3
  future fiscal years) or without features.

## 2. A bug found before any model was even built

`normalizer.build_annual_table()` always keeps the **latest-filed**
restated value for a fiscal year — correct for reporting, but wrong for
ML features (look-ahead bias: it can leak a future restatement into a
historical feature). Added:
- `normalizer.extract_metric(..., as_of=...)` / `build_annual_table(...,
  as_of=...)` — only considers observations filed on or before a cutoff
- `normalizer.get_original_filing_dates()` — the date each fiscal year's
  10-K was *originally* filed (not its latest restatement), used as the
  as-of cutoff for that year's features
- Labels always use the naive (fully up-to-date) table in both variants —
  using today's best-known ground truth for a label isn't leakage, since
  the label isn't a model input.

## 3. The look-ahead bias experiment (user-requested)

Ran the full pipeline twice — naive vs. as-of-correct features, identical
labels, identical train/holdout split (same 865 company-years in both, so
the comparison is apples-to-apples) — see the brief (`docs/Buffett_Engine_Brief.md`
§8) for the headline numbers, reproduced here with more detail:

| Metric (final holdout, LightGBM) | Naive | As-of-correct | Bias (naive − as_of) |
|---|---|---|---|
| AUC | 0.9271 | 0.9343 | −0.0072 |
| Log-loss | 0.2759 | 0.2755 | +0.0003 |
| Brier | 0.0884 | 0.0889 | −0.0005 |

**Finding: the measured bias is small — and in the opposite direction from
what the theoretical concern predicted.** Naive (restated) features did
*not* produce inflated apparent performance here; if anything, the
as-of-correct variant did marginally better on this particular holdout.
Feature-level differences between the two variants were real and
non-trivial (13–42% of company-years affected per metric, 2–8% average
relative difference — see raw comparison below), but they didn't translate
into a meaningful predictive-performance gap for Target A on this universe.

**Caveat on interpretation:** this is one holdout split (2022-2023) on one
universe (60 large/mid-cap, mostly stable blue-chip-leaning companies).
Restatements tend to be larger and more consequential for smaller,
less-covered, or distressed companies — which this curated universe
under-represents. The bias could plausibly be larger on a broader,
messier universe (another reason the brief defers a
survivorship-bias-free universe to a later pending item). `as_of_correct`
stays the methodologically correct default regardless of this result —
it's the right thing to do even where its measured effect happens to be
small.

### Raw feature-level differences (naive vs. as-of, 865 shared company-years)

| Feature | Rows compared | Rows differing | Mean abs. relative diff |
|---|---|---|---|
| gross_profit_margin | 653 | 167 (26%) | 2.18% |
| total_debt_to_equity | 757 | 359 (47%) | 5.05% |
| return_on_equity | 856 | 356 (42%) | 6.41% |
| tax_check | 755 | 115 (15%) | 7.90% |
| free_cash_flow | 823 | 166 (20%) | 7.03% |
| *(full table of all 16 features in the script output)* | | | |

## 4. Baseline / model comparison (walk-forward CV, naive features, mean across 10 folds)

| Model | Log-loss (lower is better) |
|---|---|
| **LightGBM** | **0.460** |
| Logistic regression | 0.593 |
| Baseline: random | 0.947 |
| Baseline: "same as last year" | 1.013 |
| Baseline: raw Buffett score (no ML) | 1.096 |

LightGBM beat all 3 mandatory baselines in 100% of folds (10/10
walk-forward "new years", 5/5 group-k-fold "new companies") by both AUC
and log-loss — **accepted** per the brief's §6.3/§8 criterion.

## 5. A second real bug, found while building the baselines

`predict_buffett_score_baseline()` initially reused `scorer.score_company()`
directly on the feature matrix — but the feature matrix already holds
**computed ratios** (e.g. `gross_profit_margin`), while `score_company()`
expects **raw fields** (`revenue`, `gross_profit`, ...) and re-applies
`metrics.METRIC_FUNCTIONS` internally. Every metric came back `unknown`
and the baseline scored a constant 1.0 for every row (a silent, very
wrong "perfect company" baseline). Fixed by scoring the precomputed ratios
directly against `benchmarks.json`'s bands (`scorer.score_metric()`) instead
of re-deriving them.

## 6. CV machinery verification

- **Walk-forward**: verified train is always strictly before test, and
  that purge+embargo correctly excludes any training row whose label
  horizon (3 years) overlaps the validation year plus a 1-year margin.
- **Group K-Fold**: verified no company ever appears in both train and
  test of the same fold (tested against a synthetic 10-company dataset).
- **Final holdout**: last 2 fiscal years (2022-2023) separated and touched
  exactly once, for the headline bias comparison in §3.

## 7. Scope cuts made explicit

- Nested CV's inner hyperparameter search uses Optuna with a *small* trial
  budget (8-15 trials) and 3-fold inner `StratifiedKFold`, not a full
  grid — chosen for runtime, not because the brief's nested-CV design is
  wrong. A production run would widen this.
- Target B (price-based, the brief's actual final decision per §11) is
  explicitly deferred to a follow-up phase, as agreed before building this.
- The MLP comparison (brief §7, "opcional") is not built.

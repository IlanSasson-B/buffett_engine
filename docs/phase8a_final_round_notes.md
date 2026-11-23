# Phase 8a — last Layer 1 round: notes

Numbers: `docs/phase8a_layer1_criterion.md` (criterion), `docs/Buffett_Engine_Brief.md` §8. No figure here is transcribed.

**Outcome: the pre-registered criterion was not met (all four conditions fail). Layer 1 is not closed as beta.** The engine (`b6d18ef`) and the line patterns (`39f7b4e`) were not changed after the first pass.

## Deviations and caveats

- The pre-registration did not say what to do when the calibration slope is not positive. I decided, before any Target B result existed, to leave those folds uncalibrated (a negative slope would invert the model's ranking). Calibrated and uncalibrated folds are pooled in the same AUC.
- The regression check run after the rules, before the first pass, printed one fact about a drawn company: AMD's count of years with depreciation data fell. No value was shown and nothing was changed because of it.
- The patterns use one per-filing exception where the two 10-Ks of a company differ, and a reader change for total rows without a label; sets 1–3 were unchanged by it (checked before the first pass).
- The regression baseline accepted after the first pass includes set 4; its differences are only added entries.
- The "10 of 14" minimum gates the displayed verdict. The Buffett-score baseline in Layer 2 is still the plain percentage.
- Target B GroupKFold mixes calendar years between train and test; it is not a time-ordered test.

## Causes (after the measurement, `results/phase8a/diagnose_set4.csv`)

- DIS tags interest expense with a negative sign in companyfacts, so its ratio is always green; and its `OperatingIncomeLoss` tag is not a line of the income statement.
- AMD: no total D&A tag in the map covers it (FY2022 total is under another tag); for FY2025 the sum of components is not the cash-flow total. Pretax income uses a tag that includes equity income.
- SBUX: cost line under `ProductionAndDistributionCosts`, not mapped. DIS: cost of services and of products not found under any tag with the 10-K total.
- Preferred stock: no tag when a company has none, rated unknown.
- The interest rule changed no interest value in the drawn set. It cannot see net interest tagged as `InterestExpense` without net or income tags.

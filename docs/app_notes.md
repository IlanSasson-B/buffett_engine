# App notes

Run with `python3 -m streamlit run app.py` (only reachable from this computer, see `.streamlit/config.toml`).

## What it accepts
- 10-K filers in the SEC's ticker list. A class dot is accepted (`BRK.B` is read as `BRK-B`).
- Rejected with a message: not a ticker, unknown ticker, foreign filers (20-F, 40-F), companies without a 10-K, banks and insurers.
- Banks and insurers (`config/out_of_scope.json`): SIC 6000–6099 and 6300–6399, plus any company whose customer deposits are at
  least 10% of assets in its last 10-K (some banks have another SIC, such as GS 6211 and AXP 6199). Health insurers such as UNH
  fall in 6324. CVS, which owns an insurer, has a retail SIC and is accepted.
- Other financial and real-estate companies (SIC 6100–6799) are accepted with a warning.
- None of the 60 companies of the study is rejected.

## Saved reports
- A report stores its own yearly values and thresholds; charts are never recomputed with newer data.
- `engine_version` is a fingerprint of the files that decide results (`src/version.py`). A report with another fingerprint is
  labelled "older engine" and can be regenerated. Reports saved before this version show a reduced view.

## Trends
- 10Y, 5Y and 1Y are the last 10, 5 and 2 fiscal years; the table shows the years that really have data.
- CAGR is not shown: it is not meaningful for ratios, and `windows.py` computes it on the number of values, not on elapsed years.
- 6M (TTM) is not in the app: quarterly figures have not been checked against 10-Q filings.

## Known limits
- Colors always come from the guide's fixed thresholds (`docs/fixed_threshold_rule_change.md`).
- There is no industry comparison in the app: too few companies would have 5 useful peers: 12 of 60 in their size band and 18 of 60
  between 0.1 and 10 times their size (`docs/industry_peers_measurement.md`, `docs/industry_peers_measurement_wide.md`). Pending. `src/industry.py` remains, unused by the app.

## Local cache
- Downloads are limited to 200 MB (`config/cache_policy.json`), oldest deleted first, after each analysis. To clean and shrink the file
  by hand: `python -m scripts.clean_cache` (`--dry-run` to see what it would delete).
- Never deleted: the data of the 60 study companies (the study scripts read it), saved reports and `.cache/filings` (evidence
  of the 10-K verifications). They are not counted in the limit.
- The regression check reads its own read-only copy, `frozen/regression/` (`src/frozen.py`), and the 10-K documents in `.cache/filings`:
  using the app cannot change its result. To replace the copy, delete it and run `python -m scripts.freeze_regression_data "reason"`.

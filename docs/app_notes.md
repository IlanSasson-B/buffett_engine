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
- Industry peers (only when the box is ticked) decide the color of R&D and preferred stock only if at least 5 peers have that figure;
  otherwise the guide's fixed threshold applies and the report says so. The percentile is hidden below 5 peers. Where the peers come
  from and which of the 60 companies change color: `docs/industry_rule_change.md`.
- Peers are looked for in the SEC frame of December of the report's fiscal year. Companies whose fiscal year is already labelled with
  a year not yet closed (for example AAPL FY2026 in November 2026) are not in that frame and get no peers until it exists.
- The industry comparison is slow the first time and depends on yfinance.

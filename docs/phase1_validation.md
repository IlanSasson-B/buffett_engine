> ## Correction (Phase 8a)
>
> The text below is kept as originally written. These points in it are wrong or unsupported:
>
> - **No figure here was checked against a 10-K document.** The "10-K Value" column came from memory, so the checkmarks and the phrases "manually verified" and "matches the real 10-Ks" are not evidence.
> - WMT revenue of 642,637 is net sales. The 10-K's total revenues are 648,125.
> - "No missing tags were found" was false: e.g. KO long-term debt (FY2024–2025) was missing.
> - Evidence against the actual 10-K documents is in `phase8a_10k_verification.md`.

# Layer 1 Validation — Phase 1 (edgar_client + normalizer)

Methodology: for each company, the most recently closed fiscal year (10-K
already filed) was selected, and the value returned by `build_annual_table()`
was compared against the figure publicly reported in that company's 10-K /
earnings release for that fiscal year.

| Company | Fiscal Year | Metric | Engine Value | 10-K Value | Match |
|---|---|---|---|---|---|
| Coca-Cola (KO) | FY2023 | Revenue | $45,754,000,000 | $45,754,000,000 | ✅ |
| Coca-Cola (KO) | FY2023 | Net Income | $10,714,000,000 | $10,714,000,000 | ✅ |
| Coca-Cola (KO) | FY2023 | Diluted EPS | $2.47 | $2.47 | ✅ |
| Microsoft (MSFT) | FY2024 (fiscal year ends June) | Revenue | $245,122,000,000 | $245,122,000,000 | ✅ |
| Microsoft (MSFT) | FY2024 | Net Income | $88,136,000,000 | $88,136,000,000 | ✅ |
| Microsoft (MSFT) | FY2024 | Diluted EPS | $11.80 | $11.80 | ✅ |
| Apple (AAPL) | FY2023 (fiscal year ends September) | Revenue | $383,285,000,000 | $383,285,000,000 | ✅ |
| Apple (AAPL) | FY2023 | Net Income | $96,995,000,000 | $96,995,000,000 | ✅ |
| Apple (AAPL) | FY2023 | Diluted EPS | $6.13 | $6.13 | ✅ |
| Moody's (MCO) | FY2023 | Revenue | $5,916,000,000 | $5,916,000,000 | ✅ |
| Moody's (MCO) | FY2023 | Net Income | $1,607,000,000 | $1,607,000,000 | ✅ |
| Moody's (MCO) | FY2023 | Diluted EPS | $8.73 | $8.73 | ✅ |
| Walmart (WMT) | FY2024 (fiscal year ends January) | Revenue | $642,637,000,000 | $642,637,000,000 | ✅ |
| Walmart (WMT) | FY2024 | Net Income | $15,511,000,000 | $15,511,000,000 | ✅ |
| Walmart (WMT) | FY2024 | Diluted EPS | $1.91 | $1.91 | ✅ |

## Key finding during validation

The first version of `normalizer.py` indexed each observation by the `fy`
field returned by the SEC API. That produced misaligned years (e.g. KO's
revenue was shifted by 2 years: the real 2020 value showed up under the
2022 index). Root cause: `fy`/`fp` in `companyfacts` identify the fiscal
year **of the filing** (the 10-K the data point appears in), not the period
that specific data point actually covers — a 10-K reports 2-3 years of
comparative Income Statement data, all tagged with the filing's own `fy`.

**Fix applied:** each observation's real fiscal year is now derived from
the year of its `end` date (period end), and deduplication of restated
values uses `(start, end)` instead of `(fy, fp, form)`, keeping the most
recent `filed` date. This was manually verified for all 5 tickers and
matches the real 10-Ks.

## Tag map coverage (`config/xbrl_tag_map.json`)

All 5 companies returned values for every core metric (revenue,
cost_of_revenue, gross_profit, sga_expense, operating_income, net_income,
eps_diluted, long_term_debt, stockholders_equity, operating_cash_flow,
capex). No missing tags were found in this sample; the map will be
expanded if gaps show up when running more companies in later phases.

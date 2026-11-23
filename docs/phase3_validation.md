> ## Correction (Phase 8a)
>
> The text below is kept as originally written. These points in it are wrong or unsupported:
>
> - Derived total liabilities ignored minority interests. KO FY2023 is 70,223 (10-K: 97,703 − 27,480), not 71,762, so D/E is 2.71, not 2.77.
> - The "Max is 26" note was wrong for KO: the unknown metric was long-term debt, not interest expense. Both were missing tags, now mapped.
> - SG&A counted only general and administrative expense for companies that report selling separately (MSFT, GOOGL, META, ORCL, ADBE, CRM, CSCO, NFLX).
> - Missing R&D is scored green. For JNJ it was a missing tag (10-K FY2022: 14,603), so it was a false green.
> - The claim that KO has no real peers rests on one `Assets` frame scan; it was not established.

# Layer 1 Validation — Phase 3 (scorer + benchmarks.json)

## 1. Full 14-metric scorecard, KO FY2023 (hand-checked)

Using the same KO FY2023 figures already hand-verified in Phases 1–2:

| # | Metric | Value | Rating | Points |
|---|---|---|---|---|
| 1 | Gross Profit Margin | 59.52% | 🟢 | 2 |
| 2 | SG&A % of Gross Profit | 51.30% | 🟡 | 1 |
| 3 | R&D % of Gross Profit | not reported | 🟢 (treated as 0%, per guide) | 2 |
| 4 | D&A % of Gross Profit | 4.14% | 🟢 | 2 |
| 5 | Interest Expense % of Operating Income | 13.50% | 🟢 | 2 |
| 6 | Net Profit Margin | 23.42% | 🟢 | 2 |
| 7 | Long-Term Debt (years to pay) | 3.32 | 🟡 | 1 |
| 8 | Total Debt / Equity | 2.77 | 🔴 | 0 |
| 9 | Return on Equity | 41.30% | 🟢 | 2 |
| 10 | Return on Assets | 10.97% | 🟢 | 2 |
| 11 | Preferred Stock | none | 🟢 | 2 |
| 12 | CapEx % of Net Earnings | 17.29% | 🟢 | 2 |
| 13 | Free Cash Flow | positive ($9,747M) | 🟢 | 2 |
| 14 | Operating CF / Net Income | 1.08 | 🟢 | 2 |

**Total: 24 / 28 (85.7%) → 🟢 overall verdict.**

Item #8 (Total Debt/Equity = 🔴) comes with a buyback-distortion warning
(see §4) — KO's Treasury Stock ($54.5B) is more than double its reported
equity ($25.9B), which is exactly the guide's own caveat about this ratio,
not a flaw in the scoring.

## 2. Two real bugs found and fixed while building this

1. **"No R&D reported" was scored `unknown` instead of `green`.** The
   guide explicitly treats "0% or doesn't exist" as the best case for R&D
   (§Income Statement sheet: "0% – 15% (o no existe)"), but the scorer's
   missing-value check short-circuited before the `zero_is_optimal` logic
   ever ran. Fixed in `score_metric()`.
2. **`industry_benchmark()` didn't forward `scan_budget` to
   `find_peer_candidates()`**, silently using the smaller default (200)
   instead of whatever was passed — Moody's peer TransUnion (rank ~250 by
   asset-size proximity) was missed as a result. Fixed by making
   `scan_budget` an explicit parameter on both functions (default raised
   to 300).

Also extended `config/xbrl_tag_map.json`: `total_liabilities` now derives
as `total_assets − stockholders_equity` when the `Liabilities` tag isn't
reported directly (true for KO) — without it, Total Debt/Equity silently
went `unknown` for a company the guide uses as a central example.

## 3. Industry peer discovery — real-world findings

**Moody's (MCO):** SIC 7320 ("Consumer Credit Reporting"), large_cap
($87B). Peer discovery correctly found **Equifax (EFX)** and
**TransUnion (TRU)** — same SIC, same cap bucket — fully automatically
from live SEC `frames` + `submissions` data, no curated list.

**Coca-Cola (KO) — the size-bucket rule working as intended, with a
surprising consequence:** PepsiCo (PEP) is the obvious real-world peer
(same SIC 2080, "Beverages"), but PEP's market cap (~$191B) falls just
under the $200B blue-chip threshold while KO (~$412B) is well above it.
Per the user's explicit rule (never compare a large-cap to a blue-chip),
**the engine correctly excludes PEP as a KO peer** — and in this sample,
KO ends up with *zero* same-bucket, same-SIC peers at all. This is a
legitimate finding, not a gap: KO is genuinely close to sui generis at
its combination of scale and industry, which is itself a Buffett-style
observation about its moat. It does mean R&D and Preferred Stock scoring
for KO falls back to the absolute benchmark (which is fine — R&D is
unreported anyway, scoring green either way).

## 4. All 5 companies, full scorecard summary

| Company | FY | Total Points | Max | % | Verdict | Buyback warning? |
|---|---|---|---|---|---|---|
| KO | 2024 | 20 | 26* | 76.9% | 🟢 | Yes |
| MSFT | 2025 | 21 | 26* | 80.8% | 🟢 | No |
| AAPL | 2024 | 23 | 26* | 88.5% | 🟢 | No |
| MCO | 2024 | 21 | 26* | 80.8% | 🟢 | Yes |
| WMT | 2025 | 18 | 28 | 64.3% | 🟡 | No |

*Max is 26, not 28, for KO/MSFT/AAPL/MCO because `interest_expense_pct_of_operating_income`
came back `unknown` — these companies don't break out interest expense as
a separate XBRL fact in their most recent 10-K (often folded into "Other
Income/Expense"), a known tag-inconsistency limitation the brief already
flags (§9). Unknown metrics are excluded from both the numerator and the
denominator rather than scored as a failure, so they don't unfairly punish
a company for how its filing happens to be tagged.

**WMT's 🟡 (64.3%) is the standout result** and it matches the business
reality the guide describes: thin gross margin (24%), thin net margin
(2.9%, 🔴), high Debt/Equity (1.87, 🔴), and CapEx eating 122% of net
earnings (🔴) — a capital-intensive, low-pricing-power retailer, exactly
the profile the Buffett framework is built to flag as *not* having a
durable moat, regardless of how large or successful the business is.

## 5. Scope boundary

Valuation metrics (P/E, P/B, Equity Bond Yield) are deliberately **not**
part of this checklist/score — the scorer stays price-free per the
brief's §1 scope boundary; `src/prices.py` exists now (behind a
`PriceProvider` interface so a paid provider can replace `yfinance` later)
but is not yet wired into `scorer.py`. It is used today only for
market-cap bucketing in peer discovery.

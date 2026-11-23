> ## Correction (Phase 8a)
>
> The text below is kept as originally written. These points in it are wrong or unsupported:
>
> - EPS mixed pre- and post-split values, so the AAPL and WMT EPS flags and every 10-year average P/E here are unreliable.
> - "Last N years" looked at the last N non-empty values, which could be a decade old, and P/E dates assumed December year-ends.
> - Price errors were swallowed; failed checks are now listed as not run. Corrected flags: `phase8a_scorecards.md`.

# Layer 1 Validation — Phase 4 (report + templates)

## 1. Report structure

`build_company_report()` assembles, per ticker: the 14-metric scorecard
(Phase 3), each metric's 10Y/5Y/1Y trend (Phase 2's `windows.py`, applied
to the per-metric ratio series — see §4 for the 6M scope note), static
English explanations pulled from `config/metric_explanations.json`,
multi-year red flags beyond the scored checklist, the buyback-distortion
context warning, and (optionally) industry-peer averages. All three output
formats (`to_json`, `to_excel`, `to_html`) were verified against the real
KO FY2025 report: Excel opens with the expected `Summary` / `Scorecard` /
`Red Flags` sheets with 🟢🟡🔴 cell coloring, HTML renders a readable table
and correctly escapes any flag text (tested with an injected
`<script>` string), and JSON round-trips all 14 metrics.

## 2. Two bugs found and fixed while building this

1. **`check_goodwill_impairment` had no materiality threshold.** KO reports
   tiny goodwill impairments ($6M–$14M) most years — noise against its
   ~$10–13 **billion** net income — but the first version flagged this as
   a 🔴 red flag every time, which isn't what the guide means by
   "management admitting it overpaid." Fixed by requiring the impairment
   exceed 1% of that year's Net Income before it counts.
2. **`check_recurring_stock_issuance` used gross issuance proceeds**, which
   is >$0 for nearly every public company every year (routine employee
   stock-option exercises) — it flagged KO and MSFT, both of which are
   large *net repurchasers* of their own stock, the opposite of what the
   guide's "diluting shareholders" red flag describes. Fixed to compare
   issuance against repurchases and flag only genuine **net dilution**.

## 3. Full cross-company summary (checklist score + extra red flags)

| Company | FY | Score | % | Verdict | Extra Red Flags |
|---|---|---|---|---|---|
| KO | 2025 | 21/26 | 80.8% | 🟢 | EPS no clear pattern, OCF < Net Income (2 of 5 yrs) |
| MSFT | 2026 | 21/26 | 80.8% | 🟢 | none |
| AAPL | 2025 | 22/26 | 84.6% | 🟢 | EPS no clear pattern, Retained Earnings negative, Investing CF recurring positive, **P/E > 40** |
| MCO | 2025 | 22/26 | 84.6% | 🟢 | Goodwill impairment (material) |
| WMT | 2026 | 17/28 | 60.7% | 🟡 | EPS no clear pattern, **P/E > 40** |

**AAPL's cluster of flags is informative, not alarming on its own**: the
negative Retained Earnings and the "Investing CF recurring positive" flag
both trace back to the same root cause already surfaced in Phase 2/3 —
massive share buybacks and a large, actively-managed investment-securities
portfolio, not asset liquidation or value destruction. The report doesn't
currently cross-reference these related flags to say so explicitly; that
would be a reasonable future enhancement (e.g. "see also: buyback context
warning" linking).

**AAPL and WMT both trip the new P/E > 40 red flag** at current prices —
mechanically confirms `prices.py` from Phase 3 is correctly wired into the
live report via `red_flags.check_pe_ratio`, including the "vs. own 10-year
average P/E" comparison the guide recommends over an absolute cutoff.

## 4. Industry integration end-to-end

With `compute_industry=True`, Moody's (MCO) report correctly pulls its
Phase-3-discovered peer (Equifax, and TransUnion depending on the exact
peer-scan run) for both `relative_to_industry` metrics (R&D%, Preferred
Stock), attaching `n_peers`, `peer_tickers`, and `peer_average` to each
metric block — confirming `industry.py` plugs into the report layer
without modification.

## 5. Known scope limitation

The 6-month trend window (`windows.six_month_window`, built in Phase 2)
is **not yet wired into report metric trends** — it needs TTM of the
*ratio*, not TTM of a single raw field, which means dividing a TTM
numerator by a TTM denominator (e.g. TTM net income ÷ TTM revenue for net
margin). That's straightforward in principle but wasn't built this phase;
each metric block currently only carries 10Y/5Y/1Y. Flagging as a
deliberate scope cut, not an oversight, to revisit before building `app.py`.

# Informative industry peers — bounded plan (not built)

Status: not built, pending. Both measurements fell below the user's bar: same size band 12 of 60 (`industry_peers_measurement.md`), 0.1 to 10
times the size 18 of 60 (`industry_peers_measurement_wide.md`). This is what building it would take. It would never decide a color.

1. **Real fiscal year end.** Anchor the search on the closing date of the company's last 10-K, not on December of the fiscal-year label.
   Accept peers that report at any quarter end of the last 15 months.
2. **Whole industry by SIC.** Monthly index of CIK, ticker and 4-digit SIC for listed filers (5,754 in the measurement), about 10 minutes
   to build at the SEC's rate limit. It replaces the 300 closest in assets. One ticker per company: the first in the SEC list.
3. **No old figures.** A peer's figure counts only if its fiscal year closed at most 3 years before the company's.
4. **Concrete cause below 5 peers.** One of: SEC list or Yahoo not reachable; company without a SIC code or capitalization; N companies
   share the SIC; N of them in the size band; N of those with a figure of the last 3 years. The report shows which step left fewer than 5.
5. **Bounds.** At most 10 peers, the closest in capitalization; one table per peer instead of one per metric; nothing else in the report changes.

Tests for each point without network; regression before and after (expected: 0 differences); re-run of the measurement counting usable figures.

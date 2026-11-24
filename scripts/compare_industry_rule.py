"""Colores y veredictos de las 60 empresas CON comparación de industria, antes y después de un cambio de regla.

    python -m scripts.compare_industry_rule score before   # con el motor anterior (red: busca pares)
    python -m scripts.compare_industry_rule score after    # con el motor nuevo
    python -m scripts.compare_industry_rule compare        # -> docs/industry_rule_change.md
    python -m scripts.compare_industry_rule score fixed    # regla siguiente: siempre el umbral fijo
    python -m scripts.compare_industry_rule compare_fixed  # -> docs/fixed_threshold_rule_change.md

Los dos lados usan la misma caché (datos de EDGAR sin vencer; capitalización de los
últimos 2 días): la única diferencia entre ellos es el código del motor.
"""
from __future__ import annotations

import functools
import json
import statistics
import subprocess
import sys
import warnings
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from src import industry
from src.db import EdgarCache
from src.edgar_client import EdgarClient
from src.normalizer import build_annual_table
from src.prices import YFinancePriceProvider
from src.report import build_company_report, get_metric_series
from src.version import engine_version

OUT = ROOT / "results" / "industry_rule"
OFFLINE_TTL, PRICE_TTL = 10**10, 2 * 24 * 3600
RELATIVE = ["rnd_pct_of_gross_profit", "preferred_stock_value"]  # las que dependían de la industria


def diagnose(client, prices, ticker: str, fiscal_year: int) -> dict:
    """Por qué se encontraron los pares que se encontraron (mismos pasos que find_peer_candidates)."""
    d = {"sic": client.get_sic(ticker), "bucket": industry.get_market_cap_bucket(prices.get_market_cap(ticker)), "cause": None}
    try:
        entries = client.get_frame(industry.ANCHOR_TAG, industry.ANCHOR_UNIT, f"CY{fiscal_year}Q4I")["data"]
    except Exception as exc:
        return {**d, "cause": f"SEC frame CY{fiscal_year}Q4I not available ({type(exc).__name__})"}
    d["filers_in_frame"] = len(entries)
    cik = int(client.resolve_cik(ticker))
    own = next((e["val"] for e in entries if int(e["cik"]) == cik), None)
    if own is None:
        return {**d, "cause": f"the company is not in the SEC frame CY{fiscal_year}Q4I"}
    others = sorted((e for e in entries if int(e["cik"]) != cik), key=lambda e: abs(e["val"] - own))[:300]
    names = client.cik_to_ticker_map()
    with_ticker = [names[str(e["cik"])] for e in others if str(e["cik"]) in names]
    sic, failed = [], 0
    for t in with_ticker:
        try:
            sic.append((t, client.get_sic(t)))
        except Exception:
            failed += 1
    d.update(scanned=len(others), with_ticker=len(with_ticker), sic_failed=failed,
             same_sic=[t for t, s in sic if s == d["sic"]])
    return d


def score(label: str) -> None:
    client = EdgarClient(cache=EdgarCache(ttl_seconds=OFFLINE_TTL))
    prices = YFinancePriceProvider(EdgarCache(ttl_seconds=PRICE_TTL))
    # lo único que se acelera: no reconstruir la misma tabla de un par 14 veces
    client.get_company_facts = functools.lru_cache(maxsize=16)(client.get_company_facts)
    build, tables = industry.build_annual_table, {}

    def build_once(facts, tag_map=None):
        key = id(facts)
        if key not in tables or tables[key][0] is not facts:
            tables[key] = (facts, build(facts, tag_map))
            while len(tables) > 24:
                tables.pop(next(iter(tables)))
        return tables[key][1]

    industry.build_annual_table = build_once
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    out = {"engine_version": engine_version(), "commit": commit, "run_on": str(date.today()), "companies": {}}
    for ticker in json.loads((ROOT / "config" / "ml_universe.json").read_text())["tickers"]:
        report = build_company_report(ticker, client, prices, compute_industry=True)
        fixed = build_company_report(ticker, client, None, compute_industry=False)
        search_error, peers = None, []
        try:
            peers = industry.find_peer_candidates(client, prices, ticker, report["fiscal_year"])
        except Exception as exc:
            search_error = f"{type(exc).__name__}: {exc}"
        blocks, plain = ({m["key"]: m for m in r["metrics"]} for r in (report, fixed))
        out["companies"][ticker] = {
            "fiscal_year": report["fiscal_year"], "verdict": report["verdict"], "score": report["score"],
            "verdict_without_industry": fixed["verdict"], "score_without_industry": fixed["score"],
            "peers": peers, "search_error": search_error, "search": diagnose(client, prices, ticker, report["fiscal_year"]),
            "ratings": {k: m["rating"] for k, m in blocks.items()},
            "ratings_without_industry": {k: m["rating"] for k, m in plain.items()},
            "relative": {k: {"value": blocks[k]["value"], "formatted": blocks[k]["formatted_value"],
                             "thresholds": blocks[k]["thresholds"]["text"], "note": blocks[k].get("threshold_note"),
                             "peer_average": blocks[k]["industry"]["peer_average"], "n_peers": blocks[k]["industry"]["n_peers"],
                             "peer_values": industry.compute_peer_values(client, peers, k) if peers else {}} for k in RELATIVE},
        }
        c = out["companies"][ticker]
        print(ticker, c["verdict"], len(peers), {k: r["n_peers"] for k, r in c["relative"].items()}, c["search"]["cause"] or search_error or "", flush=True)
    (OUT / f"{label}.json").write_text(json.dumps(out, indent=1, default=str))


def stale_values(companies: dict, max_lag: int = 1) -> list[str]:
    """Valores de pares tomados de un año fiscal más de `max_lag` años anterior al del reporte."""
    client, seen, out = EdgarClient(cache=EdgarCache(ttl_seconds=OFFLINE_TTL)), {}, []
    for ticker, c in companies.items():
        for k in RELATIVE:
            for peer in c["relative"][k]["peer_values"]:
                if peer not in seen:
                    seen[peer] = build_annual_table(client.get_company_facts(peer))
                year = int(get_metric_series(seen[peer], k).dropna().index[-1])
                if c["fiscal_year"] - year > max_lag:
                    out.append(f"{ticker} FY{c['fiscal_year']}: {peer} {k} from FY{year}")
    return out


def _score(c: dict, suffix: str = "") -> str:
    s = c["score" + suffix]
    return f"{s['points']}/{s['max_points']} {c['verdict' + suffix]}"


def color_changes(before: dict, after: dict, suffix: str = "") -> list[dict]:
    """Métricas con otro color o empresas con otro veredicto entre dos corridas (suffix: cuál lado con/sin industria)."""
    rows = []
    for ticker, b in before["companies"].items():
        a = after["companies"][ticker]
        for k, old in b["ratings"].items():
            new = a["ratings" + suffix][k]
            if old != new:
                rows.append({"ticker": ticker, "metric": k, "old": old, "new": new})
        if b["verdict"] != a["verdict" + suffix]:
            rows.append({"ticker": ticker, "metric": "VERDICT", "old": b["verdict"], "new": a["verdict" + suffix]})
    return rows


def compare() -> None:
    before, after = (json.loads((OUT / f"{x}.json").read_text()) for x in ("before", "after"))
    B, A = before["companies"], after["companies"]
    same = lambda x, y: x == y or (x != x and y != y)  # un dato faltante (NaN) es igual a otro
    drift = [t for t in B if [p["ticker"] for p in B[t]["peers"]] != [p["ticker"] for p in A[t]["peers"]]
             or any(not same(B[t]["relative"][k][x], A[t]["relative"][k][x]) for k in RELATIVE for x in ("value", "peer_average", "n_peers"))]
    changes = color_changes(before, after)
    o = ["# Industry comparison: at least 5 peers — rule change", "",
         "> Superseded the same day by `docs/fixed_threshold_rule_change.md`: peers no longer decide any color.", "",
         "**This is a change of scoring rule approved by the user, not a data correction.** No figure, ratio or formula changes; "
         "nothing here says the earlier colors came from wrong data, and the measured error rate of Layer 1 is unaffected.", "",
         "Generated by `python -m scripts.compare_industry_rule compare` from `results/industry_rule/before.json` "
         f"(engine {before['engine_version']}, commit {before['commit']}, run {before['run_on']}) and `after.json` "
         f"(engine {after['engine_version']}, run {after['run_on']}). Do not edit by hand.", "",
         "## Rule", "",
         "Only two of the 14 metrics can be compared with industry peers: R&D % of gross profit and preferred stock.", "",
         "- Before: the peer average decided the color with any number of peers, even one.",
         "- Now: it decides only if at least 5 peers have that figure. Otherwise the guide's fixed threshold applies and the report says so. "
         "R&D: green up to 15%, red above 30%. Preferred stock: green at $0, any balance yellow (the guide says \"small\" is yellow and "
         "\"large\" red but gives no amount, so without peers it is never red).", "",
         "Peers are used only when the user ticks \"Compare against industry peers\" in the app. Without it, nothing changes.", "",
         "## Where the peers come from", "",
         "All SEC filers, not the 60 companies of the study, but not the whole industry either (`src/industry.py`):", "",
         "1. The SEC frame of total assets at the end of calendar year = the report's fiscal year (`Assets`, `CY<year>Q4I`).",
         "2. The 300 filers closest in total assets, dropping those without a current ticker.",
         "3. Same 4-digit SIC code and same market-capitalization band today (under $2B, $2B–$10B, $10B–$200B, over $200B; yfinance), up to 10.",
         "4. The peer's latest fiscal year with that figure, read by this same engine from the peer's SEC data.", ""]
    none_frame = [t for t in B if B[t]["search"]["cause"]]
    failed = [t for t in B if B[t]["search_error"] and t not in none_frame]
    counts = lambda k: {t: B[t]["relative"][k]["n_peers"] for t in B}
    o += ["Result for the 60 companies:", "", "| Peers | " + " | ".join(("found", *RELATIVE)) + " |", "|---|---|---|---|"]
    for name, test in (("0", lambda n: n == 0), ("1 to 4", lambda n: 1 <= n < 5), ("5 or more", lambda n: n >= 5)):
        o.append(f"| {name} | {sum(test(len(B[t]['peers'])) for t in B)} | " + " | ".join(str(sum(test(n) for n in counts(k).values())) for k in RELATIVE) + " |")
    o += ["", f"Of the companies with no peers, {len(none_frame)} had no search at all because step 1 failed: "
          + "; ".join(f"{t} ({B[t]['search']['cause']})" for t in none_frame) + "." if none_frame else "",
          "", f"Search stopped by an error: {', '.join(t + ' (' + B[t]['search_error'] + ')' for t in failed) or 'none'}.", ""]
    ran = [t for t in B if t not in none_frame]
    o += [f"In the {len(ran)} companies with a search, the frame held {min(B[t]['search']['filers_in_frame'] for t in ran):,} filers or more; of the "
          f"300 closest in assets, a median of {statistics.median(B[t]['search']['with_ticker'] for t in ran):.0f} have a ticker and "
          f"{statistics.median(len(B[t]['search']['same_sic']) for t in ran):.0f} share the SIC code before the capitalization band is applied "
          f"(at least 5 in {sum(len(B[t]['search']['same_sic']) >= 5 for t in ran)} companies).", ""]
    o += ["## Colors that change", ""]
    if changes:
        o += ["| Company | Metric | Value | Before | Now | Why |", "|---|---|---|---|---|---|"]
        for c in changes:
            b = B[c["ticker"]]
            if c["metric"] == "VERDICT":
                o.append(f"| {c['ticker']} FY{b['fiscal_year']} | **verdict** | | {_score(b)} | {_score(A[c['ticker']])} | change in the row(s) above |")
                continue
            r, n = b["relative"].get(c["metric"]), A[c["ticker"]]["relative"].get(c["metric"])
            if r is None:
                o.append(f"| {c['ticker']} FY{b['fiscal_year']} | {c['metric']} | | {c['old']} | {c['new']} | UNEXPECTED: not an industry-relative metric |")
                continue
            values = ", ".join(f"{t} {v:.3f}" if abs(v) < 100 else f"{t} {v:,.0f}" for t, v in r["peer_values"].items())
            o.append(f"| {c['ticker']} FY{b['fiscal_year']} | {c['metric']} | {r['formatted']} | {c['old']} | {c['new']} | "
                     f"before: {r['n_peers']} peer(s) ({values}); now: {n['thresholds']} |")
    else:
        o.append("None of the 60 companies.")
    moved = [t for t in B if B[t]["score"] != A[t]["score"] or B[t]["verdict"] != A[t]["verdict"]]
    o += ["", f"Companies whose score changes: {len(moved)}" + ("".join(f"; {t} {_score(B[t])} → {_score(A[t])}" for t in moved)) + ".",
          f"Verdicts that change: {sum(c['metric'] == 'VERDICT' for c in changes)}.", "",
          f"Check that only the rule differs between the two runs (same peers, values and averages): "
          + ("same in the 60 companies." if not drift else f"DIFFERENT in {', '.join(drift)}."), ""]
    off = [t for t in B if B[t]["ratings_without_industry"] != A[t]["ratings_without_industry"]
           or B[t]["verdict_without_industry"] != A[t]["verdict_without_industry"]]
    o += [f"Reports without the industry comparison (the app's default), colors and verdicts: "
          + ("no change in the 60 companies." if not off else f"CHANGED in {', '.join(off)}."), ""]
    used = [(t, k) for t in A for k in RELATIVE if A[t]["relative"][k]["n_peers"] >= 5 and A[t]["ratings"][k] != "unknown"]
    still = [c for c in color_changes(after, after, "_without_industry")]
    stale = stale_values(A)
    n_values = sum(len(A[t]["relative"][k]["peer_values"]) for t in A for k in RELATIVE)
    o += ["## Known problem, not changed here: old peer values", "",
          f"Step 4 takes the latest year with the figure, however old. {len(stale)} of the {n_values} peer values are more than one fiscal year older than the report:", "",
          *[f"- {x}" for x in stale], ""]
    o += ["## What the industry comparison still decides", "",
          f"With 5 or more peers and a value: {', '.join(f'{t} {k}' for t, k in used) or 'none'}.", ""]
    o += ["Colors that differ now between the report with and without the comparison:" if still else "No color differs now between the report with and without the comparison.", ""]
    for c in still:
        r = A[c["ticker"]]["relative"].get(c["metric"])
        o.append(f"- {c['ticker']} {c['metric']}: with {c['old']}, without {c['new']}" + (f" (value {r['formatted']}; {r['thresholds']})" if r else ""))
    o += ["", "## Per company", "", "| Company | SIC | Band | Peers found | R&D: value, n, average, before → now | Preferred: value, n, average, before → now |", "|---|---|---|---|---|---|"]
    for t in B:
        cell = lambda k: (f"{B[t]['relative'][k]['formatted']}, {B[t]['relative'][k]['n_peers']}, "
                          + ("—" if B[t]["relative"][k]["peer_average"] is None else f"{B[t]['relative'][k]['peer_average']:.4g}")
                          + f", {B[t]['ratings'][k]} → {A[t]['ratings'][k]}")
        o.append(f"| {t} FY{B[t]['fiscal_year']} | {B[t]['search']['sic']} | {B[t]['search']['bucket']} | "
                 f"{', '.join(p['ticker'] for p in B[t]['peers']) or 'none'} | {cell(RELATIVE[0])} | {cell(RELATIVE[1])} |")
    (ROOT / "docs" / "industry_rule_change.md").write_text("\n".join(o) + "\n")
    print("\n".join(o))


def compare_fixed() -> None:
    any_peers, five, fixed = (json.loads((OUT / f"{x}.json").read_text()) for x in ("before", "after", "fixed"))
    F = fixed["companies"]
    o = ["# Colors always from the guide's fixed thresholds — rule change", "",
         "**This is a change of scoring rule decided by the user, not a data correction.** No figure, ratio or formula changes, and the "
         "measured error rate of Layer 1 is unaffected.", "",
         f"Generated by `python -m scripts.compare_industry_rule compare_fixed` from `results/industry_rule/` (engine {fixed['engine_version']}, "
         f"run {fixed['run_on']}). Do not edit by hand.", "",
         "## Rule", "",
         "- Every color comes from the guide's fixed threshold. Industry peers are informative and decide no color, no score and no verdict.",
         "- R&D: green up to 15%, red above 30%. Preferred stock: green at $0, any balance yellow. The guide calls a \"small\" balance yellow and "
         "a \"large\" one red without amounts, so preferred stock is never red.",
         "- It replaces the rule of the same day (peer average only with at least 5 peers, `docs/industry_rule_change.md`), which replaced the "
         "peer average with any number of peers.", "", "## Colors that change in the 60 companies, with the industry comparison ticked", ""]
    for name, old in ((f"Against the previous rule (at least 5 peers, engine {five['engine_version']})", five),
                      (f"Against the original rule (any number of peers, engine {any_peers['engine_version']})", any_peers)):
        changes = color_changes(old, fixed)
        n_verdicts = sum(c["metric"] == "VERDICT" for c in changes)
        o += [f"{name}: {len(changes) - n_verdicts} colors, {n_verdicts} verdicts.", ""]
        for c in changes:
            if c["metric"] == "VERDICT":
                o.append(f"- {c['ticker']} **verdict**: {_score(old['companies'][c['ticker']])} → {_score(F[c['ticker']])}")
            else:
                r = old["companies"][c["ticker"]]["relative"].get(c["metric"], {})
                o.append(f"- {c['ticker']} {c['metric']} {r.get('formatted')}: {c['old']} → {c['new']} "
                         f"(was compared with {r.get('n_peers')} peer(s); now {F[c['ticker']]['relative'][c['metric']]['thresholds']})")
        o += [""] if changes else []
    moved = [t for t in F if any(F[t][x] != five["companies"][t][x] for x in ("score", "verdict"))]
    off = [t for t in F if any(F[t][x] != five["companies"][t][x] for x in ("ratings_without_industry", "verdict_without_industry", "score_without_industry"))]
    inside = color_changes(fixed, fixed, "_without_industry")
    o += [f"Scores or verdicts that change against the previous rule: {', '.join(moved) or 'none'}.", "",
          f"Reports without the industry comparison (the app's default): {', '.join(off) or 'no change'}.", "",
          f"Now, colors or verdicts that differ between the report with and without the comparison: {len(inside) or 'none'}."]
    (ROOT / "docs" / "fixed_threshold_rule_change.md").write_text("\n".join(o) + "\n")
    print("\n".join(o))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "score":
        score(sys.argv[2])
    else:
        {"compare": compare, "compare_fixed": compare_fixed}[sys.argv[1]]()

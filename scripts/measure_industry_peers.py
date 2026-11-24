"""¿Cuántas de las 60 empresas llegarían a 5 pares con la búsqueda corregida? (informativa, no decide colores)

DEFINICIÓN, fijada antes de medir (criterio del usuario: menos de la mitad de las 60 → se quita la casilla):

- Par: emisor con ticker en la lista de la SEC (el primero de los suyos), con activos totales en alguno de los
  cinco últimos cierres trimestrales de la SEC (así cuenta cualquier cierre fiscal, no solo diciembre), MISMO SIC
  de 4 dígitos (toda la industria, no las 300 más cercanas) y MISMO rango de capitalización. El rango de
  tamaño es una regla anterior del usuario y no se ha retirado.
- Cifra usable: la del último año fiscal del par que la tiene, si ese año cerró como mucho 3 años antes del cierre
  fiscal real de la empresa.
- Una métrica llega a 5 si al menos 5 pares tienen la cifra usable.
- Una EMPRESA llega a 5 si llegan al menos la mitad de las métricas en las que ella misma tiene dato.
- Decisión: si llegan menos de 30 de las 60, se quita la casilla.
- Cota superior: empresas con al menos 5 pares, antes de mirar cifras. Si ya es menor que 30, decide sin bajar cifras.
- Aparte, solo como información (no decide): la misma cota sin el rango de tamaño.

(La línea del documento sobre capitalizaciones que Yahoo no da se agregó después de medir.)

Uso: python -m scripts.measure_industry_peers [render]   -> results/industry_peers/measure.json, docs/industry_peers_measurement.md
"""
from __future__ import annotations

import json
import sys
import warnings
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import pandas as pd

from src.db import EdgarCache
from src.edgar_client import SUBMISSIONS_URL, EdgarClient
from src.industry import get_market_cap_bucket
from src.normalizer import build_annual_table
from src.prices import YFinancePriceProvider
from src.report import get_metric_series
from src.scorer import get_metric_value, load_benchmarks

OUT, DOC = ROOT / "results" / "industry_peers", ROOT / "docs" / "industry_peers_measurement.md"
MIN_PEERS, MAX_AGE_YEARS, HALF = 5, 3, 30
QUARTERS = ["CY2025Q3I", "CY2025Q4I", "CY2026Q1I", "CY2026Q2I", "CY2026Q3I"]


def primary_tickers(client: EdgarClient) -> dict[str, str]:
    """CIK → su primer ticker en la lista de la SEC (los siguientes suelen ser preferentes o notas)."""
    client._load_cik_map()
    out: dict[str, str] = {}
    for ticker, cik in client._cik_map.items():
        out.setdefault(cik, ticker)
    return out


def sic_index(client: EdgarClient, ciks: list[str]) -> dict[str, str | None]:
    """SIC de cada emisor. Guarda solo el SIC, no la ficha completa."""
    out, pending = {}, []
    for cik in ciks:
        cached = client.cache.get(f"sic:{cik}")
        if cached is None:
            full = client.cache.get(f"submission:{cik}")
            cached = {"sic": full.get("sic")} if full else None
        if cached is None:
            pending.append(cik)
        else:
            out[cik] = cached["sic"]
    print(f"SIC: {len(out)} cached, {len(pending)} to fetch", flush=True)

    def fetch(cik):
        try:
            return cik, client._get(SUBMISSIONS_URL.format(cik=int(cik))).get("sic")
        except Exception as exc:
            return cik, exc

    with ThreadPoolExecutor(6) as pool:  # el límite de ~10/seg lo pone el RateLimiter del cliente
        for i, (cik, sic) in enumerate(pool.map(fetch, pending)):
            if isinstance(sic, Exception):
                print("SIC failed", cik, type(sic).__name__, flush=True)
                out[cik] = None
                continue
            client.cache.set(f"sic:{cik}", "sic", {"sic": sic})
            out[cik] = sic
            if i % 500 == 0:
                print(" ", i, flush=True)
    return out


def usable_peers(table: pd.DataFrame, ends: dict[int, str], key: str, close: pd.Timestamp) -> bool:
    series = get_metric_series(table, key).dropna()
    if series.empty or int(series.index[-1]) not in ends:
        return False
    return pd.Timestamp(ends[int(series.index[-1])]) >= close - pd.DateOffset(years=MAX_AGE_YEARS)


def fiscal_year_ends(facts: dict, table: pd.DataFrame) -> dict[int, str]:
    """Cierre real de cada año fiscal de la tabla: el de los activos del 10-K con ese valor."""
    units = facts.get("facts", {}).get("us-gaap", {}).get("Assets", {}).get("units", {}).get("USD", [])
    by_value = defaultdict(list)
    for o in units:
        by_value[float(o["val"])].append(o["end"])
    ends = {}
    for year, value in table.get("total_assets", pd.Series(dtype=float)).dropna().items():
        near = [e for e in by_value.get(float(value), []) if abs(int(e[:4]) - int(year)) <= 1]
        if near:
            ends[int(year)] = min(near, key=lambda e: abs((pd.Timestamp(e) - pd.Timestamp(int(year), 12, 31)).days))
    return ends


def reaches(per_metric: dict[str, int]) -> bool:
    """Al menos la mitad de las métricas con dato propio tienen MIN_PEERS pares."""
    return bool(per_metric) and 2 * sum(n >= MIN_PEERS for n in per_metric.values()) >= len(per_metric)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    client = EdgarClient(cache=EdgarCache(ttl_seconds=10**10))
    prices = YFinancePriceProvider(EdgarCache(ttl_seconds=2 * 24 * 3600))
    universe = json.loads((ROOT / "config" / "ml_universe.json").read_text())["tickers"]
    names = primary_tickers(client)
    filers: set[str] = set()
    for quarter in QUARTERS:
        filers |= {str(e["cik"]) for e in client.get_frame("Assets", "USD", quarter)["data"]}
    listed = sorted(filers & set(names))
    print(f"{len(filers)} filers with assets in {QUARTERS[0]}..{QUARTERS[-1]}, {len(listed)} with a ticker", flush=True)
    sics = sic_index(client, listed)
    by_sic = defaultdict(list)
    for cik, sic in sics.items():
        by_sic[sic].append(cik)

    caps: dict[str, float | None] = {}
    failed: set[str] = set()

    def cap(ticker: str) -> float | None:
        if ticker not in caps:
            caps[ticker] = None
            for _ in range(2):
                try:
                    caps[ticker] = prices.get_market_cap(ticker)
                    failed.discard(ticker)
                    break
                except Exception:
                    failed.add(ticker)
        return caps[ticker]

    companies = {}
    for ticker in universe:
        own = client.resolve_cik(ticker)
        sic = client.get_sic(ticker)
        bucket = get_market_cap_bucket(cap(ticker))
        same = [c for c in by_sic.get(sic, []) if int(c) != int(own)]
        peers = [names[c] for c in same if bucket and get_market_cap_bucket(cap(names[c])) == bucket]
        companies[ticker] = {"sic": sic, "bucket": bucket, "in_index": own in sics, "same_sic": len(same),
                             "no_cap": sum(caps[names[c]] is None for c in same), "peers": peers}
        print(ticker, sic, bucket, len(same), len(peers), flush=True)

    upper = [t for t, c in companies.items() if len(c["peers"]) >= MIN_PEERS]
    sic_only = [t for t, c in companies.items() if c["same_sic"] >= MIN_PEERS]
    result = {"run_on": str(date.today()), "filers": len(filers), "with_ticker": len(listed), "sic_failed": sum(s is None for s in sics.values()),
              "cap_failed": sorted(failed), "upper_bound": len(upper), "sic_only": len(sic_only), "reach": None, "companies": companies}
    if len(upper) >= HALF:
        tables: dict[str, tuple] = {}

        def load(t):
            if t not in tables:
                facts = client.get_company_facts(t)
                table = build_annual_table(facts)
                tables[t] = (table, fiscal_year_ends(facts, table))
            return tables[t]

        for ticker in upper:
            table, ends = load(ticker)
            close = pd.Timestamp(ends[int(table.index[-1])])
            counts = {}
            for key in load_benchmarks():
                value = get_metric_value(table.iloc[-1], key)
                if value is None or pd.isna(value):
                    continue
                counts[key] = 0
                for p in companies[ticker]["peers"]:
                    try:
                        counts[key] += usable_peers(*load(p), key, close)
                    except Exception as exc:
                        print("peer failed", p, type(exc).__name__, flush=True)
            companies[ticker].update(close=str(close.date()), metric_counts=counts, reaches=reaches(counts))
            print(ticker, counts, flush=True)
        result["reach"] = sum(bool(c.get("reaches")) for c in companies.values())
    (OUT / "measure.json").write_text(json.dumps(result, indent=1))
    render(result)


def render(r: dict) -> None:
    final = r["reach"] if r["reach"] is not None else r["upper_bound"]
    keep = final >= HALF
    o = ["# How many companies would reach 5 industry peers", "",
         f"Generated by `python -m scripts.measure_industry_peers` (run {r['run_on']}); do not edit by hand. The definition and the decision "
         "rule are in the script's header and were committed before the run.", "",
         f"- Filers with total assets in {QUARTERS[0]}–{QUARTERS[-1]}: {r['filers']:,}; with a current ticker: {r['with_ticker']:,}; SIC code not obtained: {r['sic_failed']}.",
         f"- Market capitalization lookups that failed with an error: {len(r['cap_failed'])}. Yahoo gives none for some tickers (column below); if every one of them were a "
         f"peer, {sum(len(c['peers']) + c['no_cap'] >= MIN_PEERS for c in r['companies'].values())} companies would have 5.",
         f"- Companies with at least 5 peers (same 4-digit SIC, same size band), upper bound: **{r['upper_bound']} of {len(r['companies'])}**.",
         (f"- Companies that reach 5 peers with usable figures in at least half of their metrics: **{r['reach']} of {len(r['companies'])}**."
          if r["reach"] is not None else "- Usable figures were not counted: the upper bound already decides."),
         f"- For information only, at least 5 companies with the same SIC and any size: {r['sic_only']} of {len(r['companies'])}.", "",
         f"**Decision: {'the box stays' if keep else 'fewer than half, so the box is removed'}** (rule: at least {HALF}).", "",
         "| Company | SIC | Size band | Same SIC | without capitalization | Peers | Metrics with 5 usable peers |", "|---|---|---|---|---|---|---|"]
    for t, c in r["companies"].items():
        m = c.get("metric_counts")
        o.append(f"| {t} | {c['sic']} | {c['bucket']} | {c['same_sic']} | {c['no_cap']} | {len(c['peers'])}: {', '.join(c['peers'][:10])} | "
                 + (f"{sum(n >= MIN_PEERS for n in m.values())} of {len(m)}" if m else "—") + " |")
    DOC.write_text("\n".join(o) + "\n")
    print("\n".join(o[:14]))


if __name__ == "__main__":
    if sys.argv[1:] == ["render"]:
        render(json.loads((OUT / "measure.json").read_text()))
    else:
        main()

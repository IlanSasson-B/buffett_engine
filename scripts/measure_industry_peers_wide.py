"""Medición única de la búsqueda de pares con banda de tamaño amplia y, aparte, solo por SIC. Informativa: no decide colores.

DEFINICIÓN Y CRITERIO, fijados antes de medir (usuario):

- Grupo: emisor con ticker en la lista de la SEC (el primero de los suyos), con activos en alguno de los cinco últimos
  cierres trimestrales de la SEC y MISMO SIC de 4 dígitos que la empresa (igual que scripts/measure_industry_peers.py).
- Banda amplia: además, capitalización entre 0.1 y 10 veces la de la empresa (yfinance, hoy). Sin capitalización no entra.
- Solo SIC: el grupo entero, sin mirar el tamaño.
- Par ÚTIL para una métrica: la tiene calculada por este mismo motor, y el último año fiscal con esa cifra cerró como
  mucho 3 años antes del cierre fiscal real del último año de la empresa.
- Una métrica llega si tiene al menos 5 pares útiles. Una EMPRESA llega si llegan al menos la mitad de las métricas en
  las que ella misma tiene dato (la misma definición de la medición anterior).
- Criterio: si al menos 36 de las 60 empresas llegan con la BANDA AMPLIA, se construye como informativo. Si no, queda
  fuera y pendiente. La medición solo por SIC se informa y no decide.
- Los pares se miran del tamaño más parecido al menos parecido y se deja de mirar cuando la empresa ya llegó; en las que
  no llegan se mira el grupo entero.

(La línea del documento sobre candidatos con la banda amplia se agregó después de medir.)

Uso: python -m scripts.measure_industry_peers_wide [render]
     -> results/industry_peers/measure_wide.json, docs/industry_peers_measurement_wide.md (no pisa una medición hecha)
"""
from __future__ import annotations

import json
import math
import sys
import warnings
from collections import defaultdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import pandas as pd
import requests

from scripts.measure_industry_peers import MAX_AGE_YEARS, MIN_PEERS, QUARTERS, primary_tickers, reaches, sic_index
from src.db import EdgarCache
from src.edgar_client import EdgarClient
from src.frozen import FrozenCache
from src.normalizer import annual_rows, build_annual_table, load_tag_map
from src.prices import YFinancePriceProvider
from src.report import get_metric_series
from src.scorer import get_metric_value, load_benchmarks

RESULT = ROOT / "results" / "industry_peers" / "measure_wide.json"
DOC = ROOT / "docs" / "industry_peers_measurement_wide.md"
LOW, HIGH, NEEDED = 0.1, 10.0, 36
METRICS = list(load_benchmarks())


def fiscal_year_ends(facts: dict) -> dict[int, str]:
    """Cierre real de cada año fiscal, según las fechas de las cifras que usa el motor."""
    tag_map, ends = load_tag_map(), {}
    for metric in ("revenue", "net_income", "total_assets"):  # manda la última
        rows = annual_rows(facts, metric, tag_map)
        if not rows.empty:
            ends.update({int(y): str(e) for y, e in zip(rows["fiscal_year"], rows["end"])})
    return ends


def latest_closes(facts: dict) -> dict[str, str]:
    """Métrica → cierre del último año fiscal en que el motor la calcula."""
    table = build_annual_table(facts)
    if table.empty:
        return {}
    ends, out = fiscal_year_ends(facts), {}
    for key in METRICS:
        series = get_metric_series(table, key).dropna()
        if not series.empty and int(series.index[-1]) in ends:
            out[key] = ends[int(series.index[-1])]
    return out


def is_recent(peer_close: str, close: str) -> bool:
    return pd.Timestamp(peer_close) >= pd.Timestamp(close) - pd.DateOffset(years=MAX_AGE_YEARS)


def in_band(cap: float | None, own: float | None) -> bool:
    return bool(cap and own) and LOW <= cap / own <= HIGH


def by_size(group: list[tuple[str, float | None]], own: float | None) -> list[str]:
    """Del tamaño más parecido (en proporción) al menos parecido; sin capitalización, al final."""
    distance = lambda cap: abs(math.log(cap / own)) if cap and own else math.inf
    return [t for t, _ in sorted(group, key=lambda g: (distance(g[1]), g[0]))]


def count_useful(candidates: list[str], own_metrics: list[str], close: str, closes_of) -> dict:
    counts, looked = {k: 0 for k in own_metrics}, 0
    for ticker in candidates:
        if reaches(counts):
            break
        looked += 1
        found = closes_of(ticker)
        for k in own_metrics:
            counts[k] += k in found and is_recent(found[k], close)
    return {"candidates": len(candidates), "looked": looked, "counts": counts, "reaches": reaches(counts)}


def main() -> None:
    if RESULT.exists():
        sys.exit(f"{RESULT} already exists: the measurement is made only once")
    client = EdgarClient(cache=EdgarCache(ttl_seconds=10**10))
    # los datos de los pares, en un archivo aparte para no llenar la caché de la app
    peer_client = EdgarClient(cache=EdgarCache(ROOT / ".cache" / "peers_measure.sqlite", ttl_seconds=10**10), rate_limiter=client.rate_limiter)
    frozen = EdgarClient(cache=FrozenCache())
    prices = YFinancePriceProvider(EdgarCache(ttl_seconds=2 * 24 * 3600))
    names = primary_tickers(client)
    peer_client._cik_map = client._cik_map
    filers: set[str] = set()
    for quarter in QUARTERS:
        filers |= {str(e["cik"]) for e in client.get_frame("Assets", "USD", quarter)["data"]}
    by_sic = defaultdict(list)
    for cik, sic in sic_index(client, sorted(filers & set(names))).items():
        by_sic[sic].append(cik)

    closes, errors, caps, cap_errors = {}, {}, {}, set()

    def closes_of(ticker: str) -> dict[str, str]:
        if ticker not in closes:
            closes[ticker] = {}
            try:
                closes[ticker] = latest_closes(peer_client.get_company_facts(ticker))
            except requests.HTTPError as exc:
                errors[ticker] = f"HTTP {exc.response.status_code}"
            except Exception as exc:
                errors[ticker] = f"{type(exc).__name__}: {exc}"[:120]
        return closes[ticker]

    def cap(ticker: str) -> float | None:
        if ticker not in caps:
            caps[ticker] = None
            for _ in range(2):
                try:
                    caps[ticker] = prices.get_market_cap(ticker)
                    cap_errors.discard(ticker)
                    break
                except Exception:
                    cap_errors.add(ticker)
        return caps[ticker]

    companies = {}
    for ticker in json.loads((ROOT / "config" / "ml_universe.json").read_text())["tickers"]:
        facts = frozen.get_company_facts(ticker)
        table = build_annual_table(facts)
        row = table.iloc[-1]
        own_metrics = [k for k in METRICS if pd.notna(get_metric_value(row, k))]
        close, own_cap, sic = fiscal_year_ends(facts)[int(table.index[-1])], cap(ticker), client.get_sic(ticker)
        group = [(names[c], cap(names[c])) for c in by_sic.get(sic, []) if int(c) != int(client.resolve_cik(ticker))]
        band = [(t, m) for t, m in group if in_band(m, own_cap)]
        companies[ticker] = {"sic": sic, "close": close, "market_cap": own_cap, "own_metrics": len(own_metrics),
                             "wide": {**count_useful(by_size(band, own_cap), own_metrics, close, closes_of), "tickers": by_size(band, own_cap)[:20]},
                             "sic_only": count_useful(by_size(group, own_cap), own_metrics, close, closes_of)}
        c = companies[ticker]
        print(ticker, sic, {x: (c[x]["candidates"], c[x]["looked"], c[x]["reaches"]) for x in ("wide", "sic_only")}, flush=True)
    RESULT.write_text(json.dumps({"run_on": str(date.today()), "companies": companies, "peer_errors": errors, "cap_errors": sorted(cap_errors),
                                  "caps": caps, "peer_closes": closes}, indent=1))
    render(json.loads(RESULT.read_text()))


def render(r: dict) -> None:
    C = r["companies"]
    total = {x: sum(c[x]["reaches"] for c in C.values()) for x in ("wide", "sic_only")}
    build = total["wide"] >= NEEDED
    kinds = pd.Series([e.split(":")[0] for e in r["peer_errors"].values()], dtype=object).value_counts().to_dict()
    o = ["# Industry peers: wide size band and SIC only", "",
         f"Generated by `python -m scripts.measure_industry_peers_wide` (run {r['run_on']}, once); do not edit by hand. The definition and the "
         "criterion are in the script's header and were committed before the run.", "",
         f"- **Wide band (0.1 to 10 times the company's capitalization): {total['wide']} of {len(C)}** companies reach 5 useful peers.",
         f"- SIC only, any size (does not decide): {total['sic_only']} of {len(C)}.",
         f"- Criterion: at least {NEEDED} with the wide band. **{'Met: build it as informative' if build else 'Not met: it stays out, pending'}.**", "",
         f"With the wide band only {sum(c['wide']['candidates'] >= MIN_PEERS for c in C.values())} companies have 5 candidates at all, before looking at their figures.", "",
         "A useful peer has the figure, computed by this engine, in a fiscal year closed at most 3 years before the company's. A company reaches 5 "
         "when at least half of the metrics it has data for have 5 useful peers each.", "",
         f"Peers without SEC facts or not readable: {len(r['peer_errors'])} ({kinds or 'none'}). Capitalization lookups that failed with an error: "
         f"{len(r['cap_errors'])}; without one in Yahoo: {sum(v is None for v in r['caps'].values()) - len(r['cap_errors'])} of {len(r['caps'])}.", "",
         "Peers are looked at from the closest size outwards until the company reaches, so counts of a company that reaches are minimums.", "",
         "| Company | SIC | Wide: candidates | looked at | metrics with 5 | reaches | SIC only: candidates | looked at | metrics with 5 | reaches |", "|---" * 10 + "|"]
    for t, c in C.items():
        cells = []
        for x in ("wide", "sic_only"):
            m = c[x]
            cells += [m["candidates"], m["looked"], f"{sum(n >= MIN_PEERS for n in m['counts'].values())} of {c['own_metrics']}", "yes" if m["reaches"] else "no"]
        o.append(f"| {t} | {c['sic']} | " + " | ".join(map(str, cells)) + " |")
    DOC.write_text("\n".join(o) + "\n")
    print("\n".join(o[:13]))


if __name__ == "__main__":
    if sys.argv[1:] == ["render"]:
        render(json.loads(RESULT.read_text()))
    else:
        main()

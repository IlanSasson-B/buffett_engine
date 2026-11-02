"""Comparación por industria: encuentra pares (peers) de una empresa que
comparten su mismo código SIC (industria) Y su mismo rango de capitalización
de mercado (small/mid/large/blue chip), y promedia una métrica entre ellos.

Comparar una small cap con una blue chip del mismo SIC sería un error (según
el usuario): el benchmark debe estar en línea con el tamaño del negocio, no
solo con la industria.

Método:
1. Se ubica el bucket de market cap de la empresa objetivo (yfinance).
2. Se usa el endpoint `frames` de la SEC (una métrica de tamaño, `Assets`,
   para todo el universo de filers en un periodo) para encontrar candidatos
   ordenados por cercanía de tamaño a la empresa objetivo.
3. Para cada candidato (en orden de cercanía) se verifica su SIC (vía
   `get_submission`, cacheado) y su market cap bucket (vía yfinance). Se
   acumulan hasta `max_peers` que compartan AMBOS con la empresa objetivo,
   o se abandona tras `scan_budget` candidatos revisados.
4. Para cada peer confirmado se descarga su companyfacts completo (cacheado
   igual que en Fase 1) y se calcula la métrica pedida con
   normalizer + metrics, promediando entre los peers que sí la reportan.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.edgar_client import EdgarClient
from src.metrics import METRIC_FUNCTIONS
from src.normalizer import build_annual_table
from src.prices import PriceProvider

MARKET_CAP_BANDS_PATH = Path(__file__).resolve().parent.parent / "config" / "market_cap_bands.json"

ANCHOR_TAG = "Assets"
ANCHOR_UNIT = "USD"


def load_market_cap_bands(path: Path | str = MARKET_CAP_BANDS_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def get_market_cap_bucket(market_cap: float | None, bands: dict | None = None) -> str | None:
    if market_cap is None:
        return None
    bands = bands or load_market_cap_bands()
    for bucket, spec in bands.items():
        if bucket.startswith("_"):
            continue
        lo = spec.get("min", float("-inf"))
        hi = spec.get("max", float("inf"))
        if lo <= market_cap < hi:
            return bucket
    return None


def find_peer_candidates(
    edgar_client: EdgarClient,
    price_provider: PriceProvider,
    ticker: str,
    fiscal_year: int,
    max_peers: int = 10,
    scan_budget: int = 300,
    bands: dict | None = None,
) -> list[dict]:
    """Devuelve hasta `max_peers` candidatos que comparten SIC y market-cap bucket."""
    bands = bands or load_market_cap_bands()

    target_sic = edgar_client.get_sic(ticker)
    target_market_cap = price_provider.get_market_cap(ticker)
    target_bucket = get_market_cap_bucket(target_market_cap, bands)
    if target_sic is None or target_bucket is None:
        return []

    frame = edgar_client.get_frame(ANCHOR_TAG, ANCHOR_UNIT, f"CY{fiscal_year}Q4I")
    entries = frame.get("data", [])

    target_cik = edgar_client.resolve_cik(ticker)
    target_entry = next((e for e in entries if str(e["cik"]) == str(int(target_cik))), None)
    target_size = target_entry["val"] if target_entry else None
    if target_size is None:
        return []

    entries = [e for e in entries if str(e["cik"]) != str(int(target_cik))]
    entries.sort(key=lambda e: abs(e["val"] - target_size))

    cik_to_ticker = edgar_client.cik_to_ticker_map()

    peers: list[dict] = []
    for entry in entries[:scan_budget]:
        if len(peers) >= max_peers:
            break
        candidate_cik = str(entry["cik"])
        candidate_ticker = cik_to_ticker.get(candidate_cik)
        if not candidate_ticker:
            continue
        try:
            candidate_sic = edgar_client.get_sic(candidate_ticker)
        except Exception:
            continue
        if candidate_sic != target_sic:
            continue
        candidate_market_cap = price_provider.get_market_cap(candidate_ticker)
        candidate_bucket = get_market_cap_bucket(candidate_market_cap, bands)
        if candidate_bucket != target_bucket:
            continue
        peers.append(
            {
                "ticker": candidate_ticker,
                "cik": candidate_cik,
                "sic": candidate_sic,
                "market_cap": candidate_market_cap,
                "bucket": candidate_bucket,
            }
        )

    return peers


def compute_peer_average_metric(
    edgar_client: EdgarClient,
    peers: list[dict],
    metric: str,
    tag_map: dict | None = None,
) -> dict:
    """Promedia `metric` (último año fiscal disponible) entre los peers dados."""
    if metric not in METRIC_FUNCTIONS and tag_map is not None and metric not in tag_map:
        raise KeyError(f"Metric desconocido: {metric}")

    values: list[float] = []
    contributing: list[str] = []
    for peer in peers:
        try:
            facts = edgar_client.get_company_facts(peer["ticker"])
        except Exception:
            continue
        table = build_annual_table(facts, tag_map)
        if table.empty:
            continue
        if metric in METRIC_FUNCTIONS:
            # métrica derivada (ratio): se calcula fila por fila, no está en la tabla cruda.
            series = table.apply(METRIC_FUNCTIONS[metric], axis=1).dropna()
        elif metric in table.columns:
            series = table[metric].dropna()
        else:
            continue
        if series.empty:
            continue
        values.append(float(series.iloc[-1]))
        contributing.append(peer["ticker"])

    if not values:
        return {"peer_average": None, "n_peers": 0, "contributing_tickers": []}

    return {
        "peer_average": float(pd.Series(values).mean()),
        "n_peers": len(values),
        "contributing_tickers": contributing,
    }


def industry_benchmark(
    edgar_client: EdgarClient,
    price_provider: PriceProvider,
    ticker: str,
    metric: str,
    fiscal_year: int,
    tag_map: dict | None = None,
    max_peers: int = 10,
    scan_budget: int = 300,
) -> dict:
    """Benchmark de industria completo para una métrica: peers + promedio."""
    peers = find_peer_candidates(
        edgar_client, price_provider, ticker, fiscal_year, max_peers=max_peers, scan_budget=scan_budget
    )
    average = compute_peer_average_metric(edgar_client, peers, metric, tag_map)
    return {
        "ticker": ticker,
        "metric": metric,
        "fiscal_year": fiscal_year,
        "peers_found": len(peers),
        "peer_tickers": [p["ticker"] for p in peers],
        **average,
    }

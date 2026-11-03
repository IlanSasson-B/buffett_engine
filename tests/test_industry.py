"""Tests de src/industry.py.

- `get_market_cap_bucket` y `compute_peer_average_metric`: puros/offline,
  este último usando las fixtures REALES de EFX y TRU (peers de Moody's,
  encontrados en una corrida real contra la SEC+yfinance — ver
  docs/phase3_validation.md).
- `find_peer_candidates`: con EdgarClient y PriceProvider simulados (sin
  red), para no depender de la disponibilidad de la SEC/yfinance en CI.
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.industry import (
    compute_peer_average_metric,
    compute_peer_values,
    compute_percentile,
    find_peer_candidates,
    get_market_cap_bucket,
    industry_benchmark,
    load_market_cap_bands,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture(scope="module")
def bands():
    return load_market_cap_bands()


def test_get_market_cap_bucket(bands):
    assert get_market_cap_bucket(1_000_000_000, bands) == "small_cap"
    assert get_market_cap_bucket(5_000_000_000, bands) == "mid_cap"
    assert get_market_cap_bucket(50_000_000_000, bands) == "large_cap"
    assert get_market_cap_bucket(300_000_000_000, bands) == "blue_chip"


def test_get_market_cap_bucket_boundaries(bands):
    # exactamente en el límite: el lado "min" (inclusive) gana
    assert get_market_cap_bucket(2_000_000_000, bands) == "mid_cap"
    assert get_market_cap_bucket(200_000_000_000, bands) == "blue_chip"


def test_get_market_cap_bucket_none_market_cap(bands):
    assert get_market_cap_bucket(None, bands) is None


def test_ko_and_pep_are_different_cap_buckets_real_world_case(bands):
    # Caso real encontrado al construir esto: PEP (~$191B) queda justo por
    # debajo del umbral blue_chip ($200B) mientras KO (~$412B) está arriba.
    # Documenta por qué el scorer NO los trata como peers aunque ambos sean
    # "Beverages" (SIC 2080) — es la consecuencia esperada de la regla del
    # usuario de no mezclar tamaños, no un bug.
    assert get_market_cap_bucket(191_356_101_643, bands) == "large_cap"
    assert get_market_cap_bucket(412_251_308_640, bands) == "blue_chip"


# --- find_peer_candidates, con red simulada ----------------------------------

def _make_fake_client(frame_entries, sic_by_cik, target_cik):
    client = MagicMock()
    client.get_sic.side_effect = lambda ticker_or_cik: sic_by_cik.get(str(ticker_or_cik))
    client.resolve_cik.return_value = target_cik
    client.get_frame.return_value = {"data": frame_entries}
    client.cik_to_ticker_map.return_value = {
        str(e["cik"]): e["entityName"] for e in frame_entries
    }
    return client


def test_find_peer_candidates_matches_sic_and_bucket():
    target_cik = "1"
    frame_entries = [
        {"cik": 1, "entityName": "TARGET", "val": 100_000_000_000},
        {"cik": 2, "entityName": "SAME_SIC_SAME_BUCKET", "val": 95_000_000_000},
        {"cik": 3, "entityName": "SAME_SIC_DIFF_BUCKET", "val": 1_000_000_000},
        {"cik": 4, "entityName": "DIFF_SIC_SAME_BUCKET", "val": 98_000_000_000},
    ]
    sic_by_cik = {"TARGET": "2080", "SAME_SIC_SAME_BUCKET": "2080",
                  "SAME_SIC_DIFF_BUCKET": "2080", "DIFF_SIC_SAME_BUCKET": "9999"}
    client = _make_fake_client(frame_entries, sic_by_cik, target_cik)
    client.get_sic.side_effect = lambda t: sic_by_cik.get(t, sic_by_cik.get(str(t)))

    prices = MagicMock()
    market_caps = {
        "TARGET": 50_000_000_000, "SAME_SIC_SAME_BUCKET": 48_000_000_000,
        "SAME_SIC_DIFF_BUCKET": 1_500_000_000, "DIFF_SIC_SAME_BUCKET": 49_000_000_000,
    }
    prices.get_market_cap.side_effect = lambda t: market_caps.get(t)

    # resolve_cik("TARGET") -> "1"; get_sic("TARGET") -> "2080" via sic lookup by ticker
    client.resolve_cik.side_effect = lambda t: "1" if t == "TARGET" else None

    peers = find_peer_candidates(client, prices, "TARGET", fiscal_year=2023, max_peers=10)
    tickers = [p["ticker"] for p in peers]
    assert tickers == ["SAME_SIC_SAME_BUCKET"]


def test_find_peer_candidates_returns_empty_when_sic_or_cap_missing():
    client = MagicMock()
    client.get_sic.return_value = None
    prices = MagicMock()
    prices.get_market_cap.return_value = None
    peers = find_peer_candidates(client, prices, "UNKNOWN", fiscal_year=2023)
    assert peers == []


# --- compute_peer_average_metric, con fixtures REALES ------------------------

def _load_fixture(ticker: str) -> dict:
    path = FIXTURES_DIR / f"{ticker}.json"
    if not path.exists():
        pytest.skip(f"Fixture {path} does not exist. Run: python -m scripts.fetch_fixtures")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def test_compute_peer_average_metric_with_real_peers():
    efx_facts = _load_fixture("EFX")
    tru_facts = _load_fixture("TRU")

    client = MagicMock()
    client.get_company_facts.side_effect = lambda ticker: {"EFX": efx_facts, "TRU": tru_facts}[ticker]

    peers = [{"ticker": "EFX"}, {"ticker": "TRU"}]
    result = compute_peer_average_metric(client, peers, "gross_profit_margin")

    assert result["n_peers"] == 2
    assert set(result["contributing_tickers"]) == {"EFX", "TRU"}
    assert 0 < result["peer_average"] < 1


def test_compute_peer_average_metric_skips_peers_without_the_metric():
    efx_facts = _load_fixture("EFX")
    client = MagicMock()
    client.get_company_facts.side_effect = lambda ticker: efx_facts if ticker == "EFX" else (_ for _ in ()).throw(Exception("boom"))
    peers = [{"ticker": "EFX"}, {"ticker": "BROKEN"}]
    result = compute_peer_average_metric(client, peers, "gross_profit_margin")
    assert result["n_peers"] == 1
    assert result["contributing_tickers"] == ["EFX"]


def test_compute_peer_average_metric_no_peers_returns_none():
    client = MagicMock()
    result = compute_peer_average_metric(client, [], "gross_profit_margin")
    assert result["peer_average"] is None
    assert result["n_peers"] == 0


def test_industry_benchmark_combines_peers_and_average(monkeypatch):
    efx_facts = _load_fixture("EFX")
    tru_facts = _load_fixture("TRU")

    client = MagicMock()
    client.get_company_facts.side_effect = lambda ticker: {"EFX": efx_facts, "TRU": tru_facts}[ticker]
    prices = MagicMock()

    import src.industry as industry_module

    monkeypatch.setattr(
        industry_module,
        "find_peer_candidates",
        lambda *a, **k: [{"ticker": "EFX"}, {"ticker": "TRU"}],
    )

    result = industry_benchmark(client, prices, "MCO", "rnd_pct_of_gross_profit", fiscal_year=2023)
    assert result["ticker"] == "MCO"
    assert result["peers_found"] == 2


# --- compute_percentile -------------------------------------------------------

def test_percentile_higher_is_better_best_in_group():
    # empresa en el tope del grupo -> percentil más alto
    pct = compute_percentile(100.0, [10.0, 20.0, 30.0], direction="higher_is_better")
    assert pct == 100.0


def test_percentile_higher_is_better_worst_in_group():
    pct = compute_percentile(1.0, [10.0, 20.0, 30.0], direction="higher_is_better")
    assert pct == 25.0  # 1 de 4 valores (ella misma) es <= 1.0


def test_percentile_lower_is_better_inverts_ranking():
    # para lower_is_better, el valor MÁS BAJO del grupo debe dar percentil alto
    pct_low_value = compute_percentile(1.0, [10.0, 20.0, 30.0], direction="lower_is_better")
    pct_high_value = compute_percentile(100.0, [10.0, 20.0, 30.0], direction="lower_is_better")
    assert pct_low_value == 100.0
    assert pct_high_value == 25.0


def test_percentile_none_for_missing_value():
    assert compute_percentile(None, [1.0, 2.0], direction="higher_is_better") is None
    assert compute_percentile(float("nan"), [1.0, 2.0], direction="higher_is_better") is None


def test_percentile_none_when_not_enough_peers():
    assert compute_percentile(5.0, [], direction="higher_is_better") is None


def test_compute_peer_values_with_real_fixtures():
    efx_facts = _load_fixture("EFX")
    tru_facts = _load_fixture("TRU")
    client = MagicMock()
    client.get_company_facts.side_effect = lambda ticker: {"EFX": efx_facts, "TRU": tru_facts}[ticker]
    peers = [{"ticker": "EFX"}, {"ticker": "TRU"}]
    values = compute_peer_values(client, peers, "gross_profit_margin")
    assert set(values.keys()) == {"EFX", "TRU"}
    assert all(0 < v < 1 for v in values.values())


def test_industry_benchmark_with_company_value_adds_percentile(monkeypatch):
    efx_facts = _load_fixture("EFX")
    tru_facts = _load_fixture("TRU")
    client = MagicMock()
    client.get_company_facts.side_effect = lambda ticker: {"EFX": efx_facts, "TRU": tru_facts}[ticker]
    prices = MagicMock()

    import src.industry as industry_module

    monkeypatch.setattr(
        industry_module,
        "find_peer_candidates",
        lambda *a, **k: [{"ticker": "EFX"}, {"ticker": "TRU"}],
    )

    result = industry_benchmark(
        client, prices, "MCO", "gross_profit_margin", fiscal_year=2023,
        company_value=0.95, direction="higher_is_better",
    )
    assert result["percentile"] == 100.0  # 0.95 supera a EFX y TRU


def test_industry_benchmark_without_company_value_has_no_percentile_key(monkeypatch):
    client = MagicMock()
    prices = MagicMock()
    import src.industry as industry_module

    monkeypatch.setattr(industry_module, "find_peer_candidates", lambda *a, **k: [])
    result = industry_benchmark(client, prices, "MCO", "gross_profit_margin", fiscal_year=2023)
    assert "percentile" not in result

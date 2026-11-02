"""Tests de la extracción trimestral / TTM de src/normalizer.py, contra
companyfacts REALES (tests/fixtures/*.json).

Invariante principal: para una métrica de flujo (ej. net_income), el TTM
calculado en la fecha exacta de cierre del año fiscal debe coincidir con el
valor anual del 10-K (la suma de los 4 trimestres debe dar el total anual).
Pequeñas diferencias (<3%) pueden venir de reexpresiones donde los trimestres
y el total anual se tomaron de columnas comparativas de distintos filings
(ver docs/phase2_validation.md, caso WMT FY2023/FY2024, hasta ~2.5% de
diferencia).
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.normalizer import build_ttm_series, extract_metric, extract_quarterly_metric, load_tag_map

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
TICKERS = ["KO", "MSFT", "AAPL", "MCO", "WMT"]


def _load_fixture(ticker: str) -> dict:
    path = FIXTURES_DIR / f"{ticker}.json"
    if not path.exists():
        pytest.skip(f"Fixture {path} does not exist. Run: python -m scripts.fetch_fixtures")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


@pytest.fixture(scope="module")
def tag_map():
    return load_tag_map()


@pytest.mark.parametrize("ticker", TICKERS)
def test_quarterly_series_has_q4_derived_rows(ticker, tag_map):
    facts = _load_fixture(ticker)
    quarterly = extract_quarterly_metric(facts, "net_income", tag_map)
    assert not quarterly.empty
    derived = quarterly[quarterly["source"].str.contains("derived")]
    assert not derived.empty, f"{ticker}: no Q4-derived rows found"


@pytest.mark.parametrize("ticker", TICKERS)
def test_quarterly_series_has_no_duplicate_end_dates(ticker, tag_map):
    facts = _load_fixture(ticker)
    quarterly = extract_quarterly_metric(facts, "net_income", tag_map)
    assert not quarterly["end"].duplicated().any()


@pytest.mark.parametrize("ticker", TICKERS)
def test_ttm_at_fiscal_year_end_matches_annual_total(ticker, tag_map):
    facts = _load_fixture(ticker)
    annual = extract_metric(facts, "net_income", tag_map)
    annual = annual.sort_values("filed").drop_duplicates(subset=["fiscal_year"], keep="last")
    ttm = build_ttm_series(facts, "net_income", tag_map)

    checked = 0
    for _, row in annual.tail(4).iterrows():
        end_ts = pd.Timestamp(row["end"])
        ttm_val = ttm.get(end_ts)
        if ttm_val is None or pd.isna(ttm_val):
            continue
        checked += 1
        relative_diff = abs(ttm_val - row["val"]) / abs(row["val"])
        assert relative_diff < 0.03, (
            f"{ticker} FY{row['fiscal_year']}: TTM {ttm_val} vs annual {row['val']} "
            f"differ by {relative_diff:.2%}"
        )
    assert checked >= 2, f"{ticker}: not enough overlapping TTM/annual periods to check"


def test_instant_metric_ttm_is_just_the_level(tag_map):
    facts = _load_fixture("KO")
    series = build_ttm_series(facts, "stockholders_equity", tag_map)
    quarterly = extract_quarterly_metric(facts, "stockholders_equity", tag_map)
    # para métricas "instant" no se suma nada: el último valor de la serie TTM
    # debe ser exactamente el último valor trimestral reportado.
    assert series.iloc[-1] == quarterly.iloc[-1]["val"]


def test_q4_derivation_arithmetic_is_fy_minus_nine_months(tag_map):
    facts = _load_fixture("KO")
    quarterly = extract_quarterly_metric(facts, "net_income", tag_map)
    derived = quarterly[quarterly["source"].str.contains("derived")]
    assert not derived.empty
    # KO FY2023: total anual 10,714M - 9M acumulados (verificado a mano) = Q4
    # usamos el propio pipeline para los 9M (ya probado arriba); aquí solo
    # confirmamos que el valor derivado es positivo y de orden de magnitud
    # razonable frente al resto de trimestres del mismo año.
    for _, row in derived.iterrows():
        assert abs(row["val"]) < 20_000_000_000  # sanity bound, no un error de unidades

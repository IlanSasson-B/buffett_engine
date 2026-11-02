"""Tests de src/normalizer.py contra companyfacts REALES (tests/fixtures/*.json).

Los valores esperados fueron verificados a mano contra el 10-K real de cada
empresa (ver docs/phase1_validation.md). Si SEC restates un año o cambia de
tag, estos tests fallan a propósito para que se revise el mapa de tags.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.normalizer import build_annual_table, compute_ttm, extract_metric, load_tag_map

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
TICKERS = ["KO", "MSFT", "AAPL", "MCO", "WMT"]


def _load_fixture(ticker: str) -> dict:
    path = FIXTURES_DIR / f"{ticker}.json"
    if not path.exists():
        pytest.skip(f"Fixture {path} no existe. Corre: python -m scripts.fetch_fixtures")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


@pytest.fixture(scope="module")
def tag_map():
    return load_tag_map()


@pytest.fixture(scope="module", params=TICKERS)
def company_table(request, tag_map):
    facts = _load_fixture(request.param)
    return request.param, build_annual_table(facts, tag_map)


# Cifras verificadas a mano contra el 10-K real (en USD, ver docs/phase1_validation.md)
EXPECTED_REVENUE = {
    ("KO", 2019): 37_266_000_000,
    ("KO", 2020): 33_014_000_000,
    ("KO", 2021): 38_655_000_000,
    ("KO", 2022): 43_004_000_000,
    ("AAPL", 2023): 383_285_000_000,
    ("AAPL", 2024): 391_035_000_000,
    ("MSFT", 2023): 211_915_000_000,
    ("MSFT", 2024): 245_122_000_000,
    ("MCO", 2022): 5_468_000_000,
    ("WMT", 2023): 605_881_000_000,
}

EXPECTED_EPS_DILUTED = {
    ("AAPL", 2023): 6.13,
    ("AAPL", 2024): 6.08,
    ("MSFT", 2024): 11.80,
}


def test_annual_table_has_rows_for_all_companies(company_table):
    ticker, table = company_table
    assert len(table) >= 4, f"{ticker}: se esperaban al menos 4 años de 10-K"


def test_revenue_matches_known_10k_figures(company_table):
    ticker, table = company_table
    for (t, year), expected in EXPECTED_REVENUE.items():
        if t != ticker:
            continue
        assert year in table.index, f"{ticker}: falta el año fiscal {year}"
        actual = table.loc[year, "revenue"]
        assert actual == expected, f"{ticker} {year}: revenue {actual} != esperado {expected}"


def test_diluted_eps_matches_known_10k_figures(company_table):
    ticker, table = company_table
    for (t, year), expected in EXPECTED_EPS_DILUTED.items():
        if t != ticker:
            continue
        actual = table.loc[year, "eps_diluted"]
        assert actual == pytest.approx(expected, abs=0.01), (
            f"{ticker} {year}: eps_diluted {actual} != esperado {expected}"
        )


def test_gross_profit_margin_is_sane_for_each_company(company_table):
    ticker, table = company_table
    margins = (table["gross_profit"] / table["revenue"]).dropna()
    assert not margins.empty
    # ningún margen bruto debería salir negativo ni mayor a 100% por un error de mapeo
    assert (margins > 0).all()
    assert (margins < 1).all()


def test_gross_profit_is_derived_when_tag_missing():
    # KO sí reporta GrossProfit directo; forzamos la derivación quitando ese tag
    # del mapa para probar el fallback revenue - cost_of_revenue.
    facts = _load_fixture("KO")
    tag_map = load_tag_map()
    tag_map["gross_profit"] = {"tags": [], "derive_if_missing": "revenue - cost_of_revenue"}
    table = build_annual_table(facts, tag_map)
    assert "gross_profit" in table.columns
    assert table["gross_profit"].notna().any()


def test_extract_metric_dedupes_restated_values():
    facts = _load_fixture("KO")
    tag_map = load_tag_map()
    df = extract_metric(facts, "revenue", tag_map)
    # no debe haber dos filas para el mismo periodo (start, end)
    duplicated = df.duplicated(subset=["start", "end"])
    assert not duplicated.any()


def test_compute_ttm_sums_last_four_quarters():
    import pandas as pd

    quarterly = pd.DataFrame(
        {
            "end": ["2023-03-31", "2023-06-30", "2023-09-30", "2023-12-31", "2024-03-31"],
            "val": [10, 20, 30, 40, 15],
        }
    )
    ttm = compute_ttm(quarterly)
    # último TTM = Q2'23+Q3'23+Q4'23+Q1'24 = 20+30+40+15
    assert ttm.iloc[-1] == 105
    # primeros 3 periodos no tienen suficientes trimestres previos
    assert ttm.iloc[:3].isna().all()

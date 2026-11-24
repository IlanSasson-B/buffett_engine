"""Tests de src/scorer.py: el checklist de 14 métricas / 28 puntos.

Usa la fila real de KO FY2023 (ya validada en tests/test_metrics.py) para
verificar el puntaje punto por punto, más casos sintéticos en los límites
exactos de cada banda verde/amarillo/rojo y los casos especiales
(R&D ausente, Preferred Stock, Free Cash Flow binario, industry-relative).
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.normalizer import build_annual_table
from src.scorer import (
    MIN_PEERS,
    flag_buyback_distortion,
    load_benchmarks,
    overall_verdict,
    score_company,
    score_metric,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture(scope="module")
def benchmarks():
    return load_benchmarks()


@pytest.fixture(scope="module")
def ko_row():
    path = FIXTURES_DIR / "KO.json"
    if not path.exists():
        pytest.skip(f"Fixture {path} does not exist. Run: python -m scripts.fetch_fixtures")
    with open(path, encoding="utf-8") as fh:
        facts = json.load(fh)
    table = build_annual_table(facts)
    return table.loc[2023]


def test_ko_fy2023_full_scorecard(ko_row, benchmarks):
    result = score_company(ko_row, benchmarks)
    expected_ratings = {
        "gross_profit_margin": "green",
        "sga_pct_of_gross_profit": "yellow",
        "rnd_pct_of_gross_profit": "unknown",  # sin dato
        "depreciation_pct_of_gross_profit": "green",
        "interest_expense_pct_of_operating_income": "green",
        "net_profit_margin": "green",
        "long_term_debt_years_to_pay": "yellow",
        "total_debt_to_equity": "red",  # equity reducido por recompras (ver flag_buyback_distortion)
        "return_on_equity": "green",
        "return_on_assets": "green",
        "preferred_stock_value": "unknown",  # sin dato
        "capex_pct_of_net_earnings": "green",
        "free_cash_flow": "green",
        "operating_cf_to_net_income": "green",
    }
    for metric, expected in expected_ratings.items():
        assert result["metrics"][metric]["rating"] == expected, metric

    assert result["missing_metrics"] == ["rnd_pct_of_gross_profit", "preferred_stock_value"]
    assert result["max_points"] == 24
    assert result["total_points"] == 20
    assert result["pct"] == pytest.approx(20 / 24)
    assert result["verdict"] == "green"


def test_ko_has_buyback_distortion_warning(ko_row):
    warnings = flag_buyback_distortion(ko_row)
    assert len(warnings) == 1
    assert "buyback" in warnings[0].lower()


# --- Umbrales exactos (verde/amarillo/rojo) ----------------------------------

def test_higher_is_better_boundaries(benchmarks):
    spec = benchmarks["gross_profit_margin"]  # green=0.40, red=0.20
    assert score_metric("gross_profit_margin", 0.40, spec)[0] == "green"
    assert score_metric("gross_profit_margin", 0.399, spec)[0] == "yellow"
    assert score_metric("gross_profit_margin", 0.1999, spec)[0] == "red"
    assert score_metric("gross_profit_margin", 0.20, spec)[0] == "yellow"  # red es estrictamente <


def test_lower_is_better_boundaries(benchmarks):
    spec = benchmarks["capex_pct_of_net_earnings"]  # green=0.25, red=0.50
    assert score_metric("capex_pct_of_net_earnings", 0.25, spec)[0] == "green"
    assert score_metric("capex_pct_of_net_earnings", 0.26, spec)[0] == "yellow"
    assert score_metric("capex_pct_of_net_earnings", 0.50, spec)[0] == "yellow"  # red es estrictamente >
    assert score_metric("capex_pct_of_net_earnings", 0.51, spec)[0] == "red"


def test_missing_value_is_unknown_not_an_error(benchmarks):
    spec = benchmarks["gross_profit_margin"]
    rating, points = score_metric("gross_profit_margin", None, spec)
    assert rating == "unknown"
    assert points == 0
    rating, points = score_metric("gross_profit_margin", float("nan"), spec)
    assert rating == "unknown"


def test_binary_positive_free_cash_flow(benchmarks):
    spec = benchmarks["free_cash_flow"]
    assert score_metric("free_cash_flow", 1.0, spec)[0] == "green"
    assert score_metric("free_cash_flow", -1.0, spec)[0] == "red"
    assert score_metric("free_cash_flow", 0.0, spec)[0] == "red"


# --- Preferred stock ----------------------------------------------------------

def test_preferred_stock_zero_is_green_and_missing_is_unknown(benchmarks):
    spec = benchmarks["preferred_stock_value"]
    assert score_metric("preferred_stock_value", 0, spec)[0] == "green"
    assert score_metric("preferred_stock_value", None, spec)[0] == "unknown"


def test_preferred_stock_nonzero_without_peer_data_is_yellow(benchmarks):
    spec = benchmarks["preferred_stock_value"]
    assert score_metric("preferred_stock_value", 500_000_000, spec)[0] == "yellow"


def test_preferred_stock_nonzero_above_peer_average_is_red(benchmarks):
    spec = benchmarks["preferred_stock_value"]
    rating, _ = score_metric("preferred_stock_value", 1000, spec, peer_average=500)
    assert rating == "red"
    rating, _ = score_metric("preferred_stock_value", 400, spec, peer_average=500)
    assert rating == "yellow"


# --- R&D relativo a industria -------------------------------------------------

def test_rnd_relative_to_industry_scoring(benchmarks):
    spec = benchmarks["rnd_pct_of_gross_profit"]
    # company at 50% of peer average or less -> green
    assert score_metric("rnd_pct_of_gross_profit", 0.05, spec, peer_average=0.10)[0] == "green"
    # between 50% and 100% of peer average -> yellow
    assert score_metric("rnd_pct_of_gross_profit", 0.08, spec, peer_average=0.10)[0] == "yellow"
    # above peer average -> red
    assert score_metric("rnd_pct_of_gross_profit", 0.15, spec, peer_average=0.10)[0] == "red"


def test_rnd_zero_is_always_green_even_above_peer_average(benchmarks):
    spec = benchmarks["rnd_pct_of_gross_profit"]
    assert score_metric("rnd_pct_of_gross_profit", 0.0, spec, peer_average=0.0)[0] == "green"


def test_rnd_falls_back_to_absolute_without_peer_data(benchmarks):
    spec = benchmarks["rnd_pct_of_gross_profit"]  # green=0.15, red=0.30
    assert score_metric("rnd_pct_of_gross_profit", 0.10, spec, peer_average=None)[0] == "green"
    assert score_metric("rnd_pct_of_gross_profit", 0.40, spec, peer_average=None)[0] == "red"


# --- overall_verdict ----------------------------------------------------------

def test_overall_verdict_bands():
    assert overall_verdict(0.80, 14) == "green"
    assert overall_verdict(0.75, 14) == "green"
    assert overall_verdict(0.60, 14) == "yellow"
    assert overall_verdict(0.50, 14) == "yellow"
    assert overall_verdict(0.49, 14) == "red"
    assert overall_verdict(None, 14) == "insufficient_data"


def test_score_company_uses_peer_averages():
    row = pd.Series({"revenue": 100.0, "gross_profit": 60.0, "research_and_development": 10.0})
    benchmarks = load_benchmarks()
    result = score_company(row, benchmarks, peer_averages={"rnd_pct_of_gross_profit": 0.50},
                           peer_counts={"rnd_pct_of_gross_profit": MIN_PEERS})
    # R&D/GP = 10/60 = 0.1667; 0.1667 / 0.50 = 0.33 <= 0.5 -> green (relativo),
    # aunque en términos absolutos (0.1667, entre 0.15 y 0.30) hubiera sido amarillo.
    assert result["metrics"]["rnd_pct_of_gross_profit"]["rating"] == "green"
    assert result["metrics"]["rnd_pct_of_gross_profit"]["used_peer_average"] == 0.50


@pytest.mark.parametrize("counts", [{"rnd_pct_of_gross_profit": MIN_PEERS - 1}, {}, None])
def test_average_of_too_few_peers_is_ignored(counts):
    row = pd.Series({"revenue": 100.0, "gross_profit": 60.0, "research_and_development": 10.0})
    metric = score_company(row, peer_averages={"rnd_pct_of_gross_profit": 0.50}, peer_counts=counts)["metrics"]["rnd_pct_of_gross_profit"]
    # 0.1667: verde frente al promedio 0.50, amarillo con el umbral fijo (0.15-0.30)
    assert (metric["rating"], metric["used_peer_average"]) == ("yellow", None)


@pytest.mark.parametrize("n, rating", [(MIN_PEERS - 1, "yellow"), (MIN_PEERS, "red")])
def test_preferred_stock_needs_the_same_number_of_peers(n, rating):
    row = pd.Series({"preferred_stock_value": 1000.0})
    result = score_company(row, peer_averages={"preferred_stock_value": 500.0}, peer_counts={"preferred_stock_value": n})
    assert result["metrics"]["preferred_stock_value"]["rating"] == rating


def test_minimum_number_of_peers_is_five():
    assert MIN_PEERS == 5


def test_missing_data_is_unknown_for_every_metric(benchmarks):
    result = score_company(pd.Series(dtype=float), benchmarks)
    assert {m["rating"] for m in result["metrics"].values()} == {"unknown"}
    assert len(result["missing_metrics"]) == result["n_metrics"] == 14
    assert (result["pct"], result["verdict"]) == (None, "insufficient_data")


def test_reported_zero_rnd_is_still_green(benchmarks):
    row = pd.Series({"research_and_development": 0.0, "gross_profit": 10.0})
    assert score_company(row, benchmarks)["metrics"]["rnd_pct_of_gross_profit"]["rating"] == "green"


def test_verdict_requires_ten_rated_metrics():
    assert overall_verdict(1.0, 9) == "insufficient_data"
    assert overall_verdict(1.0, 10) == "green"


def test_score_company_counts_rated_metrics_for_the_verdict():
    row = pd.Series({"revenue": 100.0, "gross_profit": 60.0, "net_income": 25.0, "total_assets": 100.0, "stockholders_equity": 60.0})
    result = score_company(row)
    assert result["n_metrics"] - len(result["missing_metrics"]) < 10
    assert result["verdict"] == "insufficient_data" and result["pct"] == 1.0

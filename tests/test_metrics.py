"""Tests de src/metrics.py: cifras verificadas a mano contra la fila KO FY2023
de la tabla anual (ver tests/test_normalizer.py para cómo se obtiene esa fila),
más casos sintéticos para la protección contra división por cero.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src import metrics
from src.normalizer import build_annual_table

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def _load_ko_fy2023_row() -> pd.Series:
    path = FIXTURES_DIR / "KO.json"
    if not path.exists():
        pytest.skip(f"Fixture {path} does not exist. Run: python -m scripts.fetch_fixtures")
    with open(path, encoding="utf-8") as fh:
        facts = json.load(fh)
    table = build_annual_table(facts)
    return table.loc[2023]


@pytest.fixture(scope="module")
def ko_row():
    return _load_ko_fy2023_row()


# Valores verificados a mano a partir del 10-K de KO FY2023:
# revenue=45,754M, gross_profit=27,234M, net_income=10,714M, operating_income=11,311M,
# interest_expense=1,527M, pretax_income=12,952M, income_tax_expense=2,249M,
# current_assets=26,732M, current_liabilities=23,571M, total_assets=97,703M,
# long_term_debt=35,547M, stockholders_equity=25,941M, operating_cash_flow=11,599M,
# capex=1,852M.

def test_gross_profit_margin(ko_row):
    assert metrics.gross_profit_margin(ko_row) == pytest.approx(27234 / 45754, abs=1e-6)


def test_net_profit_margin(ko_row):
    assert metrics.net_profit_margin(ko_row) == pytest.approx(10714 / 45754, abs=1e-6)


def test_interest_expense_pct_of_operating_income(ko_row):
    assert metrics.interest_expense_pct_of_operating_income(ko_row) == pytest.approx(1527 / 11311, abs=1e-6)


def test_tax_check(ko_row):
    assert metrics.tax_check(ko_row) == pytest.approx(2249 / 12952, abs=1e-6)


def test_current_ratio(ko_row):
    assert metrics.current_ratio(ko_row) == pytest.approx(26732 / 23571, abs=1e-6)


def test_return_on_assets(ko_row):
    assert metrics.return_on_assets(ko_row) == pytest.approx(10714 / 97703, abs=1e-6)


def test_long_term_debt_years_to_pay(ko_row):
    assert metrics.long_term_debt_years_to_pay(ko_row) == pytest.approx(35547 / 10714, abs=1e-6)


def test_return_on_equity(ko_row):
    assert metrics.return_on_equity(ko_row) == pytest.approx(10714 / 25941, abs=1e-6)


def test_capex_pct_of_net_earnings(ko_row):
    assert metrics.capex_pct_of_net_earnings(ko_row) == pytest.approx(1852 / 10714, abs=1e-6)


def test_free_cash_flow(ko_row):
    assert metrics.free_cash_flow(ko_row) == pytest.approx(11_599_000_000 - 1_852_000_000, abs=1)


def test_missing_field_returns_none_not_error(ko_row):
    # KO no reporta R&D por separado -> debe dar None, no KeyError ni NaN sin control.
    assert metrics.rnd_pct_of_gross_profit(ko_row) is None


def test_total_liabilities_is_derived_when_tag_missing(ko_row):
    # KO no reporta un tag "Liabilities" directo; normalizer.py lo deriva como
    # total_assets - stockholders_equity (ver config/xbrl_tag_map.json), así
    # que total_debt_to_equity SÍ se puede calcular (71,762 / 25,941).
    assert ko_row["total_liabilities"] == pytest.approx(97703000000 - 25941000000, abs=1)
    assert metrics.total_debt_to_equity(ko_row) == pytest.approx(71762000000 / 25941000000, abs=1e-6)


# --- Casos sintéticos: división por cero / NaN -------------------------------

def test_zero_denominator_returns_none():
    row = pd.Series({"gross_profit": 100.0, "revenue": 0.0})
    assert metrics.gross_profit_margin(row) is None


def test_nan_numerator_returns_none():
    row = pd.Series({"net_income": float("nan"), "revenue": 100.0})
    assert metrics.net_profit_margin(row) is None


def test_negative_equity_does_not_raise():
    # Empresa que recompró tanto que el equity es negativo: no debe tronar,
    # solo entregar un ratio (posiblemente extremo) que el scorer interprete.
    row = pd.Series({"net_income": 50.0, "stockholders_equity": -10.0})
    result = metrics.return_on_equity(row)
    assert result == pytest.approx(-5.0)


def test_compute_all_metrics_runs_on_full_table():
    path = FIXTURES_DIR / "KO.json"
    if not path.exists():
        pytest.skip(f"Fixture {path} does not exist. Run: python -m scripts.fetch_fixtures")
    with open(path, encoding="utf-8") as fh:
        facts = json.load(fh)
    table = build_annual_table(facts)
    result = metrics.compute_all_metrics(table)
    assert set(metrics.METRIC_FUNCTIONS.keys()) == set(result.columns)
    assert len(result) == len(table)

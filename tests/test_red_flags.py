"""Tests de src/red_flags.py: casos sintéticos para cada check (deterministas,
sin red), más una corrida contra datos reales para confirmar el fix de
materialidad en goodwill (KO reporta impairments de $6-14M, irrelevantes
frente a su utilidad neta de ~$10,000M — no debían disparar la alerta)."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

from src.normalizer import build_annual_table
from src.red_flags import (
    check_eps_consistency,
    check_gain_on_sale_inflation,
    check_goodwill_impairment,
    check_investing_cf_positive,
    check_ocf_less_than_net_income,
    check_pe_ratio,
    check_recurring_stock_issuance,
    check_retained_earnings_trend,
    scan_red_flags,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def test_eps_consistency_flags_frequent_declines():
    eps = pd.Series([1.0, 1.1, 0.9, 1.2, 0.8, 1.3, 0.7, 1.4, 1.5, 1.6])
    assert check_eps_consistency(eps) is not None


def test_eps_consistency_passes_for_steady_growth():
    eps = pd.Series([1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9])
    assert check_eps_consistency(eps) is None


def test_eps_consistency_none_for_too_few_points():
    assert check_eps_consistency(pd.Series([1.0, 1.1])) is None


def test_retained_earnings_negative_flags_red():
    series = pd.Series([10.0, 20.0, -5.0])
    result = check_retained_earnings_trend(series)
    assert result is not None
    assert result["flag"] == "retained_earnings_negative"


def test_retained_earnings_flat_flags_yellow():
    series = pd.Series([100.0, 95.0, 90.0, 100.0])
    result = check_retained_earnings_trend(series)
    assert result is not None
    assert result["flag"] == "retained_earnings_flat_or_declining"


def test_retained_earnings_growing_is_clean():
    series = pd.Series([100.0, 110.0, 125.0, 140.0])
    assert check_retained_earnings_trend(series) is None


def test_ocf_below_net_income_flags_when_recurring():
    table = pd.DataFrame(
        {"operating_cash_flow": [90, 80, 110, 120, 130], "net_income": [100, 100, 100, 100, 100]}
    )
    result = check_ocf_less_than_net_income(table)
    assert result is not None


def test_ocf_below_net_income_clean_when_isolated():
    table = pd.DataFrame(
        {"operating_cash_flow": [90, 110, 120, 130, 140], "net_income": [100, 100, 100, 100, 100]}
    )
    assert check_ocf_less_than_net_income(table) is None


def test_investing_cf_recurring_positive_flags():
    table = pd.DataFrame({"investing_cash_flow": [10, -5, 8, -3, 6]})
    assert check_investing_cf_positive(table) is not None


def test_investing_cf_mostly_negative_is_clean():
    table = pd.DataFrame({"investing_cash_flow": [-10, -5, 8, -3, -6]})
    assert check_investing_cf_positive(table) is None


def test_recurring_stock_issuance_nets_against_repurchases():
    # emite mucho pero recompra más -> dilución neta negativa -> no se dispara
    table = pd.DataFrame(
        {"stock_issuance_proceeds": [50, 50, 50, 50, 50], "stock_repurchases": [100, 100, 100, 100, 100]}
    )
    assert check_recurring_stock_issuance(table) is None


def test_recurring_stock_issuance_flags_net_dilution():
    table = pd.DataFrame(
        {"stock_issuance_proceeds": [100, 100, 100, 100, 100], "stock_repurchases": [10, 10, 10, 10, 10]}
    )
    result = check_recurring_stock_issuance(table)
    assert result is not None
    assert result["flag"] == "recurring_stock_issuance"


def test_goodwill_impairment_ignores_immaterial_amounts():
    # como KO real: impairment de $10M frente a $10,000M de utilidad neta
    table = pd.DataFrame({"goodwill_impairment": [10_000_000, 8_000_000], "net_income": [10_000_000_000] * 2})
    assert check_goodwill_impairment(table) is None


def test_goodwill_impairment_flags_material_amounts():
    table = pd.DataFrame({"goodwill_impairment": [500_000_000], "net_income": [1_000_000_000]})
    result = check_goodwill_impairment(table)
    assert result is not None
    assert result["flag"] == "goodwill_impairment"


def test_gain_on_sale_inflation_flags_material_gain():
    row = pd.Series({"gain_on_sale_of_assets": 50.0, "net_income": 100.0})
    result = check_gain_on_sale_inflation(row, threshold=0.10)
    assert result is not None


def test_gain_on_sale_inflation_clean_for_small_gain():
    row = pd.Series({"gain_on_sale_of_assets": 2.0, "net_income": 100.0})
    assert check_gain_on_sale_inflation(row, threshold=0.10) is None


def test_pe_ratio_flags_above_40():
    table = pd.DataFrame({"eps_diluted": [1.0, 1.0, 1.0]}, index=[2021, 2022, 2023])
    prices = MagicMock()
    prices.get_current_price.return_value = 50.0  # P/E = 50
    prices.get_price_near.return_value = 20.0  # historical P/E = 20
    result = check_pe_ratio("TEST", table, prices)
    assert result is not None
    assert result["flag"] == "pe_above_40"


def test_pe_ratio_clean_when_reasonable():
    table = pd.DataFrame({"eps_diluted": [1.0, 1.0, 1.0]}, index=[2021, 2022, 2023])
    prices = MagicMock()
    prices.get_current_price.return_value = 15.0
    prices.get_price_near.return_value = 15.0
    assert check_pe_ratio("TEST", table, prices) is None


def test_pe_ratio_none_when_no_price_available():
    table = pd.DataFrame({"eps_diluted": [1.0]}, index=[2023])
    prices = MagicMock()
    prices.get_current_price.return_value = None
    assert check_pe_ratio("TEST", table, prices) is None


def test_scan_red_flags_empty_table_returns_empty_list():
    assert scan_red_flags("TEST", pd.DataFrame()) == []


def test_scan_red_flags_real_ko_data_no_false_goodwill_alarm():
    path = FIXTURES_DIR / "KO.json"
    if not path.exists():
        pytest.skip(f"Fixture {path} does not exist. Run: python -m scripts.fetch_fixtures")
    with open(path, encoding="utf-8") as fh:
        facts = json.load(fh)
    table = build_annual_table(facts)
    flags = scan_red_flags("KO", table, price_provider=None)
    flag_names = [f["flag"] for f in flags]
    # el fix de materialidad debe evitar que el impairment de $6-14M de KO dispare la alerta
    assert "goodwill_impairment" not in flag_names

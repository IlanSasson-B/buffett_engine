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


def _eps(values, ends):
    return pd.DataFrame({"end": ends, "eps": values}, index=[int(e[:4]) for e in ends])


def _daily(close_by_date):
    index = pd.to_datetime(list(close_by_date))
    close = pd.Series(list(close_by_date.values()), index=index, dtype=float)
    return pd.DataFrame({"close": close, "raw_close": close, "adj_close": close})


ENDS = ["2021-06-30", "2022-06-30", "2023-06-30"]


def test_pe_ratio_flags_above_40():
    prices = MagicMock()
    prices.get_current_price.return_value = 50.0
    result = check_pe_ratio("TEST", _eps([1.0, 1.0, 1.0], ENDS), _daily(dict.fromkeys(ENDS, 20.0)), prices)
    assert result["flag"] == "pe_above_40"
    assert "3-year average P/E is 20.0" in result["detail"]


def test_pe_ratio_clean_when_reasonable():
    prices = MagicMock()
    prices.get_current_price.return_value = 15.0
    assert check_pe_ratio("TEST", _eps([1.0] * 3, ENDS), _daily(dict.fromkeys(ENDS, 15.0)), prices) is None


def test_pe_ratio_none_when_no_price_available():
    prices = MagicMock()
    prices.get_current_price.return_value = None
    assert check_pe_ratio("TEST", _eps([1.0], ENDS[:1]), _daily({ENDS[0]: 1.0}), prices) is None


def test_pe_history_uses_the_fiscal_close_not_december():
    # cierre en junio a 10; el 31 de diciembre vale 100: no debe usarse
    prices = MagicMock()
    prices.get_current_price.return_value = 16.0
    daily = _daily({"2023-06-30": 10.0, "2023-12-29": 100.0})
    result = check_pe_ratio("TEST", _eps([1.0], ["2023-06-30"]), daily, prices)
    assert result["flag"] == "pe_above_own_average"


def test_lookback_counts_fiscal_years_not_available_rows():
    table = pd.DataFrame(
        {"goodwill_impairment": [500.0, None, None, None, None], "net_income": [1000.0] * 5}, index=range(2019, 2024)
    )
    assert check_goodwill_impairment(table, lookback=3) is None  # el castigo fue en 2019


def test_split_adjusted_eps_uses_one_share_basis():
    from src.eps import split_adjusted_eps

    facts = {"facts": {"us-gaap": {"EarningsPerShareDiluted": {"units": {"USD/shares": [
        {"form": "10-K", "start": "2022-01-01", "end": "2022-12-31", "filed": "2023-02-01", "val": 4.5},
        {"form": "10-K", "start": "2023-01-01", "end": "2023-12-31", "filed": "2024-03-15", "val": 1.6},
    ]}}}}}
    index = pd.to_datetime(["2023-02-01", "2024-02-26", "2024-03-15"])
    daily = pd.DataFrame({"close": [50.0, 60.0, 61.0], "raw_close": [150.0, 60.0, 61.0]}, index=index)
    eps = split_adjusted_eps(facts, daily)
    assert eps["eps"].round(3).to_dict() == {2022: 1.5, 2023: 1.6}  # sube; no cae de 4.5 a 1.6


def test_checks_without_data_are_reported_as_not_run():
    table = pd.DataFrame({"net_income": [1.0], "eps_diluted": [1.0]}, index=[2023])
    result = scan_red_flags("TEST", table, price_provider=None)
    assert {c["check"] for c in result["not_run"]} == {"eps_no_clear_pattern", "pe_ratio"}


def test_price_errors_are_reported_not_swallowed():
    prices = MagicMock()
    prices.get_daily_history.side_effect = RuntimeError("network down")
    result = scan_red_flags("TEST", pd.DataFrame({"net_income": [1.0]}, index=[2023]), prices, {"facts": {}})
    assert all("network down" in c["reason"] for c in result["not_run"])


def test_scan_red_flags_empty_table_returns_empty_list():
    assert scan_red_flags("TEST", pd.DataFrame()) == {"flags": [], "not_run": []}


def test_scan_red_flags_real_ko_data_no_false_goodwill_alarm():
    path = FIXTURES_DIR / "KO.json"
    if not path.exists():
        pytest.skip(f"Fixture {path} does not exist. Run: python -m scripts.fetch_fixtures")
    with open(path, encoding="utf-8") as fh:
        facts = json.load(fh)
    table = build_annual_table(facts)
    flags = scan_red_flags("KO", table, price_provider=None)["flags"]
    flag_names = [f["flag"] for f in flags]
    # el fix de materialidad debe evitar que el impairment de $6-14M de KO dispare la alerta
    assert "goodwill_impairment" not in flag_names

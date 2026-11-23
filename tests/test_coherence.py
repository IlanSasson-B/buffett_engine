"""Reglas de signo y rango plausible, y chequeos de coherencia contable."""
from __future__ import annotations

import pandas as pd
import pytest

from src import metrics
from src.coherence import check_coherence, failures
from src.normalizer import build_annual_table
from src.scorer import score_company


def _obs(val, year=2023):
    return {"start": f"{year}-01-01", "end": f"{year}-12-31", "val": val, "fy": year, "fp": "FY", "form": "10-K", "filed": f"{year + 1}-02-15"}


def _instant(val, year=2023):
    return {"end": f"{year}-12-31", "val": val, "form": "10-K", "filed": f"{year + 1}-02-15"}


def _facts(**tags):
    return {"facts": {"us-gaap": {t: {"units": {"USD": obs}} for t, obs in tags.items()}}}


def _result(facts, check, fy=2023):
    c = check_coherence(facts)
    return c[(c["check"] == check) & (c["fiscal_year"] == fy)]["result"].item()


BALANCE, GROSS = "assets = liabilities + equity", "gross profit = revenue - cost"


# --- signo --------------------------------------------------------------------

def test_negative_interest_is_unknown_like_dis():
    table = build_annual_table(_facts(InterestExpense=[_obs(-1973)], OperatingIncomeLoss=[_obs(12863)]))
    assert pd.isna(table.loc[2023, "interest_expense"])
    assert table.attrs["rejected_sign"] == {"interest_expense": [2023]}
    assert metrics.METRIC_FUNCTIONS["interest_expense_pct_of_operating_income"](table.loc[2023]) is None


def test_negative_expense_is_not_replaced_by_another_tag():
    table = build_annual_table(_facts(InterestExpense=[_obs(-100)], InterestExpenseDebt=[_obs(90)]))
    assert pd.isna(table.loc[2023, "interest_expense"])


def test_negative_cost_does_not_produce_a_gross_profit():
    table = build_annual_table(_facts(Revenues=[_obs(100)], CostOfRevenue=[_obs(-40)]))
    assert "gross_profit" not in table.columns or pd.isna(table.loc[2023, "gross_profit"])


def test_a_tax_benefit_is_still_allowed():
    assert build_annual_table(_facts(IncomeTaxExpenseBenefit=[_obs(-122)])).loc[2023, "income_tax_expense"] == -122


# --- rango plausible ----------------------------------------------------------

@pytest.mark.parametrize("key,row", [
    ("total_debt_to_equity", {"total_liabilities": 37433, "stockholders_equity": -7995}),
    ("return_on_equity", {"net_income": -5, "stockholders_equity": -10}),
    ("long_term_debt_years_to_pay", {"long_term_debt": 100, "net_income": -5}),
    ("capex_pct_of_net_earnings", {"capex": 100, "net_income": -5}),
    ("gross_profit_margin", {"gross_profit": 120, "revenue": 100}),
    ("total_debt_to_equity", {"total_liabilities": 1000, "stockholders_equity": 1}),
])
def test_implausible_ratio_is_unknown(key, row):
    row = pd.Series(row, dtype=float)
    assert metrics.METRIC_FUNCTIONS[key](row) is None
    assert metrics.METRIC_FUNCTIONS[key].raw(row) is not None


def test_bad_but_plausible_ratios_keep_their_value():
    assert metrics.METRIC_FUNCTIONS["net_profit_margin"](pd.Series({"net_income": -30.0, "revenue": 100.0})) == -0.3
    assert metrics.METRIC_FUNCTIONS["return_on_equity"](pd.Series({"net_income": -30.0, "stockholders_equity": 100.0})) == -0.3


def test_negative_equity_is_not_rated_green():
    row = pd.Series({"total_liabilities": 37433.0, "stockholders_equity": -7995.0})
    assert score_company(row)["metrics"]["total_debt_to_equity"]["rating"] == "unknown"


# --- coherencia ---------------------------------------------------------------

def test_balance_ok_fail_and_not_independent():
    equity = [_instant(40)]
    assert _result(_facts(Assets=[_instant(100)], Liabilities=[_instant(60)], StockholdersEquity=equity), BALANCE) == "ok"
    assert _result(_facts(Assets=[_instant(100)], Liabilities=[_instant(50)], StockholdersEquity=equity), BALANCE) == "FAIL"
    assert _result(_facts(Assets=[_instant(100)], StockholdersEquity=equity), BALANCE) == "not independent"


def test_redeemable_interests_count_in_the_balance():
    facts = _facts(Assets=[_instant(100)], Liabilities=[_instant(50)], StockholdersEquity=[_instant(40)],
                   RedeemableNoncontrollingInterestEquityCarryingAmount=[_instant(10)])
    assert _result(facts, BALANCE) == "ok"


def test_gross_profit_check_marks_its_figures():
    facts = _facts(Revenues=[_obs(100)], CostOfRevenue=[_obs(60)], GrossProfit=[_obs(45)])
    bad = failures(check_coherence(facts), 2023)
    assert bad["figures"].tolist() == ["gross_profit;revenue;cost_of_revenue"]
    assert _result(_facts(Revenues=[_obs(100)], CostOfRevenue=[_obs(60)]), GROSS) == "not independent"


def test_extreme_jump_is_marked_with_the_tag_change():
    facts = _facts(Revenues=[_obs(100, 2022)], SalesRevenueNet=[_obs(250, 2023)])
    bad = failures(check_coherence(facts))
    assert len(bad) == 1 and "x2.50" in bad["detail"].item() and "Revenues to SalesRevenueNet" in bad["detail"].item()
    assert failures(check_coherence(_facts(Revenues=[_obs(100, 2022), _obs(190, 2023)]))).empty

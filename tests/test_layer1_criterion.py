"""Tests del criterio prerregistrado de la Capa 1."""
from __future__ import annotations

import pandas as pd
import pytest

from scripts.layer1_criterion import INPUTS, METRIC_INPUTS, classify, color_table, evaluate_criterion
from src.scorer import load_benchmarks

VALUES = {"revenue": 100.0, "gross_profit": 60.0, "sga_expense": 10.0, "research_and_development": 5.0, "depreciation_and_amortization": 3.0,
          "interest_expense": 1.0, "operating_income": 40.0, "net_income": 25.0, "long_term_debt": 10.0, "total_liabilities": 30.0,
          "stockholders_equity": 60.0, "total_assets": 90.0, "preferred_stock_value": 0.0, "capex": 5.0, "operating_cash_flow": 30.0}


def _frame(**engine):
    rows = []
    for field, v in VALUES.items():
        e = engine.get(field, v)
        status = "ENGINE MISSING" if e is None else ("MATCH" if e == v else "MISMATCH")
        rows.append({"ticker": "X", "fiscal_year": 2025, "field": field, "value_10k": v, "value_engine": e, "engine_tag": "t", "status": status, "url": "u"})
    return pd.DataFrame(rows)


def test_metric_inputs_cover_the_14_metrics():
    assert set(METRIC_INPUTS) == set(load_benchmarks())
    assert set(INPUTS) == set(VALUES)


def test_all_correct_meets_the_criterion():
    r = evaluate_criterion(_frame())
    assert r["met"] and r["rated_metrics"] == {"X FY2025": 14} and r["all_figures"]["wrong_rate"] == 0


def test_wrong_value_above_two_percent_fails():
    r = evaluate_criterion(_frame(sga_expense=11.0))
    assert not r["checks"]["wrong_rate_all_figures"] and r["checks"]["no_color_change"] and not r["met"]


def test_wrong_value_that_changes_a_color_is_listed():
    changes = evaluate_criterion(_frame(sga_expense=55.0))["color_changes"]
    assert [(c["metric"], c["engine"], c["document"]) for c in changes] == [("sga_pct_of_gross_profit", "red", "green")]


def test_missing_engine_value_is_no_data_not_a_change():
    r = evaluate_criterion(_frame(sga_expense=None))
    assert r["all_figures"]["no data"] == 1 and r["checks"]["no_color_change"] and r["all_figures"]["wrong_rate"] == 0


def test_engine_color_without_10k_input_is_a_change():
    df = _frame()
    df.loc[df["field"] == "interest_expense", "value_10k"] = None
    t = color_table(df)
    assert t[t["metric"] == "interest_expense_pct_of_operating_income"]["result"].item() == "CHANGE (no 10-K support)"


def test_fewer_than_ten_metrics_fails():
    r = evaluate_criterion(_frame(gross_profit=None, net_income=None))
    assert not r["checks"]["ten_metrics_in_every_company_year"]


def test_unread_counts_as_wrong_when_the_engine_has_a_value():
    assert classify("NOT READ", 1.0) == "wrong" and classify("NOT READ", float("nan")) == "no data"
    with pytest.raises(ValueError):
        classify("something new", 1.0)

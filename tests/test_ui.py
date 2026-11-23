"""Tests de src/ui.py y de lo que el reporte le entrega a la interfaz."""
from __future__ import annotations

import pytest

from src.report import metric_history, metric_thresholds
from src.red_flags import LABELS, flag_label
from src.scorer import load_benchmarks, score_metric
from src.ui import (
    EMOJI, dollar_ticks, format_change, group_summary, history_label, industry_text, is_older_engine, no_chart_text, plain, trend_chart, trend_rows,
)
from src.version import engine_version


def _metric(key="gross_profit_margin", history=None, trend=None, **kwargs):
    spec = load_benchmarks()[key]
    return {"key": key, "label": key, "history": history or {}, "trend": trend or {}, "rating": "green",
            "thresholds": metric_thresholds(key, spec, kwargs.get("peer"))}


@pytest.mark.parametrize("key, peer", [(k, p) for k in load_benchmarks() for p in (None, 0.2)])
def test_thresholds_shown_are_the_ones_the_scorer_applies(key, peer):
    spec = load_benchmarks()[key]
    if not spec.get("relative_to_industry"):
        peer = None
    limits = metric_thresholds(key, spec, peer)
    assert score_metric(key, limits["green"] + (1 if spec.get("special") == "binary_positive" else 0), spec, peer)[0] == "green"
    if limits["red"] is not None:
        worse = -1e-6 if limits["direction"] == "higher_is_better" else 1e-6
        assert score_metric(key, limits["red"] + worse, spec, peer)[0] == "red"


def test_threshold_text():
    benchmarks = load_benchmarks()
    assert metric_thresholds("gross_profit_margin", benchmarks["gross_profit_margin"])["text"] == "Green at or above 40%, red below 20%, yellow in between"
    assert "Green at or below 3 years, red above 4 years" in metric_thresholds("long_term_debt_years_to_pay", benchmarks["long_term_debt_years_to_pay"])["text"]
    relative = metric_thresholds("rnd_pct_of_gross_profit", benchmarks["rnd_pct_of_gross_profit"], 0.2)
    assert relative["green"] == 0.1 and relative["red"] == 0.2 and "peers" in relative["text"]


def _window(start, end, years, n=None):
    return {"start": start, "end": end, "absolute_change": end - start, "average": (start + end) / 2,
            "n_observations": n or 2, "start_year": years[0], "end_year": years[1]}


def test_trend_rows_direction_depends_on_the_metric():
    up = _metric(trend={"1Y": _window(0.40, 0.45, (2024, 2025))})
    debt = _metric("total_debt_to_equity", trend={"1Y": _window(0.40, 0.45, (2024, 2025))})
    assert trend_rows(up)[2]["Direction"] == "Better" and trend_rows(up)[2]["Change"] == "+5.0 points"
    assert trend_rows(debt)[2]["Direction"] == "Worse" and trend_rows(debt)[2]["Change"] == "+0.05x"
    assert trend_rows(up)[2]["Years"] == "2024–2025 (2 values)"


def test_trend_rows_with_one_value_show_no_change():
    row = trend_rows(_metric(trend={"1Y": _window(0.4, 0.4, (2025, 2025), n=1)}))[2]
    assert row["Years"] == "not enough data" and row["Change"] == "" and row["Direction"] == ""


def test_format_change():
    assert format_change("free_cash_flow", -1.2e9) == "-$1.20B" and format_change("free_cash_flow", 0) == "$0"
    assert format_change("long_term_debt_years_to_pay", 0.9) == "+0.9 years"


def test_chart_leaves_gaps_and_draws_both_thresholds():
    fig = trend_chart(_metric(history={"2022": 0.5, "2023": None, "2025": 0.6}))
    assert list(fig.data[0].x) == [2022, 2023, 2024, 2025] and list(fig.data[0].y) == [0.5, None, None, 0.6]
    assert fig.data[0].connectgaps is False
    assert sorted(shape.y0 for shape in fig.layout.shapes) == [0.20, 0.40]
    assert {a.text for a in fig.layout.annotations} == {"Green 40%", "Red 20%"}


def test_no_chart_without_values_or_all_zero():
    zero = _metric("preferred_stock_value", history={"2024": 0.0, "2025": 0.0})
    assert trend_chart(zero) is None and "Zero in every year" in no_chart_text(zero)
    assert trend_chart(_metric()) is None and "No yearly values" in no_chart_text(_metric())


def test_dollar_ticks_are_round():
    assert dollar_ticks(-1e9, 12.4e9) == [0, 5e9, 10e9]


def test_metric_history_uses_fiscal_years_and_keeps_gaps():
    import pandas as pd

    table = pd.DataFrame({"preferred_stock_value": [1.0, 2.0, float("nan"), 4.0]}, index=[2010, 2016, 2024, 2025])
    assert metric_history(table, "preferred_stock_value") == {"2016": 2.0, "2024": None, "2025": 4.0}


def test_older_engine_is_recognised():
    assert not is_older_engine(engine_version()) and is_older_engine(None) and is_older_engine("beta-00000000")
    row = {"ticker": "KO", "fiscal_year": 2025, "generated_at": "2026-11-03T00:14:29+00:00", "verdict": "green", "engine_version": None}
    assert history_label(row) == f"{EMOJI['green']} KO FY2025 · 2026-11-03 · older engine"


def test_text_helpers():
    assert plain("$1 to $2_x") == "\\$1 to \\$2\\_x"
    assert group_summary([{"rating": "green"}, {"rating": "unknown"}]) == "🟢 1 green · ⚪ 1 no data"
    assert flag_label("new_check") == "New check" and all("_" not in label for label in LABELS.values())


def test_no_percentile_with_few_peers():
    few = {"industry": {"n_peers": 1, "peer_tickers": ["TRU"], "percentile": 100.0}}
    many = {"industry": {"n_peers": 6, "peer_tickers": list("ABCDEF"), "percentile": 80.0}}
    assert "too few for a percentile" in industry_text(few, True) and "100" not in industry_text(few, True)
    assert "percentile 80 of 100 among 6 peers" in industry_text(many, True)
    assert "no comparable peers" in industry_text({"industry": None}, True) and industry_text({"industry": None}, False) is None

"""Tests de src/windows.py: series sintéticas con CAGR/pendiente conocidos,
más una validación de cordura sobre una métrica real (KO revenue, 10Y)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src import windows
from src.normalizer import build_annual_table

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def test_evaluate_window_basic_stats():
    series = pd.Series([100.0, 110.0, 120.0, 130.0], index=[2020, 2021, 2022, 2023])
    result = windows.evaluate_window(series, "test")
    assert result["start"] == 100.0
    assert result["end"] == 130.0
    assert result["absolute_change"] == pytest.approx(30.0)
    assert result["pct_change"] == pytest.approx(0.3)
    assert result["average"] == pytest.approx(115.0)
    assert result["periods_improved"] == 3
    assert result["periods_total"] == 3


def test_cagr_known_value():
    # 100 -> 200 en 3 años => CAGR = 2^(1/3) - 1 ≈ 25.99%
    series = pd.Series([100.0, 150.0, 175.0, 200.0], index=[2020, 2021, 2022, 2023])
    result = windows.evaluate_window(series, "test")
    assert result["cagr"] == pytest.approx(2 ** (1 / 3) - 1, abs=1e-6)


def test_cagr_none_for_negative_or_zero_base():
    series = pd.Series([-10.0, 5.0, 20.0], index=[2020, 2021, 2022])
    result = windows.evaluate_window(series, "test")
    assert result["cagr"] is None


def test_ols_slope_on_perfect_line():
    series = pd.Series([10.0, 20.0, 30.0, 40.0], index=[2020, 2021, 2022, 2023])
    result = windows.evaluate_window(series, "test")
    assert result["slope"] == pytest.approx(10.0)


def test_empty_series_returns_nones():
    series = pd.Series([], dtype=float)
    result = windows.evaluate_window(series, "test")
    assert result["n_observations"] == 0
    assert result["start"] is None
    assert result["cagr"] is None


def test_single_value_series_has_no_change():
    series = pd.Series([42.0], index=[2023])
    result = windows.evaluate_window(series, "test")
    assert result["start"] == 42.0
    assert result["end"] == 42.0
    assert result["absolute_change"] == 0.0
    assert result["cagr"] is None  # 0 años transcurridos


def test_ten_five_one_year_windows_use_correct_tail_length():
    series = pd.Series(range(1, 16), index=range(2009, 2024))  # 15 años, 1..15
    ten = windows.ten_year_window(series)
    five = windows.five_year_window(series)
    one = windows.one_year_window(series)
    assert ten["n_observations"] == 10
    assert five["n_observations"] == 5
    assert one["n_observations"] == 2
    assert ten["start"] == 6  # últimos 10 valores: 6..15
    assert five["start"] == 11  # últimos 5 valores: 11..15
    assert one["start"] == 14
    assert one["end"] == 15


def test_six_month_window_picks_closest_prior_quarter():
    index = pd.to_datetime(
        ["2023-03-31", "2023-06-30", "2023-09-30", "2023-12-31", "2024-03-31"]
    )
    series = pd.Series([100.0, 105.0, 110.0, 115.0, 120.0], index=index)
    result = windows.six_month_window(series)
    # el más reciente es 2024-03-31 (120); ~6 meses antes cae en 2023-09-30 (110)
    assert result["start"] == 110.0
    assert result["end"] == 120.0


def test_evaluate_all_windows_includes_6m_only_if_ttm_provided():
    annual = pd.Series(range(1, 12), index=range(2013, 2024))
    result_without_ttm = windows.evaluate_all_windows(annual)
    assert "6M" not in result_without_ttm

    ttm_index = pd.to_datetime(["2023-06-30", "2023-09-30", "2023-12-31", "2024-03-31"])
    ttm = pd.Series([10.0, 11.0, 12.0, 13.0], index=ttm_index)
    result_with_ttm = windows.evaluate_all_windows(annual, ttm)
    assert "6M" in result_with_ttm


def test_real_company_revenue_trend_is_sane():
    path = FIXTURES_DIR / "KO.json"
    if not path.exists():
        pytest.skip(f"Fixture {path} does not exist. Run: python -m scripts.fetch_fixtures")
    with open(path, encoding="utf-8") as fh:
        facts = json.load(fh)
    table = build_annual_table(facts)
    result = windows.ten_year_window(table["revenue"])
    # KO no duplica ni colapsa sus ventas en 10 años; CAGR de un negocio
    # maduro como este debería estar en un rango razonable, no extremo.
    assert result["cagr"] is not None
    assert -0.10 < result["cagr"] < 0.15

"""Tests de src/target_b.py con la fixture real de KO (filings) y precios
SINTÉTICOS conocidos, para verificar fechas de entrada, retornos, E/P y
terciles por cohorte sin depender de yfinance."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.target_b import (
    PE_FEATURE,
    add_last_known_pct,
    assign_cohort_terciles,
    build_company_entries,
    cohort_label,
    prepare_spec,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture(scope="module")
def ko_facts():
    path = FIXTURES_DIR / "KO.json"
    if not path.exists():
        pytest.skip("KO fixture missing. Run: python -m scripts.fetch_fixtures")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _prices(daily_growth: float, raw_multiplier: float = 1.0) -> pd.DataFrame:
    index = pd.bdate_range("2008-01-01", "2026-06-30")
    adj = pd.Series(100.0 * (1 + daily_growth) ** np.arange(len(index)), index=index)
    return pd.DataFrame({"adj_close": adj, "raw_close": adj * raw_multiplier})


def test_cohort_label():
    assert cohort_label(pd.Timestamp("2023-02-24"), "annual") == "2023"
    assert cohort_label(pd.Timestamp("2023-08-02"), "quarterly") == "2023Q3"


def test_entry_is_on_or_after_filed_plus_buffer(ko_facts):
    rows = build_company_entries("KO", ko_facts, _prices(0.0003), _prices(0.0002), "annual", horizons=(12,))
    assert rows
    for row in rows:
        assert row["entry_date"] >= pd.Timestamp(row["filed"]) + pd.Timedelta(days=3)
        assert row["entry_date"].dayofweek < 5
        assert row["exit_date"] >= row["entry_date"] + pd.DateOffset(months=12)


def test_excess_return_is_company_minus_benchmark(ko_facts):
    rows = build_company_entries("KO", ko_facts, _prices(0.0004), _prices(0.0001), "annual", horizons=(12,))
    for row in rows:
        assert row["excess_return"] == pytest.approx(row["company_return"] - row["benchmark_return"])
        assert row["excess_return"] > 0  # la empresa sintética crece más rápido


def test_windows_past_last_price_are_excluded(ko_facts):
    rows = build_company_entries("KO", ko_facts, _prices(0.0003), _prices(0.0002), "annual", horizons=(60,))
    last_price = pd.Timestamp("2026-06-30")
    assert all(row["exit_date"] <= last_price for row in rows)
    assert max(row["entry_date"] for row in rows) <= last_price - pd.DateOffset(months=60) + pd.Timedelta(days=15)


def test_earnings_yield_uses_raw_unsplit_price(ko_facts):
    adjusted = build_company_entries("KO", ko_facts, _prices(0.0, 1.0), _prices(0.0), "annual", horizons=(12,))
    raw_4x = build_company_entries("KO", ko_facts, _prices(0.0, 4.0), _prices(0.0), "annual", horizons=(12,))
    a, b = adjusted[-1][PE_FEATURE], raw_4x[-1][PE_FEATURE]
    assert a == pytest.approx(4 * b)  # E/P depende del precio negociado, no del ajustado


def test_features_are_as_of_entry(ko_facts):
    rows = build_company_entries("KO", ko_facts, _prices(0.0003), _prices(0.0002), "annual", horizons=(12,))
    for row in rows:
        assert row["fundamentals_fy"] <= pd.Timestamp(row["filed"]).year


def test_quarterly_cadence_has_more_entries(ko_facts):
    annual = build_company_entries("KO", ko_facts, _prices(0.0003), _prices(0.0002), "annual", horizons=(12,))
    quarterly = build_company_entries("KO", ko_facts, _prices(0.0003), _prices(0.0002), "quarterly", horizons=(12,))
    assert len(quarterly) > 3 * len(annual)


def _cohort_frame():
    rows = []
    for cohort, year in (("2015", 2015), ("2016", 2016)):
        for i in range(9):
            entry = pd.Timestamp(f"{year}-03-01")
            rows.append({"ticker": f"T{i}", "cohort": cohort, "entry_date": entry,
                         "exit_date": entry + pd.DateOffset(months=12), "excess_return": float(i)})
    return pd.DataFrame(rows)


def test_terciles_within_cohort():
    df = assign_cohort_terciles(_cohort_frame())
    for _, group in df.groupby("cohort"):
        assert (group["label"] == 1).sum() == 3
        assert (group["label"] == 0).sum() == 3
        assert group["label"].isna().sum() == 3
        top = group.loc[group["label"] == 1, "excess_return"].min()
        bottom = group.loc[group["label"] == 0, "excess_return"].max()
        assert top > bottom


def test_small_cohorts_are_dropped():
    frame = _cohort_frame()
    frame = frame[~((frame["cohort"] == "2016") & (frame["ticker"].isin(["T0", "T1"])))]
    df = assign_cohort_terciles(frame, min_cohort_size=9)
    assert set(df["cohort"]) == {"2015"}


def test_last_known_pct_only_uses_closed_cohorts():
    df = add_last_known_pct(assign_cohort_terciles(_cohort_frame()))
    first = df[df["cohort"] == "2015"]
    second = df[df["cohort"] == "2016"]
    assert first["last_known_pct"].isna().all()  # nada había cerrado aún
    # cohorte 2015 cierra 2016-03-01, justo en la entrada de 2016 → ya es conocida
    t8 = second[second["ticker"] == "T8"]["last_known_pct"].iloc[0]
    assert t8 == pytest.approx(1.0)


def test_prepare_spec_filters_horizon():
    frame = _cohort_frame()
    frame["horizon_months"] = 12
    other = frame.copy()
    other["horizon_months"] = 36
    spec = prepare_spec(pd.concat([frame, other]), 12)
    assert (spec["horizon_months"] == 12).all()
    assert {"label", "cohort_pct", "last_known_pct"}.issubset(spec.columns)

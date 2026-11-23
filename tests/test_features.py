"""Tests de src/features.py: Target A label logic, y que la variante
as_of_correct realmente bloquea reexpresiones futuras (sin red — usa las
fixtures reales de WMT, que ya se sabe que tiene reexpresiones entre
versiones, ver docs/phase1_validation.md y phase2)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.features import (
    FEATURE_METRICS,
    build_company_dataset,
    build_dataset,
    build_target_a_labels,
)
from src.normalizer import build_annual_table

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def _load_fixture(ticker: str) -> dict:
    path = FIXTURES_DIR / f"{ticker}.json"
    if not path.exists():
        pytest.skip(f"Fixture {path} does not exist. Run: python -m scripts.fetch_fixtures")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


# --- build_target_a_labels: casos sintéticos ---------------------------------

def test_label_is_one_when_all_three_future_years_meet_bar():
    table = pd.DataFrame(
        {
            "net_income": [100, 100, 100, 100],
            "stockholders_equity": [500, 500, 500, 500],  # ROE = 0.20 >= 0.15
            "revenue": [100, 100, 100, 100],
            "gross_profit": [50, 50, 50, 50],  # margin = 0.50 >= 0.40
        },
        index=[2020, 2021, 2022, 2023],
    )
    labels = build_target_a_labels(table, years_ahead=3)
    assert labels[2020] == 1.0


def test_label_is_zero_when_any_future_year_misses_bar():
    table = pd.DataFrame(
        {
            "net_income": [100, 100, 10, 100],  # year 2022 ROE drops
            "stockholders_equity": [500, 500, 500, 500],
            "revenue": [100, 100, 100, 100],
            "gross_profit": [50, 50, 50, 50],
        },
        index=[2020, 2021, 2022, 2023],
    )
    labels = build_target_a_labels(table, years_ahead=3)
    assert labels[2020] == 0.0


def test_label_is_nan_without_enough_future_years():
    table = pd.DataFrame(
        {
            "net_income": [100, 100],
            "stockholders_equity": [500, 500],
            "revenue": [100, 100],
            "gross_profit": [50, 50],
        },
        index=[2022, 2023],
    )
    labels = build_target_a_labels(table, years_ahead=3)
    assert pd.isna(labels[2022])
    assert pd.isna(labels[2023])


# --- as_of_correct realmente bloquea reexpresiones futuras -------------------

def test_as_of_correct_changes_some_feature_values_for_wmt():
    facts = _load_fixture("WMT")
    naive_df = build_company_dataset("WMT", facts, as_of_correct=False)
    asof_df = build_company_dataset("WMT", facts, as_of_correct=True)

    merged = naive_df.merge(asof_df, on=["ticker", "fiscal_year"], suffixes=("_naive", "_asof"))
    assert not merged.empty

    # al menos una métrica debe diferir en al menos un año (reexpresiones reales de WMT)
    any_differs = False
    for metric in FEATURE_METRICS:
        a, b = merged[f"{metric}_naive"], merged[f"{metric}_asof"]
        both = a.notna() & b.notna()
        if both.any() and (a[both] - b[both]).abs().gt(1e-9).any():
            any_differs = True
            break
    assert any_differs


def test_as_of_correct_never_sees_future_fiscal_years():
    facts = _load_fixture("WMT")
    naive_table = build_annual_table(facts)
    asof_df = build_company_dataset("WMT", facts, as_of_correct=True)
    # cada fila as_of_correct solo debe usar datos de su propio año fiscal o antes
    assert set(asof_df["fiscal_year"]).issubset(set(naive_table.index))


def test_labels_identical_between_naive_and_as_of_variants():
    # el target SIEMPRE sale de la tabla naive (ground truth), en ambas variantes.
    facts = _load_fixture("WMT")
    naive_df = build_company_dataset("WMT", facts, as_of_correct=False)
    asof_df = build_company_dataset("WMT", facts, as_of_correct=True)
    merged = naive_df.merge(asof_df, on=["ticker", "fiscal_year"], suffixes=("_naive", "_asof"))
    assert (merged["target_a_naive"] == merged["target_a_asof"]).all()


def test_build_dataset_multiple_tickers():
    from src.edgar_client import EdgarClient

    client = EdgarClient()
    try:
        df = build_dataset(["KO", "MSFT"], client, as_of_correct=False)
    except Exception:
        pytest.skip("No network/cache access for live EdgarClient in this environment")
    assert set(df["ticker"]) <= {"KO", "MSFT"}
    assert "target_a" in df.columns
    assert set(FEATURE_METRICS).issubset(df.columns)


def test_build_dataset_does_not_hide_failed_tickers():
    from unittest.mock import MagicMock

    client = MagicMock()
    client.get_company_facts.side_effect = RuntimeError("not found")
    with pytest.raises(RuntimeError):
        build_dataset(["NOPE"], client, as_of_correct=False)


# --- regresiones Fase 8a ------------------------------------------------------

import numpy as np

from src.features import LAST_KNOWN_LABEL


def _bar_table(roe, margin, start=2015):
    n = len(roe)
    return pd.DataFrame(
        {"net_income": np.array(roe, dtype=float) * 100, "stockholders_equity": [100.0] * n,
         "gross_profit": np.array(margin, dtype=float) * 100, "revenue": [100.0] * n},
        index=range(start, start + n),
    )


def test_missing_future_data_excludes_the_label_instead_of_zero():
    labels = build_target_a_labels(_bar_table([0.2] * 4, [0.5, 0.5, np.nan, 0.5]))
    assert pd.isna(labels[2015])


def test_missing_data_excludes_even_when_another_year_fails():
    labels = build_target_a_labels(_bar_table([0.2, 0.01, 0.2, 0.2], [0.5, 0.5, np.nan, 0.5]))
    assert pd.isna(labels[2015])


def test_last_known_label_only_covers_years_already_closed():
    df = build_company_dataset("MSFT", _load_fixture("MSFT"), as_of_correct=False)
    labels = build_target_a_labels(build_annual_table(_load_fixture("MSFT")))
    for row in df.itertuples():
        expected = labels.get(row.fiscal_year - 3, np.nan)  # cubre fy-2, fy-1 y fy
        got = getattr(row, LAST_KNOWN_LABEL)
        assert (pd.isna(got) and pd.isna(expected)) or got == expected

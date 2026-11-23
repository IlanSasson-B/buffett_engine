"""Tests de src/ml/cv.py: walk-forward con purga/embargo, group-k-fold,
holdout final — con datasets sintéticos (deterministas, sin red)."""
from __future__ import annotations

import pandas as pd
import pytest

from src.ml.cv import final_holdout_split, group_kfold_splits, walk_forward_splits


def _synthetic_dataset(n_tickers: int = 4, years: range = range(2010, 2024)) -> pd.DataFrame:
    rows = []
    for t in range(n_tickers):
        for y in years:
            rows.append({"ticker": f"T{t}", "fiscal_year": y, "x": y + t, "target_a": (y + t) % 2})
    return pd.DataFrame(rows)


def test_walk_forward_train_always_strictly_before_test():
    dataset = _synthetic_dataset()
    folds = walk_forward_splits(dataset, min_train_years=5, label_horizon=3, embargo_years=1)
    assert len(folds) > 0
    for fold in folds:
        train_years = set(dataset.loc[fold.train_index, "fiscal_year"])
        test_years = set(dataset.loc[fold.test_index, "fiscal_year"])
        assert max(train_years) < min(test_years)


def test_walk_forward_purges_label_horizon_overlap():
    dataset = _synthetic_dataset()
    folds = walk_forward_splits(dataset, min_train_years=5, label_horizon=3, embargo_years=1)
    for fold in folds:
        test_year = dataset.loc[fold.test_index, "fiscal_year"].iloc[0]
        train_years = dataset.loc[fold.train_index, "fiscal_year"]
        # ningún train year debe estar a menos de (label_horizon + embargo) del test year
        assert (test_year - train_years >= 3 + 1).all()


def test_walk_forward_no_train_test_overlap():
    dataset = _synthetic_dataset()
    folds = walk_forward_splits(dataset, min_train_years=5)
    for fold in folds:
        assert set(fold.train_index).isdisjoint(set(fold.test_index))


def test_walk_forward_empty_for_too_few_years():
    dataset = _synthetic_dataset(years=range(2020, 2023))
    folds = walk_forward_splits(dataset, min_train_years=5)
    assert folds == []


def test_group_kfold_no_company_in_both_train_and_test():
    dataset = _synthetic_dataset(n_tickers=10)
    folds = group_kfold_splits(dataset, n_splits=5)
    assert len(folds) == 5
    for fold in folds:
        train_tickers = set(dataset.loc[fold.train_index, "ticker"])
        test_tickers = set(dataset.loc[fold.test_index, "ticker"])
        assert train_tickers.isdisjoint(test_tickers)


def test_group_kfold_covers_all_rows_across_folds():
    dataset = _synthetic_dataset(n_tickers=10)
    folds = group_kfold_splits(dataset, n_splits=5)
    all_test_indices = set()
    for fold in folds:
        all_test_indices.update(fold.test_index)
    assert all_test_indices == set(dataset.index)


def test_group_kfold_caps_splits_to_available_groups():
    dataset = _synthetic_dataset(n_tickers=3)
    folds = group_kfold_splits(dataset, n_splits=10)
    assert len(folds) == 3  # no puede haber más folds que grupos (empresas)


def test_group_kfold_empty_for_single_group():
    dataset = _synthetic_dataset(n_tickers=1)
    folds = group_kfold_splits(dataset, n_splits=5)
    assert folds == []


def test_final_holdout_split_separates_last_n_years():
    dataset = _synthetic_dataset(years=range(2010, 2024))  # 2010..2023
    train, holdout = final_holdout_split(dataset, holdout_years=2)
    assert set(holdout["fiscal_year"]) == {2022, 2023}
    # purga: 3 años de etiqueta + 1 de embargo antes de 2022
    assert max(train["fiscal_year"]) == 2018


def test_final_holdout_split_falls_back_when_too_few_years():
    dataset = _synthetic_dataset(years=range(2022, 2024))  # only 2 years
    train, holdout = final_holdout_split(dataset, holdout_years=5)
    assert holdout.empty
    assert len(train) == len(dataset)


# --- date-based purged walk-forward (Target B, overlapping windows) ----------

from src.ml.cv import final_holdout_split_by_date, walk_forward_splits_by_date


def _dated_dataset(horizon_months: int = 12, years=range(2010, 2022)) -> pd.DataFrame:
    rows = []
    for t in range(3):
        for y in years:
            entry = pd.Timestamp(f"{y}-03-01")
            rows.append({"ticker": f"T{t}", "entry_year": y, "entry_date": entry,
                         "exit_date": entry + pd.DateOffset(months=horizon_months)})
    return pd.DataFrame(rows)


def test_date_walk_forward_train_windows_close_before_test_plus_embargo():
    dataset = _dated_dataset(horizon_months=36)
    folds = walk_forward_splits_by_date(dataset, min_train_periods=3, embargo_days=365)
    assert folds
    for fold in folds:
        first_test_entry = dataset.loc[fold.test_index, "entry_date"].min()
        train_exits = dataset.loc[fold.train_index, "exit_date"]
        assert (train_exits + pd.Timedelta(days=365) < first_test_entry).all()


def test_date_walk_forward_longer_horizon_purges_more():
    short = walk_forward_splits_by_date(_dated_dataset(12), min_train_periods=1)
    long = walk_forward_splits_by_date(_dated_dataset(60), min_train_periods=1)
    short_2020 = next(f for f in short if f.name == "walk_forward_2020")
    long_2020 = next(f for f in long if f.name == "walk_forward_2020")
    assert len(long_2020.train_index) < len(short_2020.train_index)


def test_date_walk_forward_requires_min_train_periods():
    folds = walk_forward_splits_by_date(_dated_dataset(60, years=range(2010, 2016)), min_train_periods=3)
    assert folds == []


def test_date_holdout_purges_train_pool():
    dataset = _dated_dataset(horizon_months=36)
    train_pool, holdout = final_holdout_split_by_date(dataset, holdout_periods=2, embargo_days=365)
    assert set(holdout["entry_year"]) == {2020, 2021}
    first_holdout_entry = holdout["entry_date"].min()
    assert (train_pool["exit_date"] + pd.Timedelta(days=365) < first_holdout_entry).all()
    # 2016-03-01 + 36m = 2019-03-01; + 365d = 2020-02-29 < 2020-03-01 → se queda.
    # 2017-03-01 + 36m + 365d = 2021-03-01 → se purga.
    assert train_pool["entry_year"].max() == 2016

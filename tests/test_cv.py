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
    assert max(train["fiscal_year"]) < min(holdout["fiscal_year"])


def test_final_holdout_split_falls_back_when_too_few_years():
    dataset = _synthetic_dataset(years=range(2022, 2024))  # only 2 years
    train, holdout = final_holdout_split(dataset, holdout_years=5)
    assert holdout.empty
    assert len(train) == len(dataset)

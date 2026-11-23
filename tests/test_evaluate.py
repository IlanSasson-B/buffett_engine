"""Tests de src/ml/evaluate.py: métricas por fold, y la regla de aceptación
(brief §6.3/§8: el modelo entra solo si supera los 3 baselines en la mayoría
de los folds)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.ml.cv import walk_forward_splits
from src.ml.evaluate import (
    compute_metrics,
    precision_at_top_decile,
    run_cv_evaluation,
    summarize_acceptance,
)


def test_precision_at_top_decile_perfect_ranking():
    y_true = np.array([0] * 9 + [1])
    y_pred = np.array([0.1] * 9 + [0.9])
    assert precision_at_top_decile(y_true, y_pred) == 1.0


def test_precision_at_top_decile_worst_ranking():
    y_true = np.array([1] + [0] * 9)
    y_pred = np.array([0.1] + [0.9] * 9)
    assert precision_at_top_decile(y_true, y_pred) == 0.0


def test_precision_at_top_decile_at_least_one_sample():
    # con pocas filas, top 10% redondea a al menos 1
    y_true = np.array([1, 0, 0])
    y_pred = np.array([0.9, 0.1, 0.2])
    result = precision_at_top_decile(y_true, y_pred)
    assert result == 1.0


def test_compute_metrics_perfect_predictions():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0.01, 0.01, 0.99, 0.99])
    result = compute_metrics(y_true, y_pred)
    assert result["auc"] == 1.0
    assert result["log_loss"] < 0.1
    assert result["brier"] < 0.01


def test_compute_metrics_single_class_fold_has_no_auc():
    y_true = np.array([1, 1, 1])
    y_pred = np.array([0.6, 0.7, 0.8])
    result = compute_metrics(y_true, y_pred)
    assert result["auc"] is None
    assert result["log_loss"] is not None
    assert result["brier"] is not None


def _synthetic_dataset(n_tickers: int = 6, years: range = range(2010, 2024)) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for t in range(n_tickers):
        for y in years:
            margin = rng.uniform(0.1, 0.8)
            rows.append(
                {
                    "ticker": f"T{t}",
                    "fiscal_year": y,
                    "gross_profit_margin": margin,
                    "net_profit_margin": rng.uniform(-0.1, 0.4),
                    "return_on_equity": rng.uniform(-0.2, 0.6),
                    "target_a": float(margin > 0.4),
                    "last_known_label": float(rng.integers(0, 2)),
                }
            )
    return pd.DataFrame(rows)


def test_run_cv_evaluation_produces_rows_for_every_model():
    dataset = _synthetic_dataset()
    folds = walk_forward_splits(dataset, min_train_years=5, label_horizon=0, embargo_years=0)
    results, oof = run_cv_evaluation(
        dataset,
        ["gross_profit_margin", "net_profit_margin", "return_on_equity"],
        folds,
        use_optuna=False,
    )
    assert not results.empty
    assert len(oof) == sum(len(f.test_index) for f in folds)
    expected_models = {
        "baseline_buffett_score",
        "baseline_last_known_label",
        "baseline_random",
        "logistic_regression",
        "lightgbm",
    }
    assert expected_models.issubset(set(results["model"]))


def _results(values: dict[str, list]) -> pd.DataFrame:
    return pd.DataFrame(
        [{"fold": f"f{i}", "model": m, "auc": v, "log_loss": 1 - (v or 0)} for m, vs in values.items() for i, v in enumerate(vs)]
    )


BASE = {"baseline_random": [0.5, 0.5, 0.5], "baseline_buffett_score": [0.6, 0.6, 0.6]}


def test_acceptance_compares_auc_fold_by_fold():
    summary = summarize_acceptance(_results({**BASE, "baseline_last_known_label": [0.7, 0.7, 0.7], "lightgbm": [0.8, 0.8, 0.6]}))
    assert summary["metric"] == "auc"
    assert summary["comparisons"]["baseline_last_known_label"] == {"wins": 2, "ties": 0, "folds": 3, "majority": True}
    assert summary["accepted"] is True


def test_acceptance_fails_if_any_single_baseline_wins():
    summary = summarize_acceptance(_results({**BASE, "baseline_last_known_label": [0.9, 0.9, 0.9], "lightgbm": [0.8, 0.8, 0.8]}))
    assert summary["comparisons"]["baseline_random"]["majority"] is True
    assert summary["accepted"] is False


def test_ties_and_undefined_folds_do_not_count_as_wins():
    summary = summarize_acceptance(_results({**BASE, "baseline_last_known_label": [0.8, 0.8, None], "lightgbm": [0.8, 0.9, 0.9]}))
    assert summary["comparisons"]["baseline_last_known_label"] == {"wins": 1, "ties": 1, "folds": 2, "majority": False}


def test_missing_baseline_is_not_accepted():
    assert summarize_acceptance(_results({"lightgbm": [0.9]}))["accepted"] is False


def test_inner_tuning_folds_are_time_ordered_and_random_baseline_varies(monkeypatch):
    from src.ml import train as train_module

    dataset = _synthetic_dataset(years=range(2005, 2024))
    captured = []

    def fake_search(X, y, inner, n_trials):
        years = dataset["fiscal_year"]
        for fold in inner:
            assert set(fold.train_index) | set(fold.test_index) <= set(X.index)
            assert years.loc[fold.train_index].max() + 3 < years.loc[fold.test_index].min()
        captured.append(len(inner))
        return train_module._lightgbm_params(None)

    monkeypatch.setattr(train_module, "optuna_search_lightgbm", fake_search)
    folds = walk_forward_splits(dataset, min_train_years=10)
    _, oof = run_cv_evaluation(dataset, ["gross_profit_margin", "return_on_equity"], folds, use_optuna=True, n_trials=1)
    assert max(captured) > 0
    draws = [tuple(g["baseline_random"]) for _, g in oof.groupby("fold")]
    assert len(set(draws)) == len(draws)

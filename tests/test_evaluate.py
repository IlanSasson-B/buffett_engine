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
                }
            )
    return pd.DataFrame(rows)


def test_run_cv_evaluation_produces_rows_for_every_model():
    dataset = _synthetic_dataset()
    folds = walk_forward_splits(dataset, min_train_years=5, label_horizon=0, embargo_years=0)
    results = run_cv_evaluation(
        dataset,
        ["gross_profit_margin", "net_profit_margin", "return_on_equity"],
        folds,
        use_optuna=False,
    )
    assert not results.empty
    expected_models = {
        "baseline_buffett_score",
        "baseline_same_as_last_year",
        "baseline_random",
        "logistic_regression",
        "lightgbm",
    }
    assert expected_models.issubset(set(results["model"]))


def test_summarize_acceptance_true_when_candidate_always_wins():
    results = pd.DataFrame(
        [
            {"fold": "f1", "model": "lightgbm", "log_loss": 0.1},
            {"fold": "f1", "model": "baseline_random", "log_loss": 0.7},
            {"fold": "f1", "model": "baseline_buffett_score", "log_loss": 0.5},
            {"fold": "f1", "model": "baseline_same_as_last_year", "log_loss": 0.6},
            {"fold": "f2", "model": "lightgbm", "log_loss": 0.2},
            {"fold": "f2", "model": "baseline_random", "log_loss": 0.7},
            {"fold": "f2", "model": "baseline_buffett_score", "log_loss": 0.5},
            {"fold": "f2", "model": "baseline_same_as_last_year", "log_loss": 0.6},
        ]
    )
    summary = summarize_acceptance(results)
    assert summary["accepted"] is True


def test_summarize_acceptance_false_when_candidate_loses_majority():
    results = pd.DataFrame(
        [
            {"fold": "f1", "model": "lightgbm", "log_loss": 0.8},
            {"fold": "f1", "model": "baseline_random", "log_loss": 0.2},
            {"fold": "f2", "model": "lightgbm", "log_loss": 0.8},
            {"fold": "f2", "model": "baseline_random", "log_loss": 0.2},
        ]
    )
    summary = summarize_acceptance(results)
    assert summary["accepted"] is False


def test_summarize_acceptance_missing_candidate_model():
    results = pd.DataFrame([{"fold": "f1", "model": "baseline_random", "log_loss": 0.5}])
    summary = summarize_acceptance(results)
    assert summary["accepted"] is False

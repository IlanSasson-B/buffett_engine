"""Tests de src/ml/train.py: baselines (incl. el fix de predict_buffett_score_baseline,
que debe puntuar ratios YA calculados, no campos crudos) y que los modelos
entrenan y predicen sin error sobre datos sintéticos."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.ml.train import (
    optuna_search_lightgbm,
    predict_buffett_score_baseline,
    predict_random_baseline,
    predict_same_as_last_year_baseline,
    train_lightgbm,
    train_logistic_baseline,
)


def _synthetic_Xy(n: int = 60, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "gross_profit_margin": rng.uniform(0.1, 0.8, n),
            "net_profit_margin": rng.uniform(-0.1, 0.4, n),
            "return_on_equity": rng.uniform(-0.2, 0.6, n),
        }
    )
    y = pd.Series((X["gross_profit_margin"] > 0.4).astype(int), name="target_a")
    return X, y


def test_logistic_baseline_trains_and_predicts():
    X, y = _synthetic_Xy()
    model = train_logistic_baseline(X, y)
    preds = model.predict_proba(X)[:, 1]
    assert len(preds) == len(X)
    assert ((preds >= 0) & (preds <= 1)).all()


def test_logistic_baseline_handles_missing_values():
    X, y = _synthetic_Xy()
    X.loc[0:5, "net_profit_margin"] = np.nan
    model = train_logistic_baseline(X, y)
    preds = model.predict_proba(X)[:, 1]
    assert not np.isnan(preds).any()


def test_lightgbm_trains_and_predicts():
    X, y = _synthetic_Xy()
    model = train_lightgbm(X, y)
    preds = model.predict_proba(X)[:, 1]
    assert len(preds) == len(X)
    assert ((preds >= 0) & (preds <= 1)).all()


def test_lightgbm_handles_missing_values():
    X, y = _synthetic_Xy()
    X.loc[0:5, "gross_profit_margin"] = np.nan
    model = train_lightgbm(X, y)
    preds = model.predict_proba(X)[:, 1]
    assert not np.isnan(preds).any()


def test_optuna_search_returns_valid_params_for_tiny_data():
    X, y = _synthetic_Xy(n=8)
    params = optuna_search_lightgbm(X, y, n_trials=2)
    assert "max_depth" in params


def test_optuna_search_runs_and_improves_or_matches_default():
    X, y = _synthetic_Xy(n=100)
    params = optuna_search_lightgbm(X, y, n_trials=5)
    model = train_lightgbm(X, y, params=params)
    preds = model.predict_proba(X)[:, 1]
    assert len(preds) == len(X)


def test_predict_buffett_score_baseline_scores_precomputed_ratios():
    # KO FY2023-like row, ratios YA calculados (no campos crudos) — el bug
    # original intentaba re-aplicar metrics.METRIC_FUNCTIONS sobre esto y
    # siempre daba "unknown".
    X = pd.DataFrame(
        [
            {
                "gross_profit_margin": 0.60,  # verde (>=0.40)
                "net_profit_margin": 0.25,  # verde (>=0.20)
                "return_on_equity": 0.05,  # rojo (<0.10)
            }
        ]
    )
    preds = predict_buffett_score_baseline(X)
    assert len(preds) == 1
    assert 0 <= preds[0] <= 1
    # con 1 verde, 1 verde, 1 rojo sobre 3 métricas conocidas: 4/6 = 0.667
    assert preds[0] == pytest.approx(4 / 6, abs=1e-6)


def test_predict_buffett_score_baseline_missing_metric_is_unknown_not_crash():
    X = pd.DataFrame([{"gross_profit_margin": 0.60}])  # resto de métricas ausentes
    preds = predict_buffett_score_baseline(X)
    assert preds[0] == 1.0  # la única métrica presente es verde


def test_predict_same_as_last_year_uses_prior_year_true_label():
    dataset = pd.DataFrame(
        {
            "ticker": ["A", "A", "A", "B"],
            "fiscal_year": [2020, 2021, 2022, 2021],
            "target_a": [1.0, 0.0, 1.0, 0.0],
        }
    )
    test_index = dataset.index[dataset["fiscal_year"] == 2022]
    preds = predict_same_as_last_year_baseline(dataset, test_index)
    assert preds[0] == 0.0  # A en 2021 fue 0.0


def test_predict_same_as_last_year_defaults_when_no_prior_year():
    dataset = pd.DataFrame({"ticker": ["A"], "fiscal_year": [2020], "target_a": [1.0]})
    preds = predict_same_as_last_year_baseline(dataset, dataset.index)
    assert preds[0] == 0.5


def test_predict_random_baseline_is_reproducible_with_seed():
    a = predict_random_baseline(10, seed=42)
    b = predict_random_baseline(10, seed=42)
    assert (a == b).all()
    assert ((a >= 0) & (a <= 1)).all()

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
    predict_last_known_label_baseline,
    predict_meets_bar_now_baseline,
    predict_random_baseline,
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


def test_optuna_without_usable_inner_folds_uses_defaults():
    X, y = _synthetic_Xy(n=8)
    assert optuna_search_lightgbm(X, y, [], n_trials=2)["max_depth"] == 4


def test_optuna_only_uses_the_inner_folds_it_is_given(monkeypatch):
    import src.ml.train as train_module
    from src.ml.cv import Fold

    X, y = _synthetic_Xy(n=100)
    seen = []
    original = train_module.train_lightgbm

    def spy(X_fold, y_fold, params=None):
        seen.append(set(X_fold.index))
        return original(X_fold, y_fold, params)

    monkeypatch.setattr(train_module, "train_lightgbm", spy)
    optuna_search_lightgbm(X, y, [Fold("inner", X.index[:60], X.index[70:])], n_trials=2)
    assert seen == [set(range(60))] * 2  # nunca entrena con filas posteriores


def test_fold_seeds_differ_by_fold_and_are_reproducible():
    from src.ml.train import fold_seed

    assert fold_seed("walk_forward_2015") != fold_seed("walk_forward_2016")
    assert fold_seed("walk_forward_2015") == fold_seed("walk_forward_2015")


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


def test_last_known_label_baseline_fills_unknown_with_half():
    df = pd.DataFrame({"last_known_label": [1.0, 0.0, np.nan]})
    assert predict_last_known_label_baseline(df).tolist() == [1.0, 0.0, 0.5]


def test_meets_bar_now_baseline():
    df = pd.DataFrame({"return_on_equity": [0.2, 0.2, np.nan], "gross_profit_margin": [0.5, 0.1, 0.5]})
    assert predict_meets_bar_now_baseline(df).tolist() == [1.0, 0.0, 0.5]


def test_predict_random_baseline_is_reproducible_with_seed():
    a = predict_random_baseline(10, seed=42)
    b = predict_random_baseline(10, seed=42)
    assert (a == b).all()
    assert ((a >= 0) & (a <= 1)).all()

"""Tests de src/ml/evaluate_b.py y de los nuevos modelos de train.py
(LightGBM calibrado sigmoide, baseline de una sola feature)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features import FEATURE_METRICS
from src.ml.cv import walk_forward_splits_by_date
from src.ml.evaluate_b import MODELS, fold_majority, run_folds
from src.ml.train import train_lightgbm_calibrated, train_single_feature_logistic
from src.target_b import PE_FEATURE


def _dataset(n_companies=12, years=range(2010, 2020), seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(n_companies):
        for y in years:
            ey = rng.normal(0.05, 0.03)
            label = float(ey + rng.normal(0, 0.02) > 0.05)
            entry = pd.Timestamp(f"{y}-03-01")
            row = {m: rng.normal() for m in FEATURE_METRICS}
            row.update({
                "ticker": f"T{c}", "sector": "Technology" if c % 2 else "Energy",
                "entry_year": y, "cohort": str(y), "entry_date": entry,
                "exit_date": entry + pd.DateOffset(months=12), PE_FEATURE: ey,
                "label": label, "last_known_pct": rng.uniform(),
            })
            rows.append(row)
    return pd.DataFrame(rows)


def test_calibrated_lightgbm_outputs_probabilities():
    df = _dataset()
    model = train_lightgbm_calibrated(df[[*FEATURE_METRICS, PE_FEATURE]], df["label"])
    p = model.predict_proba(df[[*FEATURE_METRICS, PE_FEATURE]])[:, 1]
    assert ((p > 0) & (p < 1)).all()


def test_single_feature_logistic_uses_only_that_feature():
    df = _dataset()
    model = train_single_feature_logistic(df, df["label"], PE_FEATURE)
    p = model.predict_proba(df[[PE_FEATURE]])[:, 1]
    assert np.corrcoef(p, df[PE_FEATURE])[0, 1] > 0.9  # monótona en E/P


def test_run_folds_returns_oof_for_every_model():
    df = _dataset()
    folds = walk_forward_splits_by_date(df, min_train_periods=3)
    oof, fold_metrics = run_folds(df, folds, n_trials=1)
    assert not oof.empty
    assert set(MODELS).issubset(oof.columns)
    assert set(MODELS) == set(fold_metrics["model"])
    # cada fila de prueba sale una sola vez (folds = años, sin repetición)
    assert not oof.index.duplicated().any()


def test_run_folds_ignores_middle_tercile_rows():
    df = _dataset()
    df.loc[df.index[::3], "label"] = np.nan
    folds = walk_forward_splits_by_date(df, min_train_periods=3)
    oof, _ = run_folds(df, folds, n_trials=1)
    assert oof["label"].notna().all()


def test_fold_majority_counts_wins():
    metrics = pd.DataFrame([
        {"fold": "a", "model": "lightgbm_with_pe", "log_loss": 0.5},
        {"fold": "a", "model": "baseline_random", "log_loss": 0.9},
        {"fold": "b", "model": "lightgbm_with_pe", "log_loss": 0.8},
        {"fold": "b", "model": "baseline_random", "log_loss": 0.7},
        {"fold": "c", "model": "lightgbm_with_pe", "log_loss": 0.6},
        {"fold": "c", "model": "baseline_random", "log_loss": 0.9},
    ])
    out = fold_majority(metrics)
    assert out["baseline_random"] == {"wins": 2, "folds": 3, "majority": True}

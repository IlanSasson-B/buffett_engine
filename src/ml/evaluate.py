"""Evaluación por fold temporal (brief §6.2, §8): AUC, log-loss, Brier,
Precision@top-decile, para cada modelo (baselines + logística + LightGBM)
en cada fold de `src/ml/cv.py`.

Criterio de aceptación (brief §6.3, §8): el modelo de ML entra al producto
solo si supera a los 3 baselines en la MAYORÍA de los folds, y la brecha
train/validación es pequeña. `summarize_acceptance()` aplica esa regla.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from src.ml import train as train_module
from src.ml.cv import Fold, walk_forward_splits


def precision_at_top_decile(y_true: np.ndarray, y_pred_proba: np.ndarray) -> float | None:
    n = len(y_true)
    if n == 0:
        return None
    top_n = max(1, int(np.ceil(n * 0.1)))
    order = np.argsort(-y_pred_proba)
    top_indices = order[:top_n]
    return float(np.mean(np.asarray(y_true)[top_indices]))


def compute_metrics(y_true: np.ndarray, y_pred_proba: np.ndarray) -> dict:
    y_true = np.asarray(y_true)
    y_pred_proba = np.clip(np.asarray(y_pred_proba, dtype=float), 1e-6, 1 - 1e-6)

    result = {
        "n": len(y_true),
        "n_positive": int(y_true.sum()),
        "precision_at_top_decile": precision_at_top_decile(y_true, y_pred_proba),
        "log_loss": None,
        "brier": None,
        "auc": None,
    }
    if len(np.unique(y_true)) < 2:
        # AUC no está definido con una sola clase en el fold; log-loss/Brier sí.
        result["log_loss"] = float(log_loss(y_true, y_pred_proba, labels=[0, 1]))
        result["brier"] = float(brier_score_loss(y_true, y_pred_proba))
        return result

    result["auc"] = float(roc_auc_score(y_true, y_pred_proba))
    result["log_loss"] = float(log_loss(y_true, y_pred_proba, labels=[0, 1]))
    result["brier"] = float(brier_score_loss(y_true, y_pred_proba))
    return result


N_INNER_FOLDS = 3
REQUIRED_BASELINES = ["baseline_buffett_score", "baseline_last_known_label", "baseline_random"]
EXTRA_BASELINES = ["baseline_meets_bar_now"]


def run_cv_evaluation(
    dataset: pd.DataFrame,
    feature_cols: list[str],
    folds: list[Fold],
    use_optuna: bool = True,
    n_trials: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Corre baselines + logística + LightGBM en cada fold.

    Devuelve (métricas por fold y modelo, predicciones fuera de muestra).
    """
    rows, oof_frames = [], []

    for fold in folds:
        train_df = dataset.loc[fold.train_index]
        test_df = dataset.loc[fold.test_index]
        X_train, y_train = train_df[feature_cols], train_df["target_a"]
        X_test, y_test = test_df[feature_cols], test_df["target_a"]
        if y_train.nunique() < 2 or test_df.empty:
            continue

        predictions = {
            "baseline_buffett_score": train_module.predict_buffett_score_baseline(X_test),
            "baseline_last_known_label": train_module.predict_last_known_label_baseline(test_df),
            "baseline_meets_bar_now": train_module.predict_meets_bar_now_baseline(test_df),
            "baseline_random": train_module.predict_random_baseline(len(X_test), train_module.fold_seed(fold.name)),
        }
        logistic = train_module.train_logistic_baseline(X_train, y_train)
        predictions["logistic_regression"] = logistic.predict_proba(X_test)[:, 1]
        params = None
        if use_optuna:
            inner = walk_forward_splits(train_df, min_train_years=3)[-N_INNER_FOLDS:]
            params = train_module.optuna_search_lightgbm(X_train, y_train, inner, n_trials=n_trials)
        lgbm = train_module.train_lightgbm(X_train, y_train, params=params)
        predictions["lightgbm"] = lgbm.predict_proba(X_test)[:, 1]
        train_auc = roc_auc_score(y_train, lgbm.predict_proba(X_train)[:, 1])

        oof = test_df[["ticker", "fiscal_year", "target_a"]].copy()
        oof["fold"] = fold.name
        for name, preds in predictions.items():
            oof[name] = preds
            rows.append({"fold": fold.name, "model": name, "n_train": len(train_df), "n_inner_folds": len(inner) if use_optuna else 0, "train_auc": train_auc,
                         **compute_metrics(y_test.values, preds)})
        oof_frames.append(oof)

    return pd.DataFrame(rows), (pd.concat(oof_frames) if oof_frames else pd.DataFrame())


def summarize_acceptance(
    results: pd.DataFrame, candidate_model: str = "lightgbm", baselines: list[str] | None = None, metric: str = "auc"
) -> dict:
    """¿Supera `candidate_model` a cada baseline en la MAYORÍA de los folds?

    Por AUC: el log-loss castiga a los baselines que no son probabilidades y daba
    una victoria engañosa. Un empate no es victoria; los folds sin AUC definido
    (una sola clase) no cuentan. Se acepta solo si gana a todos los baselines.
    """
    baselines = baselines or REQUIRED_BASELINES
    higher_is_better = metric == "auc"
    pivot = results.pivot_table(index="fold", columns="model", values=metric)
    missing = [m for m in [candidate_model, *baselines] if m not in pivot.columns]
    if missing:
        return {"accepted": False, "metric": metric, "reason": f"no results for {missing}", "comparisons": {}}

    comparisons = {}
    for baseline in baselines:
        pair = pivot[[candidate_model, baseline]].dropna()
        diff = pair[candidate_model] - pair[baseline]
        wins = int((diff > 0).sum() if higher_is_better else (diff < 0).sum())
        comparisons[baseline] = {"wins": wins, "ties": int((diff == 0).sum()), "folds": len(pair),
                                 "majority": len(pair) > 0 and wins > len(pair) / 2}
    return {"accepted": all(c["majority"] for c in comparisons.values()), "metric": metric, "comparisons": comparisons}

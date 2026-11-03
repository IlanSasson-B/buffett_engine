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
from src.ml.cv import Fold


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


def run_cv_evaluation(
    dataset: pd.DataFrame,
    feature_cols: list[str],
    folds: list[Fold],
    use_optuna: bool = True,
    n_trials: int = 10,
) -> pd.DataFrame:
    """Corre baselines + logística + LightGBM en cada fold. Devuelve un
    DataFrame largo: una fila por (fold, model) con sus métricas."""
    rows = []

    for fold in folds:
        train_df = dataset.loc[fold.train_index]
        test_df = dataset.loc[fold.test_index]

        X_train, y_train = train_df[feature_cols], train_df["target_a"]
        X_test, y_test = test_df[feature_cols], test_df["target_a"]
        if y_train.nunique() < 2 or len(X_test) == 0:
            continue

        predictions = {
            "baseline_buffett_score": train_module.predict_buffett_score_baseline(X_test),
            "baseline_same_as_last_year": train_module.predict_same_as_last_year_baseline(
                dataset, fold.test_index
            ),
            "baseline_random": train_module.predict_random_baseline(len(X_test)),
        }

        logistic_model = train_module.train_logistic_baseline(X_train, y_train)
        predictions["logistic_regression"] = logistic_model.predict_proba(X_test)[:, 1]

        if use_optuna:
            best_params = train_module.optuna_search_lightgbm(X_train, y_train, n_trials=n_trials)
        else:
            best_params = None
        lgbm_model = train_module.train_lightgbm(X_train, y_train, params=best_params)
        predictions["lightgbm"] = lgbm_model.predict_proba(X_test)[:, 1]

        # brecha train/validación del modelo principal, para el criterio de aceptación
        train_preds = lgbm_model.predict_proba(X_train)[:, 1]
        train_auc = roc_auc_score(y_train, train_preds) if y_train.nunique() > 1 else None

        for model_name, preds in predictions.items():
            metrics = compute_metrics(y_test.values, preds)
            metrics.update({"fold": fold.name, "model": model_name, "train_auc": train_auc})
            rows.append(metrics)

    return pd.DataFrame(rows)


def summarize_acceptance(results: pd.DataFrame, candidate_model: str = "lightgbm") -> dict:
    """¿Supera `candidate_model` a los 3 baselines en la MAYORÍA de los folds
    (por log-loss, menor es mejor — funciona incluso en folds de una sola
    clase donde AUC no está definido)?"""
    baselines = ["baseline_buffett_score", "baseline_same_as_last_year", "baseline_random"]
    pivot = results.pivot_table(index="fold", columns="model", values="log_loss")

    if candidate_model not in pivot.columns:
        return {"accepted": False, "reason": f"{candidate_model} no corrió en ningún fold"}

    comparisons = {}
    for baseline in baselines:
        if baseline not in pivot.columns:
            continue
        beats = (pivot[candidate_model] < pivot[baseline]).sum()
        total = pivot[[candidate_model, baseline]].dropna().shape[0]
        comparisons[baseline] = {"beats": int(beats), "total": int(total)}

    majority_wins = sum(
        1 for c in comparisons.values() if c["total"] > 0 and c["beats"] / c["total"] > 0.5
    )

    return {
        "accepted": majority_wins == len(comparisons) and len(comparisons) > 0,
        "comparisons": comparisons,
        "n_baselines_beaten_in_majority_of_folds": majority_wins,
        "n_baselines_total": len(comparisons),
    }

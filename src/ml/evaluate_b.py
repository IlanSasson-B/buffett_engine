"""Corre los modelos y baselines de Target B en folds y junta las predicciones
fuera de muestra (out-of-fold) para luego calcular IC por bootstrap.

Modelos (fijados en docs/phase7_preregistration.md):
- lightgbm_with_pe (principal), lightgbm_without_pe, logistic_regression
- baseline_buffett_score, baseline_pe_only, baseline_last_known, baseline_random
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features import FEATURE_METRICS
from src.ml import train as train_module
from src.ml.cv import Fold, walk_forward_splits_by_date
from src.ml.evaluate import N_INNER_FOLDS, compute_metrics
from src.target_b import PE_FEATURE

FEATURES_WITH_PE = [*FEATURE_METRICS, PE_FEATURE]
FEATURES_WITHOUT_PE = list(FEATURE_METRICS)
PRIMARY_MODEL = "lightgbm_with_pe"
BASELINES = ["baseline_buffett_score", "baseline_pe_only", "baseline_last_known", "baseline_random"]
MODELS = [PRIMARY_MODEL, "lightgbm_without_pe", "logistic_regression", *BASELINES]


def fit_predict_all(
    train_df: pd.DataFrame, test_df: pd.DataFrame, seed: int, n_trials: int = 8
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Entrena todo en `train_df`; devuelve probabilidades de label=1 en `test_df`
    y, por modelo calibrado, si la calibración se pudo ajustar."""
    y_train = train_df["label"]
    status: dict[str, str] = {}
    preds: dict[str, np.ndarray] = {}

    preds["baseline_random"] = train_module.predict_random_baseline(len(test_df), seed=seed)
    preds["baseline_buffett_score"] = train_module.predict_buffett_score_baseline(test_df[FEATURE_METRICS])
    preds["baseline_last_known"] = test_df["last_known_pct"].fillna(0.5).to_numpy(dtype=float)

    pe_model = train_module.train_single_feature_logistic(train_df, y_train, PE_FEATURE)
    preds["baseline_pe_only"] = pe_model.predict_proba(test_df[[PE_FEATURE]])[:, 1]

    logistic = train_module.train_logistic_baseline(train_df[FEATURES_WITH_PE], y_train)
    preds["logistic_regression"] = logistic.predict_proba(test_df[FEATURES_WITH_PE])[:, 1]

    inner = walk_forward_splits_by_date(train_df, min_train_periods=2)[-N_INNER_FOLDS:]
    for name, cols in (("lightgbm_with_pe", FEATURES_WITH_PE), ("lightgbm_without_pe", FEATURES_WITHOUT_PE)):
        params = train_module.optuna_search_lightgbm(train_df[cols], y_train, inner, n_trials=n_trials)
        model = train_module.train_lightgbm_calibrated(train_df[cols], y_train, inner, params=params)
        status[name] = model.status
        preds[name] = model.predict_proba(test_df[cols])[:, 1]

    return preds, status


def run_folds(dataset: pd.DataFrame, folds: list[Fold], n_trials: int = 8) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Devuelve (predicciones out-of-fold, métricas por fold).

    Solo filas etiquetadas (terciles superior/inferior) entran a train y test.
    """
    labeled = dataset[dataset["label"].notna()]
    oof_frames, fold_rows = [], []

    for fold in folds:
        train_df = labeled.loc[labeled.index.intersection(fold.train_index)]
        test_df = labeled.loc[labeled.index.intersection(fold.test_index)]
        if train_df["label"].nunique() < 2 or test_df.empty:
            continue

        inner_count = len(walk_forward_splits_by_date(train_df, min_train_periods=2)[-N_INNER_FOLDS:])
        preds, status = fit_predict_all(train_df, test_df, train_module.fold_seed(fold.name), n_trials=n_trials)

        oof = test_df[["ticker", "sector", "entry_year", "cohort", "label"]].copy()
        oof["fold"] = fold.name
        for name, p in preds.items():
            oof[name] = p
            fold_rows.append(
                {"fold": fold.name, "model": name, "n_train": len(train_df), "n_inner_folds": inner_count,
                 "calibration": status.get(name, ""),
                 **compute_metrics(test_df["label"].to_numpy(), p)}
            )
        oof_frames.append(oof)

    oof_all = pd.concat(oof_frames) if oof_frames else pd.DataFrame()
    return oof_all, pd.DataFrame(fold_rows)


def fold_majority(fold_metrics: pd.DataFrame, candidate: str = PRIMARY_MODEL, metric: str = "auc") -> dict:
    """Folds en que el candidato supera a cada modelo, por AUC."""
    from src.ml.evaluate import summarize_acceptance

    others = [m for m in MODELS if m != candidate and m in set(fold_metrics["model"])]
    return summarize_acceptance(fold_metrics, candidate, others, metric)["comparisons"]

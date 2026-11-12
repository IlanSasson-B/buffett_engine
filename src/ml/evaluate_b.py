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
from src.ml.cv import Fold
from src.ml.evaluate import compute_metrics
from src.target_b import PE_FEATURE

FEATURES_WITH_PE = [*FEATURE_METRICS, PE_FEATURE]
FEATURES_WITHOUT_PE = list(FEATURE_METRICS)
PRIMARY_MODEL = "lightgbm_with_pe"
BASELINES = ["baseline_buffett_score", "baseline_pe_only", "baseline_last_known", "baseline_random"]
MODELS = [PRIMARY_MODEL, "lightgbm_without_pe", "logistic_regression", *BASELINES]


def fit_predict_all(
    train_df: pd.DataFrame, test_df: pd.DataFrame, n_trials: int = 8, seed: int = train_module.RANDOM_SEED
) -> dict[str, np.ndarray]:
    """Entrena todo en `train_df` y predice probabilidades de label=1 en `test_df`."""
    y_train = train_df["label"]
    preds: dict[str, np.ndarray] = {}

    preds["baseline_random"] = train_module.predict_random_baseline(len(test_df), seed=seed)
    preds["baseline_buffett_score"] = train_module.predict_buffett_score_baseline(test_df[FEATURE_METRICS])
    preds["baseline_last_known"] = test_df["last_known_pct"].fillna(0.5).to_numpy(dtype=float)

    pe_model = train_module.train_single_feature_logistic(train_df, y_train, PE_FEATURE)
    preds["baseline_pe_only"] = pe_model.predict_proba(test_df[[PE_FEATURE]])[:, 1]

    logistic = train_module.train_logistic_baseline(train_df[FEATURES_WITH_PE], y_train)
    preds["logistic_regression"] = logistic.predict_proba(test_df[FEATURES_WITH_PE])[:, 1]

    for name, cols in (("lightgbm_with_pe", FEATURES_WITH_PE), ("lightgbm_without_pe", FEATURES_WITHOUT_PE)):
        params = train_module.optuna_search_lightgbm(train_df[cols], y_train, n_trials=n_trials)
        model = train_module.train_lightgbm_calibrated(train_df[cols], y_train, params=params)
        preds[name] = model.predict_proba(test_df[cols])[:, 1]

    return preds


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

        preds = fit_predict_all(train_df, test_df, n_trials=n_trials)

        oof = test_df[["ticker", "sector", "entry_year", "cohort", "label"]].copy()
        oof["fold"] = fold.name
        for name, p in preds.items():
            oof[name] = p
            fold_rows.append(
                {"fold": fold.name, "model": name, "n_train": len(train_df),
                 **compute_metrics(test_df["label"].to_numpy(), p)}
            )
        oof_frames.append(oof)

    oof_all = pd.concat(oof_frames) if oof_frames else pd.DataFrame()
    return oof_all, pd.DataFrame(fold_rows)


def fold_majority(fold_metrics: pd.DataFrame, candidate: str = PRIMARY_MODEL) -> dict:
    """Regla del brief §6.3: ¿el candidato tiene menor log-loss que cada baseline
    en la mayoría de los folds?"""
    pivot = fold_metrics.pivot_table(index="fold", columns="model", values="log_loss")
    out = {}
    for baseline in BASELINES + ["lightgbm_without_pe", "logistic_regression"]:
        if baseline == candidate or baseline not in pivot.columns or candidate not in pivot.columns:
            continue
        pair = pivot[[candidate, baseline]].dropna()
        wins = int((pair[candidate] < pair[baseline]).sum())
        out[baseline] = {"wins": wins, "folds": len(pair), "majority": wins > len(pair) / 2}
    return out

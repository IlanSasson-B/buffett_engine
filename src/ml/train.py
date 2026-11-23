"""Modelos y baselines para la Capa 2 (brief §6.3-6.4).

Baselines obligatorios antes de aceptar cualquier modelo de ML:
(a) score de Buffett sin ML (scorer.py, directo); (b) "igual que el año
pasado"; (c) modelo aleatorio. Si el ML no los supera de forma consistente
en la mayoría de los folds, no se usa (ver evaluate.py).
"""
from __future__ import annotations

import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import scorer as scorer_module
from src.features import GROSS_MARGIN_THRESHOLD, LAST_KNOWN_LABEL, ROE_THRESHOLD

optuna.logging.set_verbosity(optuna.logging.WARNING)

RANDOM_SEED = 42


def train_logistic_baseline(X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    """Regresión logística con L2, imputación y estandarización (brief §6.4)."""
    pipeline = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            # L2 es el default de LogisticRegression; se omite `penalty` explícito
            # porque ese parámetro quedó deprecado en sklearn 1.8 (se retira en 1.10).
            ("model", LogisticRegression(C=1.0, max_iter=2000, random_state=RANDOM_SEED)),
        ]
    )
    pipeline.fit(X_train, y_train)
    return pipeline


def _lightgbm_params(trial: optuna.Trial | None = None) -> dict:
    """Espacio de hiperparámetros con defaults conservadores (brief §6.3:
    max_depth bajo, min_child_samples alto, learning_rate pequeño)."""
    if trial is None:
        return {
            "max_depth": 4,
            "num_leaves": 10,
            "min_child_samples": 15,
            "learning_rate": 0.05,
            "n_estimators": 150,
            "reg_alpha": 0.1,
            "reg_lambda": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
        }
    return {
        "max_depth": trial.suggest_int("max_depth", 2, 5),
        "num_leaves": trial.suggest_int("num_leaves", 6, 20),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 30),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        "n_estimators": trial.suggest_int("n_estimators", 50, 250),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 1.0),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
    }


def optuna_search_lightgbm(
    X_train: pd.DataFrame, y_train: pd.Series, n_trials: int = 15, n_inner_splits: int = 3
) -> dict:
    """Búsqueda de hiperparámetros (bucle INTERNO) con CV simple sobre el
    propio train del fold externo — así el rendimiento reportado en el
    bucle externo no se contamina con la búsqueda (brief §6.2, validación
    anidada). `n_trials` deliberadamente bajo para mantener el tiempo de
    ejecución razonable; ver docs/phase6_validation.md para el alcance.
    """
    from sklearn.model_selection import StratifiedKFold

    if y_train.nunique() < 2 or len(y_train) < n_inner_splits * 2:
        return _lightgbm_params(None)

    def objective(trial: optuna.Trial) -> float:
        params = _lightgbm_params(trial)
        skf = StratifiedKFold(n_splits=min(n_inner_splits, y_train.value_counts().min()), shuffle=False)
        scores = []
        imputer = SimpleImputer(strategy="median")
        X_imputed = pd.DataFrame(imputer.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
        for train_pos, val_pos in skf.split(X_imputed, y_train):
            model = LGBMClassifier(
                objective="binary", random_state=RANDOM_SEED, verbosity=-1, **params
            )
            model.fit(X_imputed.iloc[train_pos], y_train.iloc[train_pos])
            preds = model.predict_proba(X_imputed.iloc[val_pos])[:, 1]
            from sklearn.metrics import log_loss

            scores.append(log_loss(y_train.iloc[val_pos], preds, labels=[0, 1]))
        return float(np.mean(scores))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study.best_params


def train_lightgbm(X_train: pd.DataFrame, y_train: pd.Series, params: dict | None = None) -> Pipeline:
    params = params or _lightgbm_params(None)
    pipeline = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("model", LGBMClassifier(objective="binary", random_state=RANDOM_SEED, verbosity=-1, **params)),
        ]
    )
    pipeline.fit(X_train, y_train)
    return pipeline


def train_lightgbm_calibrated(
    X_train: pd.DataFrame, y_train: pd.Series, params: dict | None = None, n_folds: int = 3
):
    """LightGBM con calibración SIGMOIDE (Platt) — pedida por el usuario sobre
    la isotónica: con pocos cientos de filas por fold, la isotónica sobreajusta
    la curva de calibración; la sigmoide solo estima 2 parámetros."""
    from sklearn.calibration import CalibratedClassifierCV

    params = params or _lightgbm_params(None)
    base = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("model", LGBMClassifier(objective="binary", random_state=RANDOM_SEED, verbosity=-1, **params)),
        ]
    )
    folds = max(2, min(n_folds, int(y_train.value_counts().min())))
    calibrated = CalibratedClassifierCV(base, method="sigmoid", cv=folds)
    calibrated.fit(X_train, y_train)
    return calibrated


def train_single_feature_logistic(X_train: pd.DataFrame, y_train: pd.Series, feature: str) -> Pipeline:
    """Baseline de una sola feature (ej. solo P/E como earnings yield).

    Se entrena y predice con `X[[feature]]`."""
    pipeline = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(C=1.0, max_iter=2000, random_state=RANDOM_SEED)),
        ]
    )
    pipeline.fit(X_train[[feature]], y_train)
    return pipeline


# --- Baselines obligatorios ---------------------------------------------------

def predict_buffett_score_baseline(X: pd.DataFrame, benchmarks: dict | None = None) -> np.ndarray:
    """El score de Buffett (pct, 0-1) como "predicción" — sin entrenar nada.

    OJO: `X` ya trae las métricas COMO RATIOS calculados (columnas =
    FEATURE_METRICS = las claves de metrics.METRIC_FUNCTIONS), no los campos
    crudos (revenue, gross_profit, ...). `scorer.score_company()` espera lo
    segundo (vuelve a aplicar metrics.METRIC_FUNCTIONS sobre la fila), así
    que aquí se puntúa cada ratio directamente con `scorer.score_metric`
    en vez de reusar `score_company` — si no, todo sale "unknown".
    """
    benchmarks = benchmarks or scorer_module.load_benchmarks()
    preds = []
    for _, row in X.iterrows():
        total_points = 0
        max_points = 0
        for metric_key, spec in benchmarks.items():
            if metric_key not in row.index:
                continue
            rating, points = scorer_module.score_metric(metric_key, row[metric_key], spec)
            if rating != "unknown":
                total_points += points
                max_points += 2
        preds.append(total_points / max_points if max_points > 0 else 0.5)
    return np.array(preds)


def predict_last_known_label_baseline(test_df: pd.DataFrame) -> np.ndarray:
    """"Igual que el año pasado" SIN fuga: la última etiqueta cuyo horizonte de 3
    años ya había cerrado (fy-3). 0.5 si no hay ninguna conocida."""
    return test_df[LAST_KNOWN_LABEL].fillna(0.5).to_numpy(dtype=float)


def predict_meets_bar_now_baseline(test_df: pd.DataFrame) -> np.ndarray:
    """Persistencia simple: ¿cumple HOY ROE y margen? (0.5 si falta alguno)."""
    roe = test_df["return_on_equity"].astype(float)
    margin = test_df["gross_profit_margin"].astype(float)
    meets = ((roe >= ROE_THRESHOLD) & (margin >= GROSS_MARGIN_THRESHOLD)).astype(float)
    return meets.where(roe.notna() & margin.notna(), 0.5).to_numpy()


def predict_random_baseline(n: int, seed: int = RANDOM_SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(0.0, 1.0, size=n)

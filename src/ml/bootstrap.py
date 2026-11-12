"""Intervalos de confianza por bootstrap agrupado (Target B).

Las filas no son independientes: la misma empresa aparece en muchos años, y
todas las empresas de un mismo año comparten el mercado. Dos esquemas:

- `two_way` (principal): se remuestrean empresas Y años de entrada por
  separado, con reemplazo; cada fila pesa (veces que salió su empresa) ×
  (veces que salió su año). Es el "pigeonhole bootstrap" (Owen, 2007),
  que respeta la dependencia en ambas dimensiones a la vez.
- `cohort`: se remuestrean cohortes completas de entrada (sensibilidad).

Las comparaciones entre modelos son PAREADAS: la diferencia se calcula sobre
el mismo remuestreo en cada iteración.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

DEFAULT_N_BOOT = 1000
DEFAULT_SEED = 42
EPS = 1e-6


def _auc(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    mask = w > 0
    if len(np.unique(y[mask])) < 2:
        return float("nan")
    return float(roc_auc_score(y[mask], p[mask], sample_weight=w[mask]))


def _log_loss(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    mask = w > 0
    if not mask.any():
        return float("nan")
    return float(log_loss(y[mask], np.clip(p[mask], EPS, 1 - EPS), sample_weight=w[mask], labels=[0, 1]))


def _brier(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    mask = w > 0
    if not mask.any():
        return float("nan")
    return float(brier_score_loss(y[mask], p[mask], sample_weight=w[mask]))


METRICS = {"auc": _auc, "log_loss": _log_loss, "brier": _brier}


def _cluster_counts(labels: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Peso por fila = cuántas veces salió su cluster en un remuestreo con reemplazo."""
    uniques, inverse = np.unique(labels, return_inverse=True)
    draws = rng.integers(0, len(uniques), size=len(uniques))
    counts = np.bincount(draws, minlength=len(uniques))
    return counts[inverse].astype(float)


def resample_weights(
    companies: np.ndarray,
    years: np.ndarray,
    cohorts: np.ndarray,
    scheme: str,
    rng: np.random.Generator,
) -> np.ndarray:
    if scheme == "two_way":
        return _cluster_counts(companies, rng) * _cluster_counts(years, rng)
    if scheme == "cohort":
        return _cluster_counts(cohorts, rng)
    raise ValueError(f"Unknown bootstrap scheme: {scheme}")


def _summary(point: float, draws: np.ndarray) -> dict:
    valid = draws[~np.isnan(draws)]
    if len(valid) == 0:
        return {"estimate": point, "ci_low": float("nan"), "ci_high": float("nan")}
    return {
        "estimate": point,
        "ci_low": float(np.percentile(valid, 2.5)),
        "ci_high": float(np.percentile(valid, 97.5)),
    }


def bootstrap_metrics(
    y: np.ndarray,
    predictions: dict[str, np.ndarray],
    companies: np.ndarray,
    years: np.ndarray,
    cohorts: np.ndarray | None = None,
    scheme: str = "two_way",
    comparisons: list[tuple[str, str]] | None = None,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Estimación puntual + IC 95% (percentiles) por modelo, y diferencias pareadas.

    Para cada comparación (A, B) se reporta A − B y la fracción de remuestreos
    en que A NO supera a B (AUC_A ≤ AUC_B; log-loss_A ≥ log-loss_B).
    """
    y = np.asarray(y, dtype=float)
    companies = np.asarray(companies)
    years = np.asarray(years)
    cohorts = np.asarray(cohorts) if cohorts is not None else years
    comparisons = comparisons or []
    preds = {name: np.asarray(p, dtype=float) for name, p in predictions.items()}
    ones = np.ones(len(y))

    point = {name: {m: fn(y, p, ones) for m, fn in METRICS.items()} for name, p in preds.items()}
    draws = {name: {m: np.empty(n_boot) for m in METRICS} for name in preds}

    rng = np.random.default_rng(seed)
    for b in range(n_boot):
        w = resample_weights(companies, years, cohorts, scheme, rng)
        for name, p in preds.items():
            for m, fn in METRICS.items():
                draws[name][m][b] = fn(y, p, w)

    result = {
        "scheme": scheme,
        "n_boot": n_boot,
        "n": int(len(y)),
        "models": {
            name: {m: _summary(point[name][m], draws[name][m]) for m in METRICS} for name in preds
        },
        "comparisons": {},
    }

    for a, b in comparisons:
        if a not in preds or b not in preds:
            continue
        entry = {}
        for m in ("auc", "log_loss"):
            diff = draws[a][m] - draws[b][m]
            valid = diff[~np.isnan(diff)]
            if m == "auc":
                share_not_better = float(np.mean(valid <= 0)) if len(valid) else float("nan")
            else:
                share_not_better = float(np.mean(valid >= 0)) if len(valid) else float("nan")
            entry[m] = {
                **_summary(point[a][m] - point[b][m], diff),
                "share_a_not_better": share_not_better,
            }
        result["comparisons"][f"{a} - {b}"] = entry

    return result

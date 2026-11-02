"""Evolución de una métrica por ventana de tiempo: 10Y, 5Y, 1Y (de la tabla
anual) y 6M (de la serie TTM). Para cada ventana se calcula: cambio absoluto,
cambio %, CAGR, promedio, conteo de periodos con mejora (consistencia) y
pendiente por regresión lineal (OLS).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _safe_pct_change(start: float, end: float) -> float | None:
    if start is None or end is None or pd.isna(start) or pd.isna(end) or start == 0:
        return None
    return (end - start) / abs(start)


def _cagr(start: float, end: float, periods: float) -> float | None:
    """Compound annual growth rate. Solo definido si start y end son positivos."""
    if start is None or end is None or periods is None or periods <= 0:
        return None
    if pd.isna(start) or pd.isna(end) or start <= 0 or end <= 0:
        return None
    return (end / start) ** (1 / periods) - 1


def _ols_slope(values: pd.Series) -> float | None:
    """Pendiente de la regresión lineal (valor por periodo), ignorando NaNs."""
    clean = values.dropna()
    if len(clean) < 2:
        return None
    x = np.arange(len(clean), dtype=float)
    slope, _intercept = np.polyfit(x, clean.values.astype(float), 1)
    return float(slope)


def evaluate_window(series: pd.Series, label: str, periods_per_step: float = 1.0) -> dict:
    """Calcula las estadísticas de una ventana sobre una serie ya recortada.

    `periods_per_step` es cuántos años representa cada paso de la serie
    (1.0 para una serie anual; se usa para que el CAGR quede anualizado
    aunque la ventana no sea de años completos).
    """
    clean = series.dropna()
    if clean.empty:
        return {
            "window": label,
            "n_observations": 0,
            "start": None,
            "end": None,
            "absolute_change": None,
            "pct_change": None,
            "cagr": None,
            "average": None,
            "periods_improved": None,
            "slope": None,
        }

    start_val = float(clean.iloc[0])
    end_val = float(clean.iloc[-1])
    n_steps = len(clean) - 1
    years_elapsed = n_steps * periods_per_step

    diffs = clean.diff().dropna()
    periods_improved = int((diffs > 0).sum())

    return {
        "window": label,
        "n_observations": len(clean),
        "start": start_val,
        "end": end_val,
        "absolute_change": end_val - start_val,
        "pct_change": _safe_pct_change(start_val, end_val),
        "cagr": _cagr(start_val, end_val, years_elapsed) if years_elapsed > 0 else None,
        "average": float(clean.mean()),
        "periods_improved": periods_improved,
        "periods_total": len(diffs),
        "slope": _ols_slope(clean),
    }


def ten_year_window(annual_series: pd.Series) -> dict:
    return evaluate_window(annual_series.tail(10), "10Y")


def five_year_window(annual_series: pd.Series) -> dict:
    return evaluate_window(annual_series.tail(5), "5Y")


def one_year_window(annual_series: pd.Series) -> dict:
    return evaluate_window(annual_series.tail(2), "1Y")


def six_month_window(ttm_series: pd.Series, days: int = 182) -> dict:
    """Compara el TTM más reciente contra el TTM de ~6 meses antes.

    `ttm_series` debe tener índice de fechas (como devuelve
    `normalizer.build_ttm_series`). Cada paso de esta ventana representa
    ~0.5 años para el cálculo del CAGR anualizado.
    """
    clean = ttm_series.dropna()
    if len(clean) < 2:
        return evaluate_window(clean, "6M", periods_per_step=0.5)

    latest_date = clean.index[-1]
    target_date = latest_date - pd.Timedelta(days=days)
    prior_candidates = clean.index[clean.index <= target_date]
    prior_date = prior_candidates[-1] if len(prior_candidates) > 0 else clean.index[0]

    if prior_date == latest_date:
        sub = clean.iloc[-2:]
    else:
        sub = clean.loc[[prior_date, latest_date]]

    return evaluate_window(sub, "6M", periods_per_step=0.5)


def evaluate_all_windows(annual_series: pd.Series, ttm_series: pd.Series | None = None) -> dict:
    """Devuelve las 4 ventanas (10Y, 5Y, 1Y, 6M) para una métrica."""
    windows = {
        "10Y": ten_year_window(annual_series),
        "5Y": five_year_window(annual_series),
        "1Y": one_year_window(annual_series),
    }
    if ttm_series is not None:
        windows["6M"] = six_month_window(ttm_series)
    return windows

"""Asigna 🟢🟡🔴 y puntaje a una empresa según el checklist de 14 métricas de
la guía (hoja "🎯 Checklist"): 2 puntos verde, 1 amarillo, 0 rojo, sobre 28
puntos máximos (2 × 14).

Para las métricas marcadas `relative_to_industry` en `config/benchmarks.json`
(R&D, Preferred Stock — ver conversación con el usuario), se compara contra
el promedio de peers (`src/industry.py`) en vez del umbral absoluto, siempre
que al menos MIN_PEERS peers tengan esa cifra; si no, se usa el umbral fijo de
la guía.

El score es un FILTRO (como advierte la guía), no una recomendación de
compra: ver `flag_buyback_distortion` para las advertencias de contexto que
no cambian el puntaje pero sí deben mostrarse en el reporte (Fase 4).
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src import metrics

BENCHMARKS_PATH = Path(__file__).resolve().parent.parent / "config" / "benchmarks.json"

# mínimo de métricas con dato para emitir veredicto (decisión del usuario, 8a)
MIN_METRICS_FOR_VERDICT = 10
INSUFFICIENT_DATA = "insufficient_data"

# mínimo de pares CON la cifra para que su promedio decida un color (decisión del usuario)
MIN_PEERS = 5

POINTS = {"green": 2, "yellow": 1, "red": 0, "unknown": 0}


def load_benchmarks(path: Path | str = BENCHMARKS_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    return {k: v for k, v in data.items() if not k.startswith("_")}


def _value_is_missing(value) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _classify_absolute(value: float, spec: dict) -> str:
    direction = spec["direction"]
    green, red = spec["green"], spec["red"]
    if direction == "higher_is_better":
        if value >= green:
            return "green"
        if value < red:
            return "red"
        return "yellow"
    else:  # lower_is_better
        if value <= green:
            return "green"
        if value > red:
            return "red"
        return "yellow"


def _classify_relative(value: float, peer_average: float, spec: dict) -> str:
    """Para métricas `lower_is_better` con 0 como óptimo (ej. R&D)."""
    if spec.get("zero_is_optimal") and value == 0:
        return "green"
    if peer_average is None or peer_average <= 0:
        return _classify_absolute(value, spec)
    ratio = value / peer_average
    if ratio <= 0.5:
        return "green"
    if ratio <= 1.0:
        return "yellow"
    return "red"


def _classify_preferred_stock(value: float, peer_average: float | None) -> str:
    if value == 0:
        return "green"
    if peer_average is None or peer_average <= 0:
        # sin referencia de industria: cualquier preferred stock existente es al menos amarillo
        return "yellow"
    if value <= peer_average:
        return "yellow"
    return "red"


def _classify_binary_positive(value: float) -> str:
    return "green" if value > 0 else "red"


def score_metric(metric_key: str, value, spec: dict, peer_average: float | None = None) -> tuple[str, int]:
    """Clasifica un valor en verde/amarillo/rojo/desconocido y sus puntos."""
    if _value_is_missing(value):
        return "unknown", 0

    special = spec.get("special")
    if special == "binary_positive":
        rating = _classify_binary_positive(value)
    elif special == "preferred_stock":
        rating = _classify_preferred_stock(value, peer_average)
    elif spec.get("relative_to_industry") and peer_average is not None:
        rating = _classify_relative(value, peer_average, spec)
    else:
        rating = _classify_absolute(value, spec)

    return rating, POINTS[rating]


def get_metric_value(row: pd.Series, metric_key: str) -> float | None:
    """Obtiene el valor de un metric_key, ya sea un ratio (metrics.py) o un campo crudo.

    Pública (no solo para score_company) porque report.py/industry.py
    también necesitan el valor crudo de una métrica para percentiles,
    independientemente de si se va a puntuar o no.
    """
    if metric_key in metrics.METRIC_FUNCTIONS:
        return metrics.METRIC_FUNCTIONS[metric_key](row)
    return row.get(metric_key) if metric_key in row.index else None


def overall_verdict(pct: float | None, n_rated: int) -> str:
    """Sin veredicto si hay menos de MIN_METRICS_FOR_VERDICT métricas con dato."""
    if pct is None or n_rated < MIN_METRICS_FOR_VERDICT:
        return INSUFFICIENT_DATA
    if pct >= 0.75:
        return "green"
    if pct >= 0.50:
        return "yellow"
    return "red"


def score_company(
    row: pd.Series,
    benchmarks: dict | None = None,
    peer_averages: dict[str, float] | None = None,
    peer_counts: dict[str, int] | None = None,
) -> dict:
    """Puntúa una fila (periodo anual) contra el checklist completo.

    `peer_averages` es opcional: {metric_key: promedio_de_peers}, de
    `src/industry.py`, y `peer_counts` cuántos pares hay detrás de cada uno.
    Sin promedio, o con menos de MIN_PEERS pares (o sin decir cuántos), las
    métricas `relative_to_industry` usan el umbral fijo.
    """
    benchmarks = benchmarks or load_benchmarks()
    peer_counts = peer_counts or {}
    peer_averages = {k: v for k, v in (peer_averages or {}).items() if peer_counts.get(k, 0) >= MIN_PEERS}

    results: dict[str, dict] = {}
    total_points = 0
    max_points = 0

    for metric_key, spec in benchmarks.items():
        value = get_metric_value(row, metric_key)
        peer_average = peer_averages.get(metric_key)
        rating, points = score_metric(metric_key, value, spec, peer_average)

        results[metric_key] = {
            "value": value,
            "rating": rating,
            "points": points,
            "category": spec.get("category"),
            "used_peer_average": peer_average if spec.get("relative_to_industry") else None,
        }
        if rating != "unknown":
            total_points += points
            max_points += 2

    pct = (total_points / max_points) if max_points > 0 else None
    missing = [key for key, r in results.items() if r["rating"] == "unknown"]

    return {
        "metrics": results,
        "total_points": total_points,
        "max_points": max_points,
        "pct": pct,
        "verdict": overall_verdict(pct, len(results) - len(missing)),
        "missing_metrics": missing,
        "n_metrics": len(results),
    }


def flag_buyback_distortion(row: pd.Series, equity_threshold: float = 0.0, treasury_ratio_threshold: float = 1.0):
    """Advertencia de contexto (no afecta el puntaje): equity muy bajo/negativo
    o Treasury Stock grande frente al equity puede inflar ROE y el ratio D/E
    por recompras, no por el negocio en sí (ver guía, trampa de ROE/D-E).
    """
    equity = row.get("stockholders_equity")
    treasury = row.get("treasury_stock_value")
    warnings: list[str] = []

    if equity is not None and not pd.isna(equity) and equity <= equity_threshold:
        warnings.append(
            "Stockholders' Equity is zero or negative — ROE and Debt/Equity are not meaningful "
            "in the usual sense and may be inflated by share buybacks."
        )
    elif (
        equity is not None
        and treasury is not None
        and not pd.isna(equity)
        and not pd.isna(treasury)
        and equity > 0
        and (treasury / equity) >= treasury_ratio_threshold
    ):
        warnings.append(
            "Treasury Stock is large relative to equity — ROE may be inflated by buybacks rather "
            "than operating performance. Check Debt/Equity alongside it."
        )

    return warnings

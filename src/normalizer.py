"""Convierte el JSON companyfacts de la SEC en una tabla limpia por métrica y periodo.

- Mapeo de tags alternativos (config/xbrl_tag_map.json), con prioridad de orden.
- Deduplicación por periodo real (`end`, y `start` si existe), quedándose con la
  versión más reciente (mayor `filed`). OJO: el campo `fy` de la SEC es el año
  fiscal de la DOCUMENTACIÓN (el 10-K en que aparece el dato), no el año al que
  pertenece el dato — un 10-K incluye columnas comparativas de 1-2 años
  anteriores con el mismo `fy` que el año del propio filing. Por eso el año
  fiscal real de cada observación se deriva de `end`, no de `fy`.
- Alineación anual (form 10-K, fp FY) y helper de TTM a partir de trimestres.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd

TAG_MAP_PATH = Path(__file__).resolve().parent.parent / "config" / "xbrl_tag_map.json"

UNITS_TO_TRY = ("USD", "USD/shares", "shares", "pure")


def load_tag_map(path: Path | str = TAG_MAP_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _unit_values(facts_for_tag: dict) -> list[dict]:
    """Devuelve la lista de observaciones de un tag, probando las unidades conocidas."""
    units = facts_for_tag.get("units", {})
    for unit in UNITS_TO_TRY:
        if unit in units:
            return units[unit]
    # si la unidad no es ninguna de las esperadas, usa la primera disponible
    for values in units.values():
        return values
    return []


def _is_full_year_duration(start: str | None, end: str | None) -> bool:
    """True si (start, end) cubre ~1 año (300-400 días). Facts sin `start` (instant) pasan."""
    if not start or not end:
        return True
    try:
        days = (date.fromisoformat(end) - date.fromisoformat(start)).days
    except ValueError:
        return True
    return 300 <= days <= 400


def _dedupe_latest_filed_by_period(observations: list[dict]) -> list[dict]:
    """Por cada periodo real (start, end) se queda con la observación de `filed` más reciente.

    Deliberadamente NO se usa `fy`/`fp` de la SEC como clave: ese par identifica el
    año fiscal del filing, no el periodo que cubre el dato (ver docstring del módulo).
    """
    best: dict[tuple, dict] = {}
    for obs in observations:
        key = (obs.get("start"), obs.get("end"))
        current = best.get(key)
        if current is None or obs.get("filed", "") > current.get("filed", ""):
            best[key] = obs
    return list(best.values())


def extract_metric(company_facts: dict, metric: str, tag_map: dict) -> pd.DataFrame:
    """Extrae todas las observaciones de un metric dado, probando sus tags en orden.

    Devuelve un DataFrame con columnas: fiscal_year, form, start, end, filed, val, tag.
    `fiscal_year` se deriva del año de `end`, no del campo `fy` de la SEC.
    """
    us_gaap = company_facts.get("facts", {}).get("us-gaap", {})
    spec = tag_map[metric]
    rows: list[dict] = []
    seen_keys: set[tuple] = set()

    for tag in spec.get("tags", []):
        if tag not in us_gaap:
            continue
        observations = _unit_values(us_gaap[tag])
        observations = [o for o in observations if o.get("form") == "10-K"]
        observations = [o for o in observations if _is_full_year_duration(o.get("start"), o.get("end"))]
        for obs in _dedupe_latest_filed_by_period(observations):
            end = obs.get("end")
            key = (obs.get("start"), end)
            if key in seen_keys or not end:
                continue
            seen_keys.add(key)
            rows.append(
                {
                    "fiscal_year": date.fromisoformat(end).year,
                    "form": obs.get("form"),
                    "start": obs.get("start"),
                    "end": end,
                    "filed": obs.get("filed"),
                    "val": obs.get("val"),
                    "tag": tag,
                }
            )

    return pd.DataFrame(rows)


def build_annual_table(company_facts: dict, tag_map: dict | None = None) -> pd.DataFrame:
    """Tabla anual (10-K) con una columna por métrica y una fila por año fiscal real."""
    tag_map = tag_map or load_tag_map()

    series: dict[str, pd.Series] = {}
    for metric in tag_map:
        df = extract_metric(company_facts, metric, tag_map)
        if df.empty:
            continue
        annual = df.sort_values("filed").drop_duplicates(subset=["fiscal_year"], keep="last")
        series[metric] = annual.set_index("fiscal_year")["val"]

    table = pd.DataFrame(series).sort_index()
    table.index.name = "fiscal_year"

    for metric, spec in tag_map.items():
        derive_expr = spec.get("derive_if_missing")
        if derive_expr and metric not in table.columns:
            try:
                left, _, right = derive_expr.partition(" - ")
                if left in table.columns and right in table.columns:
                    table[metric] = table[left] - table[right]
            except Exception:
                pass

    return table


def compute_ttm(quarterly: pd.DataFrame, value_col: str = "val") -> pd.Series:
    """TTM a partir de una serie trimestral derivada (Q1..Q4) ordenada por fecha de cierre `end`.

    Espera un DataFrame con columnas `end` (fin de periodo) y `value_col`,
    donde cada fila ya es un trimestre independiente (no acumulado).
    Devuelve una serie indexada por `end` con la suma móvil de los últimos 4 trimestres.
    """
    ordered = quarterly.sort_values("end")
    return ordered[value_col].rolling(window=4, min_periods=4).sum()


def derive_quarterly_from_cumulative(fy_total: float, q1: float, q2: float, q3_cum: float) -> float:
    """Q4 = total del año fiscal (10-K) menos los 9 meses acumulados (10-Q Q3, acumulado)."""
    return fy_total - q3_cum

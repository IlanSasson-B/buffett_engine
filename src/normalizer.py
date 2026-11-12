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


def _raw_observations(company_facts: dict, metric: str, tag_map: dict) -> list[dict]:
    """Observaciones crudas (todas las unidades/tags candidatos) de un metric, con `tag` anotado."""
    us_gaap = company_facts.get("facts", {}).get("us-gaap", {})
    spec = tag_map[metric]
    rows: list[dict] = []
    for tag in spec.get("tags", []):
        if tag not in us_gaap:
            continue
        for obs in _unit_values(us_gaap[tag]):
            rows.append({**obs, "tag": tag})
    return rows


def extract_metric(
    company_facts: dict, metric: str, tag_map: dict, as_of: str | None = None
) -> pd.DataFrame:
    """Extrae las observaciones ANUALES (10-K, ~1 año) de un metric, probando sus tags en orden.

    `as_of`: si se da (fecha ISO "YYYY-MM-DD"), solo se consideran observaciones
    con `filed <= as_of` — necesario para features de ML sin fuga de información
    de reexpresiones futuras (brief §9: "hay que usar lo que era público en cada
    fecha"). Sin `as_of`, se usa siempre la versión más reciente (comportamiento
    de reporte normal, Fases 1-5).

    Devuelve un DataFrame con columnas: fiscal_year, form, start, end, filed, val, tag.
    `fiscal_year` se deriva del año de `end`, no del campo `fy` de la SEC.
    """
    observations = _raw_observations(company_facts, metric, tag_map)
    observations = [o for o in observations if o.get("form") == "10-K"]
    observations = [o for o in observations if _is_full_year_duration(o.get("start"), o.get("end"))]
    if as_of is not None:
        observations = [o for o in observations if o.get("filed") and o["filed"] <= as_of]

    rows: list[dict] = []
    seen_keys: set[tuple] = set()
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
                "tag": obs.get("tag"),
            }
        )

    return pd.DataFrame(rows)


def build_annual_table(
    company_facts: dict, tag_map: dict | None = None, as_of: str | None = None
) -> pd.DataFrame:
    """Tabla anual (10-K) con una columna por métrica y una fila por año fiscal real.

    `as_of`: ver `extract_metric`. Con `as_of`, además se descartan filas de
    `fiscal_year` cuyo `end` sea posterior a `as_of` (no se puede conocer el
    resultado de un año fiscal que todavía no ha cerrado).
    """
    tag_map = tag_map or load_tag_map()

    series: dict[str, pd.Series] = {}
    for metric in tag_map:
        df = extract_metric(company_facts, metric, tag_map, as_of=as_of)
        if df.empty:
            continue
        if as_of is not None:
            df = df[df["end"] <= as_of]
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


def get_original_filing_dates(
    company_facts: dict, tag_map: dict | None = None, anchor_metric: str = "net_income"
) -> pd.Series:
    """Fecha del 10-K ORIGINAL (más temprana) por año fiscal, usando `anchor_metric`.

    Necesaria para features de ML: representa el momento en que los datos de
    ese año fiscal se volvieron públicos por primera vez (no la fecha de la
    última reexpresión, que es lo que `extract_metric` normalmente devuelve).
    """
    tag_map = tag_map or load_tag_map()
    observations = _raw_observations(company_facts, anchor_metric, tag_map)
    observations = [o for o in observations if o.get("form") == "10-K"]
    observations = [o for o in observations if _is_full_year_duration(o.get("start"), o.get("end"))]

    earliest_by_fy: dict[int, str] = {}
    for obs in observations:
        end = obs.get("end")
        filed = obs.get("filed")
        if not end or not filed:
            continue
        fy = date.fromisoformat(end).year
        if fy not in earliest_by_fy or filed < earliest_by_fy[fy]:
            earliest_by_fy[fy] = filed

    return pd.Series(earliest_by_fy, name="original_filed").sort_index()


MAX_FILING_LAG_DAYS = {"10-K": 150, "10-Q": 90}


def get_original_filing_events(
    company_facts: dict,
    forms: tuple[str, ...] = ("10-K",),
    tag_map: dict | None = None,
    anchor_metric: str = "net_income",
) -> pd.DataFrame:
    """Un evento por periodo reportado: fecha de cierre y fecha del filing ORIGINAL.

    Solo cuenta filings oportunos (10-K ≤150 días tras el cierre, 10-Q ≤90):
    si el periodo aparece por primera vez como columna comparativa de un
    filing posterior (típico antes de ~2010, sin XBRL en el filing original),
    su "primer filed" sería tardío y crearía una entrada con fecha falsa.
    Devuelve columnas: period_end, form, filed (fechas ISO), ordenado por filed.
    """
    tag_map = tag_map or load_tag_map()
    earliest: dict[str, dict] = {}
    for obs in _raw_observations(company_facts, anchor_metric, tag_map):
        form = obs.get("form")
        end, filed = obs.get("end"), obs.get("filed")
        if form not in forms or not end or not filed:
            continue
        current = earliest.get(end)
        if current is None or filed < current["filed"]:
            earliest[end] = {"period_end": end, "form": form, "filed": filed}

    rows = []
    for event in earliest.values():
        lag = (date.fromisoformat(event["filed"]) - date.fromisoformat(event["period_end"])).days
        if 0 <= lag <= MAX_FILING_LAG_DAYS.get(event["form"], 150):
            rows.append(event)

    if not rows:
        return pd.DataFrame(columns=["period_end", "form", "filed"])
    return pd.DataFrame(rows).sort_values("filed").reset_index(drop=True)


def compute_ttm(quarterly: pd.DataFrame, value_col: str = "val") -> pd.Series:
    """TTM a partir de una serie trimestral derivada (Q1..Q4) ordenada por fecha de cierre `end`.

    Espera un DataFrame con columnas `end` (fin de periodo) y `value_col`,
    donde cada fila ya es un trimestre independiente (no acumulado).
    Devuelve una serie indexada por `end` con la suma móvil de los últimos 4 trimestres.
    """
    ordered = quarterly.sort_values("end")
    return ordered[value_col].rolling(window=4, min_periods=4).sum()


def derive_quarterly_from_cumulative(fy_total: float, q3_cumulative: float) -> float:
    """Q4 = total del año fiscal (10-K) menos los 9 meses acumulados (10-Q, year-to-date)."""
    return fy_total - q3_cumulative


def _metric_kind(tag_map: dict, metric: str) -> str:
    return tag_map[metric].get("kind", "flow")


def extract_quarterly_metric(company_facts: dict, metric: str, tag_map: dict) -> pd.DataFrame:
    """Serie trimestral de un metric, un valor por trimestre discreto (no acumulado).

    - Métricas "instant" (balance sheet): se toma el valor punto-en-el-tiempo
      reportado al cierre de cada 10-Q/10-K, sin sumar nada.
    - Métricas "flow" (income statement / cash flow): la SEC reporta en cada
      10-Q tanto el trimestre discreto (~90 días) como el acumulado
      year-to-date (~180/270 días) para el mismo `fp`. Se usa el discreto
      directamente para Q1-Q3; Q4 no se reporta discreto y se deriva como
      `10-K total anual − 10-Q acumulado de 9 meses` (ver brief, normalizer TTM).

    Devuelve un DataFrame ordenado por `end` con columnas: fiscal_year, quarter,
    start, end, filed, val, source.
    """
    kind = _metric_kind(tag_map, metric)
    observations = _raw_observations(company_facts, metric, tag_map)
    observations = [o for o in observations if o.get("form") in ("10-Q", "10-K") and o.get("end")]

    if kind == "instant":
        instants = [o for o in observations if not o.get("start")]
        rows = []
        for obs in _dedupe_latest_filed_by_period(instants):
            rows.append(
                {
                    "fiscal_year": date.fromisoformat(obs["end"]).year,
                    "quarter": None,
                    "start": None,
                    "end": obs["end"],
                    "filed": obs.get("filed"),
                    "val": obs.get("val"),
                    "source": "instant",
                }
            )
        return pd.DataFrame(rows).sort_values("end").reset_index(drop=True)

    # kind == "flow"
    durations = [
        (o, (date.fromisoformat(o["end"]) - date.fromisoformat(o["start"])).days)
        for o in observations
        if o.get("start")
    ]

    discrete_quarters = [o for o, days in durations if o.get("form") == "10-Q" and 75 <= days <= 100]
    nine_month_cumulative = [o for o, days in durations if o.get("form") == "10-Q" and 255 <= days <= 290]
    annual_totals = [o for o, days in durations if o.get("form") == "10-K" and 300 <= days <= 400]

    rows: list[dict] = []
    for obs in _dedupe_latest_filed_by_period(discrete_quarters):
        rows.append(
            {
                "fiscal_year": date.fromisoformat(obs["end"]).year,
                "quarter": None,
                "start": obs["start"],
                "end": obs["end"],
                "filed": obs.get("filed"),
                "val": obs.get("val"),
                "source": "10-Q discrete",
            }
        )

    # Q4 derivado: empareja cada total anual con el acumulado de 9M que comparte el mismo `start`.
    best_cumulative_by_start: dict[str, dict] = {}
    for obs in _dedupe_latest_filed_by_period(nine_month_cumulative):
        key = obs["start"]
        current = best_cumulative_by_start.get(key)
        if current is None or obs.get("filed", "") > current.get("filed", ""):
            best_cumulative_by_start[key] = obs

    for annual in _dedupe_latest_filed_by_period(annual_totals):
        cumulative = best_cumulative_by_start.get(annual["start"])
        if cumulative is None:
            continue
        q4_val = derive_quarterly_from_cumulative(annual["val"], cumulative["val"])
        rows.append(
            {
                "fiscal_year": date.fromisoformat(annual["end"]).year,
                "quarter": 4,
                "start": cumulative["end"],
                "end": annual["end"],
                "filed": annual.get("filed"),
                "val": q4_val,
                "source": "10-K derived (FY - 9M)",
            }
        )

    table = pd.DataFrame(rows)
    if table.empty:
        return table
    table = table.drop_duplicates(subset=["end"], keep="last").sort_values("end").reset_index(drop=True)
    return table


def build_ttm_series(company_facts: dict, metric: str, tag_map: dict | None = None) -> pd.Series:
    """Serie indexada por fecha de cierre de trimestre.

    - Métricas "flow": TTM = suma móvil de los últimos 4 trimestres discretos/derivados.
    - Métricas "instant": no se suma (no tendría sentido); se devuelve el nivel
      tal cual, para poder comparar "ahora" contra "hace 6 meses" en windows.py.
    """
    tag_map = tag_map or load_tag_map()
    quarterly = extract_quarterly_metric(company_facts, metric, tag_map)
    if quarterly.empty:
        return pd.Series(dtype=float)

    kind = _metric_kind(tag_map, metric)
    series = quarterly.set_index(pd.to_datetime(quarterly["end"]))["val"]
    if kind == "instant":
        return series
    return series.rolling(window=4, min_periods=4).sum()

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
from functools import lru_cache
from pathlib import Path

import pandas as pd

TAG_MAP_PATH = Path(__file__).resolve().parent.parent / "config" / "xbrl_tag_map.json"

ADJUSTMENTS_PATH = Path(__file__).resolve().parent.parent / "config" / "company_adjustments.json"

UNITS_TO_TRY = ("USD", "USD/shares", "shares", "pure")


def load_tag_map(path: Path | str = TAG_MAP_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


@lru_cache(maxsize=1)
def load_adjustments() -> dict:
    with open(ADJUSTMENTS_PATH, encoding="utf-8") as fh:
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


def fiscal_year_of(end: str) -> int:
    """Año fiscal de un cierre. Los años de 52/53 semanas que cierran el 1-7 de
    enero pertenecen al año anterior (JNJ FY2022 cerró el 2023-01-01)."""
    d = date.fromisoformat(end)
    return d.year - 1 if d.month == 1 and d.day <= 7 else d.year


def _dedupe_best_by_period(observations: list[dict]) -> list[dict]:
    """Por periodo real (start, end): primero el tag de mayor prioridad, y dentro
    de ese tag el `filed` más reciente.

    La prioridad va antes que `filed`: si no, un filing posterior con un tag
    alterno (ej. ProfitLoss, que incluye minoritarios) reemplaza al correcto.
    No se usa `fy`/`fp` de la SEC: identifican el filing, no el periodo.
    """
    best: dict[tuple, dict] = {}
    for obs in observations:
        key = (obs.get("start"), obs.get("end"))
        current = best.get(key)
        if current is None:
            best[key] = obs
            continue
        rank, current_rank = obs.get("priority", 0), current.get("priority", 0)
        if rank < current_rank or (rank == current_rank and obs.get("filed", "") > current.get("filed", "")):
            best[key] = obs
    return list(best.values())


def _dedupe_max_by_period(observations: list[dict]) -> list[dict]:
    """Por periodo: la versión más reciente de CADA tag y, entre tags, el mayor
    valor (un total nunca es menor que su parte: CRM, MCD y TGT etiquetan con un
    tag de "total" solo una porción de su depreciación)."""
    latest: dict[tuple, dict] = {}
    for obs in observations:
        key = (obs.get("start"), obs.get("end"), obs.get("tag"))
        if key not in latest or obs.get("filed", "") > latest[key].get("filed", ""):
            latest[key] = obs
    best: dict[tuple, dict] = {}
    for obs in latest.values():
        key = (obs.get("start"), obs.get("end"))
        if key not in best or obs["val"] > best[key]["val"]:
            best[key] = obs
    return list(best.values())


def _dedupe(observations: list[dict], tag_map: dict, metric: str) -> list[dict]:
    pick_max = tag_map[metric].get("pick") == "max"
    return _dedupe_max_by_period(observations) if pick_max else _dedupe_best_by_period(observations)


def _add_component(observations: list[dict], component: dict, filed_from: str) -> list[dict]:
    """Suma a cada observación el componente del MISMO filing y periodo."""
    extra = {(o.get("start"), o.get("end"), o.get("filed")): o["val"] for o in _unit_values(component)}
    out = []
    for obs in observations:
        key = (obs.get("start"), obs.get("end"), obs.get("filed"))
        add = extra.get(key, 0) if obs.get("filed", "") >= filed_from else 0
        out.append({**obs, "val": obs["val"] + add})
    return out


def _raw_observations(company_facts: dict, metric: str, tag_map: dict) -> list[dict]:
    """Observaciones crudas (todas las unidades/tags candidatos) de un metric, con `tag` anotado."""
    us_gaap = company_facts.get("facts", {}).get("us-gaap", {})
    spec = tag_map[metric]
    rows: list[dict] = []
    adjustment = load_adjustments().get(str(company_facts.get("cik", "")), {}).get(metric, {})
    for priority, tag in enumerate(spec.get("tags", [])):
        if tag not in us_gaap or tag in adjustment.get("exclude_tags", []):
            continue
        observations = _unit_values(us_gaap[tag])
        if adjustment.get("to_tag") == tag:
            observations = _add_component(observations, us_gaap.get(adjustment["add_tag"], {}), adjustment["filed_from"])
        for obs in observations:
            rows.append({**obs, "tag": tag, "priority": priority})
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
    annual = [o for o in observations if o.get("form") == "10-K"]
    if _metric_kind(tag_map, metric) == "instant":
        # saldos que el 10-K no etiquetó y el 10-Q siguiente sí trae como comparativo
        # del cierre fiscal (ej. acciones preferentes de PG)
        covered = {o.get("end") for o in annual}
        year_ends = {o["end"] for o in _raw_observations(company_facts, "total_assets", tag_map) if o.get("form") == "10-K"}
        annual += [o for o in observations if o.get("form") == "10-Q" and o.get("end") in year_ends - covered]
    observations = [o for o in annual if _is_full_year_duration(o.get("start"), o.get("end"))]
    if as_of is not None:
        observations = [o for o in observations if o.get("filed") and o["filed"] <= as_of]

    rows: list[dict] = []
    seen_keys: set[tuple] = set()
    for obs in _dedupe(observations, tag_map, metric):
        end = obs.get("end")
        key = (obs.get("start"), end)
        if key in seen_keys or not end:
            continue
        seen_keys.add(key)
        rows.append(
            {
                "fiscal_year": fiscal_year_of(end),
                "form": obs.get("form"),
                "start": obs.get("start"),
                "end": end,
                "filed": obs.get("filed"),
                "val": obs.get("val"),
                "tag": obs.get("tag"),
                "priority": obs.get("priority", 0),
            }
        )

    return pd.DataFrame(rows)


def annual_rows(
    company_facts: dict, metric: str, tag_map: dict, as_of: str | None = None
) -> pd.DataFrame:
    """Una fila por año fiscal de un metric (con end, filed, val y tag elegidos)."""
    df = extract_metric(company_facts, metric, tag_map, as_of=as_of)
    if df.empty:
        return df
    if as_of is not None:
        df = df[df["end"] <= as_of]
    # dos cierres casi iguales del mismo año (ej. DE 2015-10-31 y 2015-11-01,
    # según el filing): manda la prioridad del tag y luego el filing más reciente
    return (
        df.sort_values(["priority", "filed"], ascending=[False, True])
        .drop_duplicates(subset=["fiscal_year"], keep="last")
        .sort_values("fiscal_year")
    )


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
        annual = annual_rows(company_facts, metric, tag_map, as_of=as_of)
        if annual.empty:
            continue
        series[metric] = annual.set_index("fiscal_year")["val"]

    table = pd.DataFrame(series).sort_index()
    table.index.name = "fiscal_year"

    # un gasto con signo negativo es un signo mal etiquetado o un reverso: pasa a
    # desconocido y no se rellena con otra etiqueta (DIS etiqueta su interés en negativo)
    rejected = {m: table[m] < 0 for m, spec in tag_map.items() if spec.get("non_negative") and m in table.columns}
    for metric, negative in rejected.items():
        table[metric] = table[metric].mask(negative)

    for metric, spec in tag_map.items():
        for component in spec.get("unknown_if_below", []):
            # un "total" menor que uno de sus componentes no es el total
            if metric in table.columns and component in table.columns:
                table[metric] = table[metric].mask(table[metric] < table[component])
        expressions = spec.get("derive_if_missing") or []
        for expression in [expressions] if isinstance(expressions, str) else expressions:
            derived = _derive(table, expression)
            if derived is None:
                continue
            # por fila, no por columna: un tag que existe solo en algunos años
            # no debe impedir derivar los demás
            table[metric] = table[metric].fillna(derived) if metric in table.columns else derived

    for metric, spec in tag_map.items():
        rule = spec.get("unknown_if_net")
        if rule and {metric, rule["net"], rule["income"]} <= set(table.columns):
            # igual al interés neto habiendo ingreso por intereses: no es el bruto
            is_net = (table[metric].abs() == table[rule["net"]].abs()) & (table[rule["income"]].fillna(0) != 0)
            table[metric] = table[metric].mask(is_net)

    for metric, spec in tag_map.items():
        if spec.get("non_negative") and metric in table.columns:
            derived_negative = table[metric] < 0
            rejected[metric] = rejected.get(metric, derived_negative) | derived_negative
            table[metric] = table[metric].mask(rejected[metric])
    table.attrs["rejected_sign"] = {m: [int(y) for y in mask.index[mask]] for m, mask in rejected.items() if mask.any()}

    return table


def _derive(table: pd.DataFrame, expression: str) -> pd.Series | None:
    """Evalúa "a - b - c?" o "a + b" ("?" = opcional: si falta, cuenta como 0)."""
    tokens = expression.split()
    result, sign = None, 1
    for token in tokens:
        if token in ("+", "-"):
            sign = 1 if token == "+" else -1
            continue
        optional = token.endswith("?")
        name = token.rstrip("?")
        if name not in table.columns:
            if optional:
                continue
            return None
        values = table[name].fillna(0) if optional else table[name]
        result = values if result is None else result + sign * values
    return result


MAX_FILING_LAG_DAYS = {"10-K": 150, "10-Q": 90}


def get_original_filing_events(
    company_facts: dict,
    forms: tuple[str, ...] = ("10-K",),
    tag_map: dict | None = None,
    anchor_metrics: tuple[str, ...] = ("net_income", "profit_loss", "net_income_available_to_common"),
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
    anchors = [o for metric in anchor_metrics for o in _raw_observations(company_facts, metric, tag_map)]
    for obs in anchors:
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
        for obs in _dedupe_best_by_period(instants):
            rows.append(
                {
                    "fiscal_year": fiscal_year_of(obs["end"]),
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
    for obs in _dedupe(discrete_quarters, tag_map, metric):
        rows.append(
            {
                "fiscal_year": fiscal_year_of(obs["end"]),
                "quarter": None,
                "start": obs["start"],
                "end": obs["end"],
                "filed": obs.get("filed"),
                "val": obs.get("val"),
                "source": "10-Q discrete",
            }
        )

    # Q4 derivado: total anual y acumulado de 9M deben compartir `start` Y tag;
    # mezclar tags (NetIncomeLoss con ProfitLoss) metería minoritarios en Q4.
    cumulative_by_key: dict[tuple, dict] = {}
    for obs in nine_month_cumulative:
        key = (obs["start"], obs["tag"])
        current = cumulative_by_key.get(key)
        if current is None or obs.get("filed", "") > current.get("filed", ""):
            cumulative_by_key[key] = obs

    for annual in _dedupe(annual_totals, tag_map, metric):
        cumulative = cumulative_by_key.get((annual["start"], annual["tag"]))
        if cumulative is None:
            continue
        rows.append(
            {
                "fiscal_year": fiscal_year_of(annual["end"]),
                "quarter": 4,
                "start": cumulative["end"],
                "end": annual["end"],
                "filed": annual.get("filed"),
                "val": derive_quarterly_from_cumulative(annual["val"], cumulative["val"]),
                "source": "10-K derived (FY - 9M)",
            }
        )

    table = pd.DataFrame(rows)
    if table.empty:
        return table
    table = table.drop_duplicates(subset=["end"], keep="last").sort_values("end").reset_index(drop=True)
    # mismo trimestre con cierre corrido unos días según el filing (DE, YUM):
    # sin colapsarlo, el TTM lo sumaría dos veces
    gap = pd.to_datetime(table["end"]).diff().dt.days
    group = (gap.isna() | (gap > 7)).cumsum()
    keep = table.groupby(group)["filed"].transform("max") == table["filed"]
    table = table[keep].groupby(group[keep]).tail(1).reset_index(drop=True)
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

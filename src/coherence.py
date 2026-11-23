"""Chequeos de coherencia contable: MARCAN cifras que no cuadran, no las corrigen.

- balance: activos = pasivos + patrimonio total + minoritarios redimibles.
- utilidad bruta = ingresos − costo.
- flujo libre = flujo operativo − CapEx.
- salto extremo entre años consecutivos (y si cambió la etiqueta XBRL usada).

Cuando el motor derivó una de las cifras con esa misma identidad, la igualdad se
cumple por construcción: se informa "not independent", no "ok". El flujo libre
siempre se calcula así: ese chequeo solo detecta un error interno del cálculo.
"""
from __future__ import annotations

import pandas as pd

from src import metrics
from src.normalizer import annual_rows, build_annual_table, load_tag_map

TOLERANCE = 0.001  # 0.1% de activos o de ingresos: cubre el redondeo
STABLE_FACTOR, VOLATILE_FACTOR = 2.0, 4.0
JUMP_FACTORS = {
    **dict.fromkeys(["revenue", "cost_of_revenue", "gross_profit", "sga_expense", "research_and_development",
                     "total_assets", "total_liabilities"], STABLE_FACTOR),
    **dict.fromkeys(["depreciation_and_amortization", "interest_expense", "operating_income", "net_income", "long_term_debt",
                     "stockholders_equity", "capex", "operating_cash_flow"], VOLATILE_FACTOR),
}
COLUMNS = ["fiscal_year", "check", "result", "figures", "detail"]


def _value(table: pd.DataFrame, field: str, fy: int):
    v = table[field].get(fy) if field in table.columns else None
    return None if v is None or pd.isna(v) else float(v)


def _source_tags(facts: dict, tag_map: dict, fields) -> dict[str, dict[int, str]]:
    out = {}
    for field in fields:
        rows = annual_rows(facts, field, tag_map)
        out[field] = {} if rows.empty else dict(zip(rows["fiscal_year"], rows["tag"]))
    return out


def _identity(fy, check, figures, left, right, scale, reported: bool, text: str) -> dict:
    if left is None or right is None or not scale:
        return {"fiscal_year": fy, "check": check, "result": "no data", "figures": figures, "detail": ""}
    if not reported:
        return {"fiscal_year": fy, "check": check, "result": "not independent", "figures": figures, "detail": "a figure is derived from this identity"}
    gap = left - right
    result = "ok" if abs(gap) <= TOLERANCE * abs(scale) else "FAIL"
    detail = "" if result == "ok" else f"{text}: {left / 1e6:,.1f} vs {right / 1e6:,.1f} million (gap {gap / scale:+.1%})"
    return {"fiscal_year": fy, "check": check, "result": result, "figures": figures, "detail": detail}


def check_coherence(facts: dict, table: pd.DataFrame | None = None, tag_map: dict | None = None) -> pd.DataFrame:
    """Una fila por chequeo y año. `figures` = cifras implicadas, separadas por ';'."""
    tag_map = tag_map or load_tag_map()
    table = build_annual_table(facts, tag_map) if table is None else table
    tags = _source_tags(facts, tag_map, [*JUMP_FACTORS, "total_equity_incl_nci"])
    rows: list[dict] = []
    for fy in table.index:
        get = lambda field: _value(table, field, fy)
        assets, liabilities, equity = get("total_assets"), get("total_liabilities"), get("total_equity_incl_nci")
        total = None if liabilities is None or equity is None else liabilities + equity + (get("redeemable_nci") or 0.0)
        rows.append(_identity(fy, "assets = liabilities + equity", "total_assets;total_liabilities;stockholders_equity", assets, total, assets,
                              fy in tags["total_liabilities"], "assets vs liabilities + equity"))
        revenue, cost, gross = get("revenue"), get("cost_of_revenue"), get("gross_profit")
        rows.append(_identity(fy, "gross profit = revenue - cost", "gross_profit;revenue;cost_of_revenue", gross,
                              None if revenue is None or cost is None else revenue - cost, revenue,
                              fy in tags["gross_profit"], "gross profit vs revenue - cost"))
        ocf, capex, fcf = get("operating_cash_flow"), get("capex"), metrics.free_cash_flow(table.loc[fy])
        rows.append(_identity(fy, "free cash flow = operating cash flow - capex", "operating_cash_flow;capex",
                              None if fcf is None or pd.isna(fcf) else fcf, None if ocf is None or capex is None else ocf - capex, ocf, True,
                              "free cash flow vs operating cash flow - capex"))
        for field, factor in JUMP_FACTORS.items():
            now, before = get(field), _value(table, field, fy - 1) if fy - 1 in table.index else None
            if now is None or before is None or now <= 0 or before <= 0:
                continue
            ratio = now / before
            if max(ratio, 1 / ratio) < factor:
                continue
            a, b = tags[field].get(fy - 1, "derived"), tags[field].get(fy, "derived")
            change = f"; XBRL tag changed from {a} to {b}" if a != b else ""
            rows.append({"fiscal_year": fy, "check": "extreme year-over-year change", "result": "FAIL", "figures": field,
                         "detail": f"{field.replace('_', ' ')} went from {before / 1e6:,.1f} to {now / 1e6:,.1f} million (x{ratio:.2f}){change}"})
    out = pd.DataFrame(rows, columns=COLUMNS)
    return out


def failures(checks: pd.DataFrame, fiscal_year: int | None = None) -> pd.DataFrame:
    bad = checks[checks["result"] == "FAIL"]
    return bad if fiscal_year is None else bad[bad["fiscal_year"] == fiscal_year]

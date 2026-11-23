"""Calcula las métricas de Buffett (márgenes, ROE, D/E, años para pagar deuda,
CapEx/NI, FCF, etc.) a partir de una tabla normalizada (anual o TTM).

Cada función toma una fila (pandas Series) con los campos crudos del
normalizer y devuelve un float, o `None` si no se puede calcular (falta un
campo o el denominador es cero). Ninguna función lanza excepción por un
dato faltante o un denominador cero: eso rompería el pipeline para una sola
empresa con un tag faltante.
"""
from __future__ import annotations

import functools
import json
from pathlib import Path

import pandas as pd

RANGES_PATH = Path(__file__).resolve().parent.parent / "config" / "plausible_ranges.json"


@functools.lru_cache(maxsize=1)
def load_plausible_ranges() -> dict:
    data = json.loads(RANGES_PATH.read_text(encoding="utf-8"))
    return {k: v for k, v in data.items() if not k.startswith("_")}


def implausible_reason(metric_key: str, row: pd.Series, value) -> str | None:
    """Por qué una razón calculada no es plausible (texto en inglés para el reporte), o None."""
    spec = load_plausible_ranges().get(metric_key)
    if spec is None or value is None or pd.isna(value):
        return None
    if _get(row, spec["denominator"]) <= 0:
        return f"{spec['denominator'].replace('_', ' ')} is not positive, so the ratio is not meaningful"
    if not spec["min"] <= value <= spec["max"]:
        return f"computed value {value:,.2f} is outside the plausible range [{spec['min']}, {spec['max']}]"
    return None


def _plausible(metric_key: str, func):
    """La métrica, o None si el resultado no es plausible."""

    @functools.wraps(func)
    def wrapped(row: pd.Series) -> float | None:
        value = func(row)
        return None if implausible_reason(metric_key, row, value) else value

    wrapped.raw = func
    return wrapped


def _safe_div(numerator, denominator) -> float | None:
    if numerator is None or denominator is None:
        return None
    try:
        if pd.isna(numerator) or pd.isna(denominator):
            return None
    except (TypeError, ValueError):
        pass
    if denominator == 0:
        return None
    return numerator / denominator


def _get(row: pd.Series, field: str):
    return row.get(field) if field in row.index else None


# --- Income Statement -------------------------------------------------------

def gross_profit_margin(row: pd.Series) -> float | None:
    return _safe_div(_get(row, "gross_profit"), _get(row, "revenue"))


def sga_pct_of_gross_profit(row: pd.Series) -> float | None:
    return _safe_div(_get(row, "sga_expense"), _get(row, "gross_profit"))


def rnd_pct_of_gross_profit(row: pd.Series) -> float | None:
    return _safe_div(_get(row, "research_and_development"), _get(row, "gross_profit"))


def depreciation_pct_of_gross_profit(row: pd.Series) -> float | None:
    return _safe_div(_get(row, "depreciation_and_amortization"), _get(row, "gross_profit"))


def interest_expense_pct_of_operating_income(row: pd.Series) -> float | None:
    return _safe_div(_get(row, "interest_expense"), _get(row, "operating_income"))


def net_profit_margin(row: pd.Series) -> float | None:
    return _safe_div(_get(row, "net_income"), _get(row, "revenue"))


def tax_check(row: pd.Series) -> float | None:
    """Income Tax Expense / Pre-Tax Income. Cerca de ~21% (tasa federal EE.UU.) es buena señal."""
    return _safe_div(_get(row, "income_tax_expense"), _get(row, "pretax_income"))


# --- Balance Sheet -----------------------------------------------------------

def current_ratio(row: pd.Series) -> float | None:
    return _safe_div(_get(row, "current_assets"), _get(row, "current_liabilities"))


def net_receivables_pct_of_revenue(row: pd.Series) -> float | None:
    return _safe_div(_get(row, "receivables_net"), _get(row, "revenue"))


def return_on_assets(row: pd.Series) -> float | None:
    return _safe_div(_get(row, "net_income"), _get(row, "total_assets"))


def long_term_debt_years_to_pay(row: pd.Series) -> float | None:
    """Años de utilidad neta que tomaría pagar toda la deuda de largo plazo."""
    return _safe_div(_get(row, "long_term_debt"), _get(row, "net_income"))


def total_debt_to_equity(row: pd.Series) -> float | None:
    """Total Liabilities / Shareholders' Equity.

    OJO (ver guía): una empresa con muchas recompras puede mostrar equity
    muy bajo o negativo y un ratio absurdo. Esta función no corrige por
    Treasury Stock; el scorer (Fase 3) debe interpretar este caso con cuidado.
    """
    return _safe_div(_get(row, "total_liabilities"), _get(row, "stockholders_equity"))


def return_on_equity(row: pd.Series) -> float | None:
    return _safe_div(_get(row, "net_income"), _get(row, "stockholders_equity"))


# --- Cash Flow ----------------------------------------------------------------

def capex_pct_of_net_earnings(row: pd.Series) -> float | None:
    return _safe_div(_get(row, "capex"), _get(row, "net_income"))


def free_cash_flow(row: pd.Series) -> float | None:
    ocf = _get(row, "operating_cash_flow")
    capex = _get(row, "capex")
    if ocf is None or capex is None:
        return None
    try:
        if pd.isna(ocf) or pd.isna(capex):
            return None
    except (TypeError, ValueError):
        pass
    return ocf - capex


def operating_cf_to_net_income(row: pd.Series) -> float | None:
    """Operating Cash Flow / Net Income. La prueba de que la utilidad es dinero real."""
    return _safe_div(_get(row, "operating_cash_flow"), _get(row, "net_income"))


METRIC_FUNCTIONS = {
    "gross_profit_margin": gross_profit_margin,
    "sga_pct_of_gross_profit": sga_pct_of_gross_profit,
    "rnd_pct_of_gross_profit": rnd_pct_of_gross_profit,
    "depreciation_pct_of_gross_profit": depreciation_pct_of_gross_profit,
    "interest_expense_pct_of_operating_income": interest_expense_pct_of_operating_income,
    "net_profit_margin": net_profit_margin,
    "tax_check": tax_check,
    "current_ratio": current_ratio,
    "net_receivables_pct_of_revenue": net_receivables_pct_of_revenue,
    "return_on_assets": return_on_assets,
    "long_term_debt_years_to_pay": long_term_debt_years_to_pay,
    "total_debt_to_equity": total_debt_to_equity,
    "return_on_equity": return_on_equity,
    "capex_pct_of_net_earnings": capex_pct_of_net_earnings,
    "free_cash_flow": free_cash_flow,
    "operating_cf_to_net_income": operating_cf_to_net_income,
}
METRIC_FUNCTIONS = {key: _plausible(key, func) for key, func in METRIC_FUNCTIONS.items()}

# cifras de entrada de las 14 métricas del checklist
METRIC_INPUTS = {
    "gross_profit_margin": ("gross_profit", "revenue"),
    "sga_pct_of_gross_profit": ("sga_expense", "gross_profit"),
    "rnd_pct_of_gross_profit": ("research_and_development", "gross_profit"),
    "depreciation_pct_of_gross_profit": ("depreciation_and_amortization", "gross_profit"),
    "interest_expense_pct_of_operating_income": ("interest_expense", "operating_income"),
    "net_profit_margin": ("net_income", "revenue"),
    "long_term_debt_years_to_pay": ("long_term_debt", "net_income"),
    "total_debt_to_equity": ("total_liabilities", "stockholders_equity"),
    "return_on_equity": ("net_income", "stockholders_equity"),
    "return_on_assets": ("net_income", "total_assets"),
    "preferred_stock_value": ("preferred_stock_value",),
    "capex_pct_of_net_earnings": ("capex", "net_income"),
    "free_cash_flow": ("operating_cash_flow", "capex"),
    "operating_cf_to_net_income": ("operating_cash_flow", "net_income"),
}


def compute_all_metrics(table: pd.DataFrame) -> pd.DataFrame:
    """Aplica todas las métricas a cada fila (periodo) de una tabla normalizada.

    `table` puede ser la tabla anual de `normalizer.build_annual_table()`
    o una tabla TTM con las mismas columnas crudas por periodo.
    """
    result = pd.DataFrame(index=table.index)
    for name, func in METRIC_FUNCTIONS.items():
        result[name] = table.apply(func, axis=1)
    return result

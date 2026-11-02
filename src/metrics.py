"""Calcula las métricas de Buffett (márgenes, ROE, D/E, años para pagar deuda,
CapEx/NI, FCF, etc.) a partir de una tabla normalizada (anual o TTM).

Cada función toma una fila (pandas Series) con los campos crudos del
normalizer y devuelve un float, o `None` si no se puede calcular (falta un
campo o el denominador es cero). Ninguna función lanza excepción por un
dato faltante o un denominador cero: eso rompería el pipeline para una sola
empresa con un tag faltante.
"""
from __future__ import annotations

import pandas as pd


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


def compute_all_metrics(table: pd.DataFrame) -> pd.DataFrame:
    """Aplica todas las métricas a cada fila (periodo) de una tabla normalizada.

    `table` puede ser la tabla anual de `normalizer.build_annual_table()`
    o una tabla TTM con las mismas columnas crudas por periodo.
    """
    result = pd.DataFrame(index=table.index)
    for name, func in METRIC_FUNCTIONS.items():
        result[name] = table.apply(func, axis=1)
    return result

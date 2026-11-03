"""Señales de alerta de la hoja "🚩 Red Flags" de la guía que NO forman
parte del checklist de 14 métricas (src/scorer.py) porque necesitan
tendencia multi-año (src/windows.py) o datos de precio (src/prices.py),
en vez de un solo periodo.

Cada `check_*` devuelve `None` si la señal no se activa, o un dict
{"flag", "severity", "detail"} si sí. `scan_red_flags` corre todos los
checks disponibles y devuelve solo los que se activaron.
"""
from __future__ import annotations

import pandas as pd

from src.prices import PriceProvider

RECENT_YEARS_LOOKBACK = 5


def _recent(series: pd.Series, n: int) -> pd.Series:
    return series.dropna().tail(n)


def check_eps_consistency(eps: pd.Series, window: int = 10, max_down_fraction: float = 0.3) -> dict | None:
    """EPS que sube y baja sin patrón: Buffett lo considera el indicador más
    claro de que NO hay ventaja competitiva."""
    series = _recent(eps, window)
    if len(series) < 4:
        return None
    diffs = series.diff().dropna()
    if diffs.empty:
        return None
    down_fraction = (diffs < 0).sum() / len(diffs)
    if down_fraction > max_down_fraction:
        return {
            "flag": "eps_no_clear_pattern",
            "severity": "red",
            "detail": (
                f"Diluted EPS declined in {int((diffs < 0).sum())} of the last {len(diffs)} "
                f"years ({down_fraction:.0%}) — no clear 10-year pattern."
            ),
        }
    return None


def check_retained_earnings_trend(retained_earnings: pd.Series, window: int = 10) -> dict | None:
    """Retained Earnings planas, cayendo o negativas = no se está acumulando valor."""
    series = _recent(retained_earnings, window)
    if len(series) < 2:
        return None
    if series.iloc[-1] <= 0:
        return {
            "flag": "retained_earnings_negative",
            "severity": "red",
            "detail": f"Retained Earnings is zero or negative (${series.iloc[-1]:,.0f}).",
        }
    if series.iloc[-1] <= series.iloc[0]:
        return {
            "flag": "retained_earnings_flat_or_declining",
            "severity": "yellow",
            "detail": (
                f"Retained Earnings has not grown over the last {len(series)} years "
                f"(${series.iloc[0]:,.0f} -> ${series.iloc[-1]:,.0f})."
            ),
        }
    return None


def check_ocf_less_than_net_income(table: pd.DataFrame, lookback: int = RECENT_YEARS_LOOKBACK) -> dict | None:
    """OCF menor que Net Income, año tras año: la utilidad reportada no se
    convierte en efectivo real (ventas a crédito no cobradas, inventario que no se mueve)."""
    if "operating_cash_flow" not in table.columns or "net_income" not in table.columns:
        return None
    recent = table[["operating_cash_flow", "net_income"]].dropna().tail(lookback)
    if recent.empty:
        return None
    shortfall_years = (recent["operating_cash_flow"] < recent["net_income"]).sum()
    if shortfall_years >= 2:
        return {
            "flag": "operating_cf_below_net_income",
            "severity": "red",
            "detail": (
                f"Operating Cash Flow was below Net Income in {int(shortfall_years)} of the "
                f"last {len(recent)} years."
            ),
        }
    return None


def check_investing_cf_positive(table: pd.DataFrame, lookback: int = RECENT_YEARS_LOOKBACK) -> dict | None:
    """Cash Flow from Investing positivo de forma recurrente: liquidación lenta disfrazada."""
    if "investing_cash_flow" not in table.columns:
        return None
    recent = table["investing_cash_flow"].dropna().tail(lookback)
    if recent.empty:
        return None
    positive_years = (recent > 0).sum()
    if positive_years >= 2:
        return {
            "flag": "investing_cf_recurring_positive",
            "severity": "red",
            "detail": (
                f"Cash Flow from Investing was positive in {int(positive_years)} of the last "
                f"{len(recent)} years — the company may be selling assets to generate cash."
            ),
        }
    return None


def check_recurring_stock_issuance(table: pd.DataFrame, lookback: int = RECENT_YEARS_LOOKBACK) -> dict | None:
    """Emisión constante de acciones nuevas: diluye al accionista existente.

    Se compara contra las recompras (`stock_repurchases`) para medir
    DILUCIÓN NETA, no solo el monto bruto de `stock_issuance_proceeds`
    (que casi siempre es > 0 por el ejercicio rutinario de opciones de
    empleados, incluso en empresas que recompran mucho más de lo que emiten,
    como KO o MSFT — eso no es la señal de debilidad que describe la guía).
    """
    if "stock_issuance_proceeds" not in table.columns:
        return None
    issuance = table["stock_issuance_proceeds"].fillna(0)
    repurchases = table.get("stock_repurchases", pd.Series(0, index=table.index)).fillna(0)
    net_issuance = (issuance - repurchases).tail(lookback)
    if net_issuance.empty:
        return None
    net_issuance_years = (net_issuance > 0).sum()
    if net_issuance_years >= 2:
        return {
            "flag": "recurring_stock_issuance",
            "severity": "yellow",
            "detail": (
                f"The company issued more stock than it repurchased (net dilution) in "
                f"{int(net_issuance_years)} of the last {len(net_issuance)} years."
            ),
        }
    return None


def check_goodwill_impairment(
    table: pd.DataFrame, lookback: int = 3, materiality_pct_of_net_income: float = 0.01
) -> dict | None:
    """Impairment of Goodwill: la empresa admite que pagó de más por una adquisición.

    Se exige materialidad (por default, >1% del Net Income de ese año) para
    no disparar la alerta con ajustes contables de redondeo — KO reporta
    impairments de $6-14M frente a ~$10,000M de utilidad neta, que no es lo
    que la guía describe ("management destruyendo dinero de los accionistas").
    """
    if "goodwill_impairment" not in table.columns:
        return None
    recent = table[["goodwill_impairment", "net_income"]].dropna().tail(lookback)
    if recent.empty:
        return None
    material = recent[
        (recent["goodwill_impairment"] != 0)
        & (recent["net_income"] != 0)
        & ((recent["goodwill_impairment"].abs() / recent["net_income"].abs()) > materiality_pct_of_net_income)
    ]
    if material.empty:
        return None
    return {
        "flag": "goodwill_impairment",
        "severity": "red" if len(material) > 1 else "yellow",
        "detail": (
            f"Material goodwill impairment recorded in {len(material)} of the last "
            f"{lookback} years (>{materiality_pct_of_net_income:.0%} of that year's Net Income)."
        ),
    }


def check_gain_on_sale_inflation(row: pd.Series, threshold: float = 0.10) -> dict | None:
    """Net Income inflado por venta de activos: ganancia que no se repite."""
    gain = row.get("gain_on_sale_of_assets")
    net_income = row.get("net_income")
    if gain is None or net_income is None or pd.isna(gain) or pd.isna(net_income) or net_income == 0:
        return None
    if abs(gain) / abs(net_income) > threshold:
        return {
            "flag": "net_income_inflated_by_asset_sale",
            "severity": "yellow",
            "detail": (
                f"Gains on asset sales (${gain:,.0f}) are {abs(gain) / abs(net_income):.0%} of "
                "reported Net Income — a one-time gain that won't repeat."
            ),
        }
    return None


def check_pe_ratio(
    ticker: str,
    table: pd.DataFrame,
    price_provider: PriceProvider,
    pe_threshold: float = 40.0,
    vs_average_threshold: float = 1.5,
) -> dict | None:
    """P/E por encima de 40, o muy por encima de su propio promedio de 10 años."""
    if "eps_diluted" not in table.columns or table.empty:
        return None

    current_price = price_provider.get_current_price(ticker)
    latest_eps = table["eps_diluted"].dropna()
    if current_price is None or latest_eps.empty or latest_eps.iloc[-1] <= 0:
        return None

    current_pe = current_price / latest_eps.iloc[-1]

    historical_pe = []
    for fiscal_year, eps_value in latest_eps.tail(10).items():
        if eps_value <= 0:
            continue
        year_end = pd.Timestamp(year=int(fiscal_year), month=12, day=31)
        price_then = price_provider.get_price_near(ticker, year_end.date(), window_days=20)
        if price_then is not None:
            historical_pe.append(price_then / eps_value)

    average_pe = sum(historical_pe) / len(historical_pe) if historical_pe else None

    if current_pe > pe_threshold:
        detail = f"Current P/E ({current_pe:.1f}) is above the guide's sell-side-caution threshold of 40."
        if average_pe:
            detail += f" 10-year average P/E is {average_pe:.1f}."
        return {"flag": "pe_above_40", "severity": "red", "detail": detail}

    if average_pe and current_pe > average_pe * vs_average_threshold:
        return {
            "flag": "pe_above_own_10y_average",
            "severity": "yellow",
            "detail": (
                f"Current P/E ({current_pe:.1f}) is {current_pe / average_pe:.1f}x the company's "
                f"own 10-year average P/E ({average_pe:.1f})."
            ),
        }
    return None


def scan_red_flags(
    ticker: str,
    table: pd.DataFrame,
    price_provider: PriceProvider | None = None,
) -> list[dict]:
    """Corre todos los red flags disponibles y devuelve solo los que se activaron."""
    flags: list[dict] = []
    if table.empty:
        return flags

    latest_row = table.iloc[-1]

    checks = []
    if "eps_diluted" in table.columns:
        checks.append(check_eps_consistency(table["eps_diluted"]))
    if "retained_earnings" in table.columns:
        checks.append(check_retained_earnings_trend(table["retained_earnings"]))
    checks.append(check_ocf_less_than_net_income(table))
    checks.append(check_investing_cf_positive(table))
    checks.append(check_recurring_stock_issuance(table))
    checks.append(check_goodwill_impairment(table))
    checks.append(check_gain_on_sale_inflation(latest_row))

    if price_provider is not None:
        try:
            checks.append(check_pe_ratio(ticker, table, price_provider))
        except Exception:
            pass

    return [c for c in checks if c is not None]

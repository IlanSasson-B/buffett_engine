"""Construye la matriz de features/target para la Capa 2 (Target A).

Target A (brief §6.1, "fundamentos duraderos"): label = 1 si la empresa
mantiene ROE >= 15% Y Gross Margin >= 40% durante los PRÓXIMOS 3 años
fiscales. Se usa solo para depurar el pipeline (parcialmente circular,
predice casi las mismas métricas de entrada) — Target B (retorno con
precios) es la prueba real, y queda para una fase posterior.

Dos variantes de features, para medir el sesgo de look-ahead (pedido por
el usuario):
- `as_of_correct=False` ("naive"): usa siempre el valor MÁS RECIENTE
  reportado para cada año fiscal (lo que ya hacía normalizer.py en Fases
  1-5) — puede filtrar reexpresiones futuras hacia atrás en el tiempo.
- `as_of_correct=True`: usa solo los datos que eran públicos en la fecha
  del 10-K ORIGINAL de ese año fiscal (normalizer.get_original_filing_dates
  + build_annual_table(..., as_of=...)).

El target SIEMPRE se calcula con los datos más recientes (ground truth real
de lo que pasó), en ambas variantes — eso no es fuga de información: el
target no es un input del modelo.
"""
from __future__ import annotations

import pandas as pd

from src import metrics
from src.normalizer import build_annual_table, get_original_filing_dates, load_tag_map

ROE_THRESHOLD = 0.15
GROSS_MARGIN_THRESHOLD = 0.40
YEARS_AHEAD = 3

FEATURE_METRICS = list(metrics.METRIC_FUNCTIONS.keys())


def build_target_a_labels(
    table: pd.DataFrame,
    roe_threshold: float = ROE_THRESHOLD,
    margin_threshold: float = GROSS_MARGIN_THRESHOLD,
    years_ahead: int = YEARS_AHEAD,
) -> pd.Series:
    """Label por año fiscal: 1 si ROE y Gross Margin superan el umbral en
    CADA UNO de los próximos `years_ahead` años; 0 si no; NaN si no hay
    suficientes años futuros en la tabla para decidir.
    """
    roe = table.apply(metrics.return_on_equity, axis=1)
    margin = table.apply(metrics.gross_profit_margin, axis=1)
    meets_bar = (roe >= roe_threshold) & (margin >= margin_threshold)

    labels = {}
    years = sorted(table.index)
    for fy in years:
        future_years = [fy + i for i in range(1, years_ahead + 1)]
        if not all(y in meets_bar.index for y in future_years):
            labels[fy] = float("nan")
            continue
        future_values = meets_bar.loc[future_years]
        if future_values.isna().any():
            labels[fy] = float("nan")
        else:
            labels[fy] = float(bool(future_values.all()))

    return pd.Series(labels, name="target_a").sort_index()


def _feature_row(row: pd.Series) -> dict:
    return {m: metrics.METRIC_FUNCTIONS[m](row) for m in FEATURE_METRICS}


def build_company_dataset(
    ticker: str,
    company_facts: dict,
    as_of_correct: bool,
    tag_map: dict | None = None,
) -> pd.DataFrame:
    """Dataset de un ticker: una fila por año fiscal con label definida."""
    tag_map = tag_map or load_tag_map()

    naive_table = build_annual_table(company_facts, tag_map)
    if naive_table.empty:
        return pd.DataFrame()

    labels = build_target_a_labels(naive_table)
    valid_years = labels.dropna().index

    filing_dates = get_original_filing_dates(company_facts, tag_map) if as_of_correct else None

    rows = []
    for fy in valid_years:
        if as_of_correct:
            as_of_date = filing_dates.get(fy) if filing_dates is not None else None
            if as_of_date is None:
                continue
            row_table = build_annual_table(company_facts, tag_map, as_of=as_of_date)
            if fy not in row_table.index:
                continue
            row = row_table.loc[fy]
        else:
            row = naive_table.loc[fy]

        features = _feature_row(row)
        rows.append({"ticker": ticker, "fiscal_year": int(fy), **features, "target_a": labels[fy]})

    return pd.DataFrame(rows)


def build_dataset(
    tickers: list[str],
    edgar_client,
    as_of_correct: bool,
    tag_map: dict | None = None,
) -> pd.DataFrame:
    """Dataset completo (todos los tickers), una fila por empresa-año."""
    tag_map = tag_map or load_tag_map()
    frames = []
    for ticker in tickers:
        try:
            facts = edgar_client.get_company_facts(ticker)
        except Exception:
            continue
        company_df = build_company_dataset(ticker, facts, as_of_correct, tag_map)
        if not company_df.empty:
            frames.append(company_df)

    if not frames:
        return pd.DataFrame(columns=["ticker", "fiscal_year", *FEATURE_METRICS, "target_a"])

    return pd.concat(frames, ignore_index=True)

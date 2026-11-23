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
  del 10-K ORIGINAL de ese año fiscal (normalizer.get_original_filing_events
  + build_annual_table(..., as_of=...)).

El target SIEMPRE se calcula con los datos más recientes (ground truth real
de lo que pasó), en ambas variantes — eso no es fuga de información: el
target no es un input del modelo.
"""
from __future__ import annotations

import pandas as pd

from src import metrics
from src.normalizer import build_annual_table, fiscal_year_of, get_original_filing_events, load_tag_map

ROE_THRESHOLD = 0.15
GROSS_MARGIN_THRESHOLD = 0.40
YEARS_AHEAD = 3

LAST_KNOWN_LABEL = "last_known_label"
FEATURE_METRICS = list(metrics.METRIC_FUNCTIONS.keys())


def build_target_a_labels(
    table: pd.DataFrame,
    roe_threshold: float = ROE_THRESHOLD,
    margin_threshold: float = GROSS_MARGIN_THRESHOLD,
    years_ahead: int = YEARS_AHEAD,
) -> pd.Series:
    """Label por año fiscal: 1 si ROE y Gross Margin superan el umbral en
    CADA UNO de los próximos `years_ahead` años; 0 si no. NaN (se excluye) si
    falta cualquier ROE o margen de esos años: un dato faltante no es un fallo.
    """
    roe = table.apply(metrics.return_on_equity, axis=1).astype(float)
    margin = table.apply(metrics.gross_profit_margin, axis=1).astype(float)

    labels = {}
    for fy in sorted(table.index):
        future = [fy + i for i in range(1, years_ahead + 1)]
        if not all(y in table.index for y in future) or roe[future].isna().any() or margin[future].isna().any():
            labels[fy] = float("nan")
            continue
        labels[fy] = float(((roe[future] >= roe_threshold) & (margin[future] >= margin_threshold)).all())

    return pd.Series(labels, name="target_a", dtype=float).sort_index()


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

    filing_dates: dict[int, str] = {}
    for event in get_original_filing_events(company_facts, ("10-K",), tag_map).itertuples():
        filing_dates.setdefault(fiscal_year_of(event.period_end), event.filed)

    rows = []
    for fy in valid_years:
        # en ambas variantes: sin 10-K original oportuno en XBRL no hay fecha as-of real
        if fy not in filing_dates:
            continue
        if as_of_correct:
            row_table = build_annual_table(company_facts, tag_map, as_of=filing_dates[fy])
            if fy not in row_table.index:
                continue
            row = row_table.loc[fy]
        else:
            row = naive_table.loc[fy]

        rows.append(
            {
                "ticker": ticker,
                "fiscal_year": int(fy),
                **_feature_row(row),
                "target_a": labels[fy],
                # la última etiqueta ya conocida: la de fy-3 cubre fy-2..fy. La de
                # fy-1 cubriría fy+1 y fy+2, que aún no ocurren (fuga).
                LAST_KNOWN_LABEL: labels.get(fy - YEARS_AHEAD, float("nan")),
            }
        )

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
        company_df = build_company_dataset(ticker, edgar_client.get_company_facts(ticker), as_of_correct, tag_map)
        if not company_df.empty:
            frames.append(company_df)

    if not frames:
        return pd.DataFrame(columns=["ticker", "fiscal_year", *FEATURE_METRICS, "target_a", LAST_KNOWN_LABEL])
    return pd.concat(frames, ignore_index=True)

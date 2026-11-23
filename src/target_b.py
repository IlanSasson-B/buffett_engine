"""Target B de la Capa 2 (brief §6.1, §11): retorno total futuro en exceso
del S&P 500, etiquetado por terciles dentro de cada cohorte de entrada.

Definiciones fijadas en docs/phase7_preregistration.md (antes de entrenar):
- Entrada: filing ORIGINAL del 10-K (o 10-Q) + 3 días; precio = primer día
  hábil en o después de esa fecha (si no hay en 10 días, se descarta).
- Salida: día real de compra + horizonte (12/36/60 meses), primer día hábil
  en o después (ver enmienda en docs/phase7_preregistration.md).
- Retorno total (Adj Close: splits + dividendos), empresa menos SPY.
- Label por tercil DENTRO de la cohorte (año de entrada si es anual,
  año-trimestre si es trimestral): 1 tercil superior, 0 inferior, NaN el medio.
- Features: métricas de la guía del último reporte anual conocido en la
  fecha de entrada (as-of-correct) + earnings yield E/P = EPS as-filed /
  precio realmente negociado (sin ajustar por splits posteriores).
"""
from __future__ import annotations

import pandas as pd

from src import metrics
from src.features import FEATURE_METRICS
from src.normalizer import build_annual_table, get_original_filing_events, load_tag_map
from src.prices import PriceProvider, first_on_or_after
from src.sectors import sector_for

PE_FEATURE = "earnings_yield"
HORIZONS_MONTHS = (12, 36, 60)
CADENCE_FORMS = {"annual": ("10-K",), "quarterly": ("10-K", "10-Q")}
BUFFER_DAYS = 3
MAX_PRICE_LAG_DAYS = 10
MIN_COHORT_SIZE = 9
BENCHMARK_TICKER = "SPY"


def cohort_label(entry_date: pd.Timestamp, cadence: str) -> str:
    if cadence == "annual":
        return str(entry_date.year)
    return f"{entry_date.year}Q{entry_date.quarter}"


def _as_of_features(
    ticker: str, facts: dict, filed: str, tag_map: dict, as_of_cache: dict
) -> tuple[dict, float | None, int | None]:
    key = (ticker, filed)
    if key not in as_of_cache:
        as_of_cache[key] = build_annual_table(facts, tag_map, as_of=filed)
    table = as_of_cache[key]
    if table.empty:
        return {}, None, None
    row = table.iloc[-1]
    ratios = {m: metrics.METRIC_FUNCTIONS[m](row) for m in FEATURE_METRICS}
    eps = row.get("eps_diluted") if "eps_diluted" in row.index else None
    return ratios, eps, int(table.index[-1])


def build_company_entries(
    ticker: str,
    facts: dict,
    prices: pd.DataFrame,
    benchmark: pd.DataFrame,
    cadence: str,
    horizons: tuple[int, ...] = HORIZONS_MONTHS,
    sector: str = "Other",
    tag_map: dict | None = None,
    as_of_cache: dict | None = None,
) -> list[dict]:
    """Todas las entradas de una empresa, una fila por (filing, horizonte)."""
    tag_map = tag_map or load_tag_map()
    as_of_cache = as_of_cache if as_of_cache is not None else {}
    if prices.empty or benchmark.empty:
        return []

    last_price_date = min(prices.index.max(), benchmark.index.max())
    events = get_original_filing_events(facts, forms=CADENCE_FORMS[cadence], tag_map=tag_map)

    rows: list[dict] = []
    seen_entry_dates: set = set()
    for event in events.itertuples(index=False):
        entry_target = pd.Timestamp(event.filed) + pd.Timedelta(days=BUFFER_DAYS)
        entry = first_on_or_after(prices["adj_close"], entry_target, MAX_PRICE_LAG_DAYS)
        bench_entry = first_on_or_after(benchmark["adj_close"], entry_target, MAX_PRICE_LAG_DAYS)
        if entry is None or bench_entry is None:
            continue
        entry_date, entry_adj = entry
        if entry_date in seen_entry_dates:
            continue
        seen_entry_dates.add(entry_date)

        ratios, eps, fundamentals_fy = _as_of_features(ticker, facts, event.filed, tag_map, as_of_cache)
        if fundamentals_fy is None:
            continue
        raw_entry_price = float(prices.loc[entry_date, "raw_close"])
        earnings_yield = (
            float(eps) / raw_entry_price
            if eps is not None and not pd.isna(eps) and raw_entry_price > 0
            else float("nan")
        )

        for horizon in horizons:
            # desde el día REAL de compra, para que toda ventana dure al menos `horizon`
            exit_target = entry_date + pd.DateOffset(months=horizon)
            if exit_target > last_price_date:
                continue
            exit_ = first_on_or_after(prices["adj_close"], exit_target, MAX_PRICE_LAG_DAYS)
            bench_exit = first_on_or_after(benchmark["adj_close"], exit_target, MAX_PRICE_LAG_DAYS)
            if exit_ is None or bench_exit is None:
                continue
            exit_date, exit_adj = exit_
            company_return = exit_adj / entry_adj - 1
            benchmark_return = bench_exit[1] / bench_entry[1] - 1
            rows.append(
                {
                    "ticker": ticker,
                    "sector": sector,
                    "cadence": cadence,
                    "horizon_months": horizon,
                    "period_end": event.period_end,
                    "form": event.form,
                    "filed": event.filed,
                    "entry_date": entry_date,
                    "exit_date": exit_date,
                    "entry_year": int(entry_date.year),
                    "cohort": cohort_label(entry_date, cadence),
                    "fundamentals_fy": fundamentals_fy,
                    "entry_price_raw": raw_entry_price,
                    "eps_diluted": eps,
                    "company_return": company_return,
                    "benchmark_return": benchmark_return,
                    "excess_return": company_return - benchmark_return,
                    **ratios,
                    PE_FEATURE: earnings_yield,
                }
            )
    return rows


def assign_cohort_terciles(df: pd.DataFrame, min_cohort_size: int = MIN_COHORT_SIZE) -> pd.DataFrame:
    """Tercil del retorno en exceso dentro de cada cohorte (1 arriba, 0 abajo, NaN medio).

    Se descartan cohortes con menos de `min_cohort_size` empresas. Agrega
    `cohort_pct` (percentil dentro de la cohorte) y `cohort_closed_date` (la
    última salida de la cohorte: el percentil solo es conocido desde ahí).
    """
    df = df.copy()
    sizes = df.groupby("cohort")["ticker"].transform("count")
    df = df[sizes >= min_cohort_size].copy()
    df["cohort_pct"] = df.groupby("cohort")["excess_return"].rank(pct=True, method="average")
    df["cohort_closed_date"] = df.groupby("cohort")["exit_date"].transform("max")
    df["label"] = float("nan")
    df.loc[df["cohort_pct"] > 2 / 3, "label"] = 1.0
    df.loc[df["cohort_pct"] <= 1 / 3, "label"] = 0.0
    return df


def add_last_known_pct(df: pd.DataFrame) -> pd.DataFrame:
    """Baseline "igual que la última vez": el percentil de cohorte más reciente
    de la misma empresa cuya cohorte COMPLETA ya había cerrado en la fecha de
    entrada (así el baseline no usa retornos de pares que aún no terminaban)."""
    df = df.sort_values(["ticker", "entry_date"]).copy()
    last_known = []
    for _, group in df.groupby("ticker", sort=False):
        closed = group[["cohort_closed_date", "cohort_pct"]].sort_values("cohort_closed_date")
        for entry_date in group["entry_date"]:
            known = closed[closed["cohort_closed_date"] <= entry_date]
            last_known.append(known["cohort_pct"].iloc[-1] if not known.empty else float("nan"))
    df["last_known_pct"] = last_known
    return df


def build_panel(
    tickers: list[str],
    edgar_client,
    price_provider: PriceProvider,
    cadence: str,
    horizons: tuple[int, ...] = HORIZONS_MONTHS,
    tag_map: dict | None = None,
    as_of_cache: dict | None = None,
) -> pd.DataFrame:
    """Todas las entradas de todas las empresas, para todos los horizontes."""
    tag_map = tag_map or load_tag_map()
    as_of_cache = as_of_cache if as_of_cache is not None else {}
    benchmark = price_provider.get_daily_history(BENCHMARK_TICKER)

    rows: list[dict] = []
    for ticker in tickers:
        facts = edgar_client.get_company_facts(ticker)
        prices = price_provider.get_daily_history(ticker)
        sector = sector_for(ticker, edgar_client.get_sic(ticker))
        entries = build_company_entries(
            ticker, facts, prices, benchmark, cadence, horizons, sector, tag_map, as_of_cache
        )
        if not entries:
            raise ValueError(f"{ticker}: no {cadence} entries — refusing to drop it silently")
        rows.extend(entries)
    return pd.DataFrame(rows)


def prepare_spec(panel: pd.DataFrame, horizon_months: int) -> pd.DataFrame:
    """Dataset de una especificación: un horizonte, con terciles y baseline.

    Conserva el tercil medio (label NaN) porque el baseline "última vez"
    también lo necesita; se descarta recién al modelar.
    """
    spec = panel[panel["horizon_months"] == horizon_months]
    if spec.empty:
        return spec.copy()
    spec = assign_cohort_terciles(spec)
    spec = add_last_known_pct(spec)
    return spec.reset_index(drop=True)

"""Piezas de la interfaz que no dependen de Streamlit: textos, tablas y gráficas."""
from __future__ import annotations

import math
from datetime import datetime

import plotly.graph_objects as go

from src.formatting import format_dollars
from src.report import DOLLAR_METRICS, PERCENTAGE_METRICS, YEARS_METRICS, format_metric_value, format_threshold
from src.scorer import INSUFFICIENT_DATA, MIN_METRICS_FOR_VERDICT
from src.version import REPORT_FORMAT, engine_version

EMOJI = {"green": "🟢", "yellow": "🟡", "red": "🔴", "unknown": "⚪", INSUFFICIENT_DATA: "⚪"}
WORDS = {"green": "Green", "yellow": "Yellow", "red": "Red", "unknown": "No data", INSUFFICIENT_DATA: "No verdict"}
VERDICT_MEANING = {
    "green": "Meets most of the guide's thresholds (75% of the points or more).",
    "yellow": "Meets part of the guide's thresholds (50% to 75% of the points).",
    "red": "Meets few of the guide's thresholds (under 50% of the points).",
    INSUFFICIENT_DATA: f"Not enough data: at least {MIN_METRICS_FOR_VERDICT} metrics with data are needed for a verdict.",
}
GROUPS = [("income_statement", "Income statement"), ("balance_sheet", "Balance sheet"), ("cash_flow", "Cash flow")]
CHECK_LABELS = {
    "assets = liabilities + equity": "Assets do not match liabilities plus equity",
    "gross profit = revenue - cost": "Gross profit does not match revenue minus cost",
    "free cash flow = operating cash flow - capex": "Free cash flow does not match its parts",
    "extreme year-over-year change": "Unusually large change from the year before",
}
MIN_PEERS = 5  # con menos pares el percentil no se muestra
LINE_COLOR, GOOD, CRITICAL = "#2a78d6", "#0ca30c", "#d03b3b"


def badge(rating: str) -> str:
    """Color y palabra: el color nunca va solo."""
    return f"{EMOJI.get(rating, '⚪')} {WORDS.get(rating, 'No data')}"


def plain(text: str) -> str:
    """Escapa lo que Streamlit leería como fórmula ($...$) o formato."""
    for char in ("\\", "$", "*", "_", "[", "]", "`", "~"):
        text = text.replace(char, "\\" + char)
    return text


def group_summary(metrics: list[dict]) -> str:
    counts = {r: sum(m["rating"] == r for m in metrics) for r in ("green", "yellow", "red", "unknown")}
    return " · ".join(f"{EMOJI[r]} {n} {WORDS[r].lower()}" for r, n in counts.items() if n)


def generated_text(generated_at: str) -> str:
    return datetime.fromisoformat(generated_at).strftime("%b %d, %Y %H:%M UTC")


def is_current_format(report: dict) -> bool:
    return report.get("report_format") == REPORT_FORMAT


def is_older_engine(version: str | None) -> bool:
    return version != engine_version()


def history_label(row: dict) -> str:
    old = " · older engine" if is_older_engine(row.get("engine_version")) else ""
    year = f" FY{row['fiscal_year']}" if row["fiscal_year"] else ""
    return f"{EMOJI.get(row['verdict'], '⚪')} {row['ticker']}{year} · {row['generated_at'][:10]}{old}"


def _signed(text: str, value: float) -> str:
    return f"+{text}" if value > 0 else text


def dollar_ticks(low: float, high: float, target: int = 4) -> list[float]:
    """Marcas redondas (1, 2 o 5 × 10^k) entre low y high."""
    raw = (high - low) / target
    base = 10 ** math.floor(math.log10(raw))
    step = next(m * base for m in (1, 2, 5, 10) if m * base >= raw)
    first = math.ceil(low / step)
    return [i * step for i in range(first, math.floor(high / step) + 1)]


def format_change(metric_key: str, change: float) -> str:
    if metric_key in PERCENTAGE_METRICS:
        return f"{change * 100:+.1f} points"
    if metric_key in DOLLAR_METRICS:
        return _signed(format_dollars(change), change)
    return f"{change:+.1f} years" if metric_key in YEARS_METRICS else f"{change:+.2f}x"


def trend_rows(metric: dict) -> list[dict]:
    """Una fila por ventana. Menos de dos valores = no hay evolución que mostrar."""
    better_up = metric["thresholds"]["direction"] == "higher_is_better"
    rows = []
    for name in ("10Y", "5Y", "1Y"):
        stats = metric["trend"].get(name)
        if not stats or stats["n_observations"] < 2:
            rows.append({"Window": name, "Years": "not enough data", "From": "", "To": "", "Change": "", "Direction": "", "Average": ""})
            continue
        change = stats["absolute_change"]
        rows.append({
            "Window": name,
            "Years": f"{stats['start_year']}–{stats['end_year']} ({stats['n_observations']} values)",
            "From": format_metric_value(metric["key"], stats["start"]),
            "To": format_metric_value(metric["key"], stats["end"]),
            "Change": format_change(metric["key"], change),
            "Direction": "No change" if change == 0 else "Better" if (change > 0) == better_up else "Worse",
            "Average": format_metric_value(metric["key"], stats["average"]),
        })
    return rows


def industry_text(metric: dict, compared: bool) -> str | None:
    """Con pocos pares el percentil no dice nada: se informa cuántos hubo y ya."""
    industry = metric.get("industry") or {}
    n = industry.get("n_peers") or 0
    if not n:
        return "Industry: no comparable peers with this figure." if compared else None
    names = ", ".join(industry.get("value_tickers", industry["peer_tickers"])[:5])
    if n < MIN_PEERS:
        return f"Industry: only {n} comparable peer{'s' if n > 1 else ''} with this figure ({names}), too few for a percentile."
    pct = industry.get("percentile")
    return f"Industry: {'no percentile' if pct is None else f'percentile {pct:.0f} of 100'} among {n} peers ({names})."


def no_chart_text(metric: dict) -> str:
    years = [y for y, v in (metric.get("history") or {}).items() if v is not None]
    return f"Zero in every year with data ({years[0]}–{years[-1]})." if years else "No yearly values for this metric."


def trend_chart(metric: dict) -> go.Figure | None:
    """Serie anual con las líneas de los umbrales aplicados; un año sin dato es un hueco."""
    history = metric.get("history") or {}
    if not any(history.values()):  # sin datos, o cero todos los años: no hay curva que ver
        return None
    first, last = min(map(int, history)), max(map(int, history))
    years = list(range(first, last + 1))
    values = [history.get(str(y)) for y in years]
    key = metric["key"]
    fig = go.Figure(go.Scatter(
        x=years, y=values, mode="lines+markers", connectgaps=False,
        line=dict(color=LINE_COLOR, width=2), marker=dict(size=8, color=LINE_COLOR),
        customdata=[format_metric_value(key, v) for v in values],
        hovertemplate="FY%{x}: %{customdata}<extra></extra>", showlegend=False,
    ))
    limits = metric["thresholds"]
    lines = [("Green", limits["green"], GOOD)]
    if limits["red"] is not None and limits["red"] != limits["green"]:
        lines.append(("Red", limits["red"], CRITICAL))
    # etiquetas en el margen derecho, cada una hacia afuera de la zona amarilla:
    # no tapan la curva ni se enciman cuando los umbrales están cerca
    green_above = limits["direction"] == "higher_is_better"
    for word, level, color in lines:
        above = (word == "Green") == green_above
        fig.add_hline(y=level, line=dict(color=color, width=1.5, dash="dash"))
        fig.add_annotation(x=1.01, xref="paper", xanchor="left", y=level, yanchor="bottom" if above else "top",
                           text=f"{word} {format_threshold(key, level)}", showarrow=False, font=dict(size=11))
    shown = [v for v in values if v is not None] + [level for _, level, _ in lines]
    low, high = min(shown), max(shown)
    pad = (high - low) * 0.18 or abs(high) * 0.2 or 1.0
    yaxis = dict(range=[low - pad, high + pad], zeroline=False)
    if key in PERCENTAGE_METRICS:
        yaxis["tickformat"] = ".0%"
    elif key in DOLLAR_METRICS:
        ticks = dollar_ticks(low - pad, high + pad)
        yaxis.update(tickvals=ticks, ticktext=[format_dollars(t) for t in ticks])
    fig.update_layout(height=240, margin=dict(l=8, r=96, t=8, b=8), yaxis=yaxis,
                      xaxis=dict(tickmode="array", tickvals=years[::-2][::-1], tickformat="d", showgrid=False, range=[first - 0.4, last + 0.4]))
    return fig

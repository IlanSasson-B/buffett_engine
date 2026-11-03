"""Genera el reporte final: combina normalizer + metrics + windows + scorer +
industry + red_flags + explanations en una sola estructura, y la exporta a
JSON / Excel / HTML (brief, arquitectura §3). Nunca usa un LLM — todo el
texto sale de plantillas estáticas (config/metric_explanations.json).
"""
from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill

from src import metrics as metrics_module
from src import windows as windows_module
from src.edgar_client import EdgarClient
from src.explanations import load_explanations
from src.industry import industry_benchmark, load_market_cap_bands
from src.normalizer import build_annual_table
from src.prices import PriceProvider
from src.red_flags import scan_red_flags
from src.scorer import flag_buyback_distortion, load_benchmarks, score_company

RATING_COLORS = {
    "green": "C6EFCE",
    "yellow": "FFEB9C",
    "red": "FFC7CE",
    "unknown": "D9D9D9",
}
RATING_TEXT_COLORS = {
    "green": "006100",
    "yellow": "9C6500",
    "red": "9C0006",
    "unknown": "595959",
}


def _metric_window_stats(annual_table: pd.DataFrame, metric_key: str) -> dict:
    """10Y/5Y/1Y para una métrica (ratio o campo crudo), a partir de su serie anual.

    El 6M (que necesita TTM) no se incluye aquí para métricas derivadas —
    requeriría dividir TTM del numerador entre TTM del denominador, que es
    un paso adicional no implementado en esta fase; queda como mejora futura.
    """
    if metric_key in metrics_module.METRIC_FUNCTIONS:
        series = annual_table.apply(metrics_module.METRIC_FUNCTIONS[metric_key], axis=1)
    elif metric_key in annual_table.columns:
        series = annual_table[metric_key]
    else:
        return {}

    return {
        "10Y": windows_module.ten_year_window(series),
        "5Y": windows_module.five_year_window(series),
        "1Y": windows_module.one_year_window(series),
    }


def build_company_report(
    ticker: str,
    edgar_client: EdgarClient,
    price_provider: PriceProvider | None = None,
    compute_industry: bool = True,
    benchmarks: dict | None = None,
    explanations: dict | None = None,
) -> dict:
    """Construye el reporte completo para un ticker."""
    benchmarks = benchmarks or load_benchmarks()
    explanations = explanations or load_explanations()

    facts = edgar_client.get_company_facts(ticker)
    table = build_annual_table(facts)
    if table.empty:
        raise ValueError(f"No annual data could be normalized for {ticker}")

    latest_fy = table.index[-1]
    row = table.loc[latest_fy]

    peer_averages: dict[str, float] = {}
    industry_info: dict[str, dict] = {}
    if compute_industry and price_provider is not None:
        for metric_key, spec in benchmarks.items():
            if not spec.get("relative_to_industry"):
                continue
            try:
                result = industry_benchmark(edgar_client, price_provider, ticker, metric_key, int(latest_fy))
            except Exception:
                continue
            if result.get("peer_average") is not None:
                peer_averages[metric_key] = result["peer_average"]
            industry_info[metric_key] = result

    score_result = score_company(row, benchmarks, peer_averages=peer_averages)

    metric_blocks = []
    for metric_key, metric_result in score_result["metrics"].items():
        explanation = explanations.get(metric_key, {})
        metric_blocks.append(
            {
                "key": metric_key,
                "label": explanation.get("label", metric_key),
                "value": metric_result["value"],
                "rating": metric_result["rating"],
                "points": metric_result["points"],
                "formula": explanation.get("formula"),
                "what_it_means": explanation.get("what_it_means"),
                "why_buffett_cares": explanation.get("why_buffett_cares"),
                "trend": _metric_window_stats(table, metric_key),
                "industry": industry_info.get(metric_key),
            }
        )

    red_flags = scan_red_flags(ticker, table, price_provider)
    context_warnings = flag_buyback_distortion(row)

    return {
        "ticker": ticker.upper(),
        "fiscal_year": int(latest_fy),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "verdict": score_result["verdict"],
        "score": {
            "points": score_result["total_points"],
            "max_points": score_result["max_points"],
            "pct": score_result["pct"],
        },
        "metrics": metric_blocks,
        "red_flags": red_flags,
        "context_warnings": context_warnings,
    }


# --- Export formats ------------------------------------------------------------

def to_json(report: dict) -> str:
    return json.dumps(report, indent=2, default=str)


def to_excel(report: dict, path: Path | str) -> None:
    wb = Workbook()

    summary = wb.active
    summary.title = "Summary"
    summary.append(["Ticker", report["ticker"]])
    summary.append(["Fiscal Year", report["fiscal_year"]])
    summary.append(["Score", f"{report['score']['points']} / {report['score']['max_points']}"])
    summary.append(["Verdict", report["verdict"].upper()])
    summary.append(["Generated At", report["generated_at"]])
    for row_cells in summary.iter_rows(min_row=1, max_row=4, min_col=1, max_col=1):
        row_cells[0].font = Font(bold=True)

    scorecard = wb.create_sheet("Scorecard")
    scorecard.append(["Metric", "Value", "Rating", "Points", "What it means", "Why Buffett cares"])
    for cell in scorecard[1]:
        cell.font = Font(bold=True)
    for metric in report["metrics"]:
        scorecard.append(
            [
                metric["label"],
                metric["value"],
                metric["rating"].upper(),
                metric["points"],
                metric["what_it_means"],
                metric["why_buffett_cares"],
            ]
        )
        fill = PatternFill(start_color=RATING_COLORS[metric["rating"]], fill_type="solid")
        font = Font(color=RATING_TEXT_COLORS[metric["rating"]])
        rating_cell = scorecard.cell(row=scorecard.max_row, column=3)
        rating_cell.fill = fill
        rating_cell.font = font
    scorecard.column_dimensions["E"].width = 50
    scorecard.column_dimensions["F"].width = 50

    flags_sheet = wb.create_sheet("Red Flags")
    flags_sheet.append(["Flag", "Severity", "Detail"])
    for cell in flags_sheet[1]:
        cell.font = Font(bold=True)
    for flag in report["red_flags"]:
        flags_sheet.append([flag["flag"], flag["severity"].upper(), flag["detail"]])
        severity_fill = PatternFill(
            start_color=RATING_COLORS.get(flag["severity"], "FFFFFF"), fill_type="solid"
        )
        flags_sheet.cell(row=flags_sheet.max_row, column=2).fill = severity_fill
    flags_sheet.column_dimensions["C"].width = 80

    wb.save(path)


def _rating_badge_html(rating: str) -> str:
    emoji = {"green": "\U0001F7E2", "yellow": "\U0001F7E1", "red": "\U0001F534", "unknown": "⚪"}
    return f'<span style="font-weight:bold">{emoji.get(rating, "")} {html.escape(rating.upper())}</span>'


def to_html(report: dict) -> str:
    rows = []
    for metric in report["metrics"]:
        rows.append(
            f"<tr>"
            f"<td>{html.escape(metric['label'])}</td>"
            f"<td>{html.escape(str(metric['value']))}</td>"
            f"<td>{_rating_badge_html(metric['rating'])}</td>"
            f"<td>{metric['points']}</td>"
            f"<td>{html.escape(metric['why_buffett_cares'] or '')}</td>"
            f"</tr>"
        )

    flag_items = "".join(
        f"<li><b>{html.escape(f['flag'])}</b> ({html.escape(f['severity'])}): {html.escape(f['detail'])}</li>"
        for f in report["red_flags"]
    )
    warning_items = "".join(f"<li>{html.escape(w)}</li>" for w in report["context_warnings"])

    return f"""<!doctype html>
<html>
<head><meta charset="utf-8"><title>Buffett Engine Report — {html.escape(report['ticker'])}</title></head>
<body>
<h1>{html.escape(report['ticker'])} — FY{report['fiscal_year']}</h1>
<p>Score: {report['score']['points']} / {report['score']['max_points']}
({report['score']['pct']:.1%}) — Verdict: {_rating_badge_html(report['verdict'])}</p>
<table border="1" cellpadding="6">
<tr><th>Metric</th><th>Value</th><th>Rating</th><th>Points</th><th>Why Buffett cares</th></tr>
{''.join(rows)}
</table>
<h2>Red Flags</h2>
<ul>{flag_items or '<li>None detected.</li>'}</ul>
<h2>Context Warnings</h2>
<ul>{warning_items or '<li>None.</li>'}</ul>
<p><small>Generated {html.escape(report['generated_at'])}. This is a business-quality filter, not a buy/sell recommendation.</small></p>
</body>
</html>
"""

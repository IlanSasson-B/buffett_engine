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
from src.company import annual_filing
from src.edgar_client import EdgarClient
from src.explanations import load_explanations
from src.formatting import format_dollars
from src.industry import compute_percentile, compute_peer_values, find_peer_candidates
from src.coherence import check_coherence, failures
from src.normalizer import build_annual_table
from src.prices import PriceProvider
from src.red_flags import scan_red_flags
from src.scorer import INSUFFICIENT_DATA, MIN_METRICS_FOR_VERDICT, MIN_PEERS, flag_buyback_distortion, get_metric_value, load_benchmarks, score_company
from src.version import REPORT_FORMAT, engine_version

MEASURED_ERROR_PATH = Path(__file__).resolve().parent.parent / "config" / "measured_error.json"


def measured_error_notice(path: Path | str = MEASURED_ERROR_PATH) -> str:
    """Aviso de beta con la tasa de error medida contra documentos 10-K."""
    e = json.loads(Path(path).read_text(encoding="utf-8"))
    low, high = e["wrong_rate_ci"]
    return (
        f"Beta. In the last blind check against 10-K documents ({len(e['companies'])} companies, {e['filings']} filings), "
        f"{e['wrong_rate']:.1%} of the figures compared were wrong (likely range {low:.1%}–{high:.1%}; "
        f"{e['wrong_rate_metric_inputs']:.1%} among the inputs of the 14 metrics), {e['no_data_rate']:.1%} were missing, and "
        f"{e['color_changes']} traffic-light colors changed. "
        + ("" if e["criterion_met"] else "The accuracy target (at most 2% wrong, no color changes) was not met. ")
        + "Check any figure you rely on against the filing."
    )


def unknown_reason(metric_key: str, row: pd.Series, rejected_fields: list[str]) -> str:
    """Por qué una métrica quedó sin dato."""
    inputs = metrics_module.METRIC_INPUTS.get(metric_key, (metric_key,))
    negative = [f for f in inputs if f in rejected_fields]
    if negative:
        return f"{', '.join(negative).replace('_', ' ')} reported with a negative sign"
    missing = [f for f in inputs if pd.isna(row.get(f))]
    if missing:
        return f"no data for {', '.join(missing).replace('_', ' ')}"
    func = metrics_module.METRIC_FUNCTIONS.get(metric_key)
    reason = metrics_module.implausible_reason(metric_key, row, func.raw(row)) if func else None
    return reason or "cannot be computed"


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

PERCENTAGE_METRICS = {
    "gross_profit_margin",
    "sga_pct_of_gross_profit",
    "rnd_pct_of_gross_profit",
    "depreciation_pct_of_gross_profit",
    "interest_expense_pct_of_operating_income",
    "net_profit_margin",
    "return_on_equity",
    "return_on_assets",
    "capex_pct_of_net_earnings",
}
DOLLAR_METRICS = {"preferred_stock_value", "free_cash_flow"}
YEARS_METRICS = {"long_term_debt_years_to_pay"}
MULTIPLE_METRICS = {"total_debt_to_equity", "operating_cf_to_net_income"}


def format_metric_value(metric_key: str, value) -> str:
    """Formatea un valor crudo para mostrarlo (UI/Excel/HTML), según el tipo de métrica."""
    if value is None:
        return "N/A"
    try:
        if pd.isna(value):
            return "N/A"
    except (TypeError, ValueError):
        pass

    if metric_key in PERCENTAGE_METRICS:
        return f"{value:.1%}"
    if metric_key in DOLLAR_METRICS:
        return format_dollars(value)
    if metric_key in YEARS_METRICS:
        return f"{value:.1f} years"
    if metric_key in MULTIPLE_METRICS:
        return f"{value:.2f}x"
    return f"{value}"


def get_metric_series(annual_table: pd.DataFrame, metric_key: str) -> pd.Series:
    """Serie anual (ratio o campo crudo) de una métrica, indexada por fiscal_year.

    Pública para que app.py pueda graficarla sin recalcular la lógica de
    "¿es un ratio derivado o un campo crudo?" por su cuenta.
    """
    if metric_key in metrics_module.METRIC_FUNCTIONS:
        return annual_table.apply(metrics_module.METRIC_FUNCTIONS[metric_key], axis=1)
    if metric_key in annual_table.columns:
        return annual_table[metric_key]
    return pd.Series(dtype=float)


def _metric_window_stats(annual_table: pd.DataFrame, metric_key: str) -> dict:
    """10Y/5Y/1Y para una métrica (ratio o campo crudo), a partir de su serie anual.

    El 6M (que necesita TTM) no se incluye aquí para métricas derivadas —
    requeriría dividir TTM del numerador entre TTM del denominador, que es
    un paso adicional no implementado en esta fase; queda como mejora futura.
    """
    series = get_metric_series(annual_table, metric_key)
    if series.empty:
        return {}

    windows = {
        "10Y": (10, windows_module.ten_year_window(series)),
        "5Y": (5, windows_module.five_year_window(series)),
        "1Y": (2, windows_module.one_year_window(series)),
    }
    out = {}
    for name, (length, stats) in windows.items():
        # los años que de verdad tienen dato: con huecos, "10Y" no son diez valores
        years = [int(y) for y in series.tail(length).dropna().index]
        out[name] = {**stats, "start_year": years[0] if years else None, "end_year": years[-1] if years else None}
    return out


def metric_history(annual_table: pd.DataFrame, metric_key: str, years: int = 10) -> dict[str, float | None]:
    """Últimos `years` años fiscales de una métrica. Va dentro del reporte para que
    sus gráficas salgan de las mismas cifras que sus colores."""
    series = get_metric_series(annual_table, metric_key)
    if series.empty:
        return {}
    recent = series[series.index > series.index.max() - years]
    return {str(int(year)): None if pd.isna(v) else float(v) for year, v in recent.items()}


def format_threshold(metric_key: str, value: float) -> str:
    """Como la métrica, sin el ".0" de los umbrales redondos (40%, 3 years)."""
    return format_metric_value(metric_key, value).replace(".0%", "%").replace(".0 years", " years")


def metric_thresholds(metric_key: str, spec: dict, peer_average: float | None = None) -> dict:
    """Umbrales que se aplicaron de verdad (los mismos que src/scorer.py) y su texto."""
    fmt = lambda v: format_threshold(metric_key, v)
    special, direction = spec.get("special"), spec.get("direction")
    if special == "binary_positive":
        return {"green": 0.0, "red": 0.0, "direction": direction, "text": "Green above $0, red otherwise"}
    if special == "preferred_stock":
        text = "Green at $0; any balance is yellow"
        if peer_average is not None and peer_average > 0:
            text += f", or red above the industry average ({fmt(peer_average)})"
        return {"green": 0.0, "red": None, "direction": direction, "text": text}
    green, red, basis = spec["green"], spec["red"], ""
    if spec.get("relative_to_industry") and peer_average is not None and peer_average > 0:
        green, red, basis = 0.5 * peer_average, peer_average, " (relative to industry peers)"
    better, worse = ("at or above", "below") if direction == "higher_is_better" else ("at or below", "above")
    return {
        "green": green, "red": red, "direction": direction,
        "text": f"Green {better} {fmt(green)}, red {worse} {fmt(red)}, yellow in between{basis}",
    }


def threshold_note(spec: dict, value, industry: dict | None, search_error: str | None, compared: bool) -> str | None:
    """Para las métricas relativas a la industria: qué umbral decidió el color y por qué."""
    if not spec.get("relative_to_industry") or value is None or pd.isna(value):
        return None
    if value == 0:
        return "Zero is green whatever the industry."
    fixed = "the guide's fixed threshold was used"
    if not compared:
        return f"Industry peers were not compared, so {fixed}."
    if search_error:
        return f"The search for industry peers failed ({search_error}), so {fixed}."
    n = (industry or {}).get("n_peers", 0)
    names = f" ({', '.join(industry['value_tickers'])})" if n else ""
    if n < MIN_PEERS:
        found = f"Only {n} industry peer{'s' if n > 1 else ''} with this figure found{names}" if n else "No industry peers with this figure found"
        return f"{found}; at least {MIN_PEERS} are required, so {fixed}."
    if industry["peer_average"] <= 0:
        return f"The average of {n} industry peers is not above zero{names}, so {fixed}."
    return f"Compared with the average of {n} industry peers{names}."


def build_company_report(
    ticker: str,
    edgar_client: EdgarClient,
    price_provider: PriceProvider | None = None,
    compute_industry: bool = True,
    benchmarks: dict | None = None,
    explanations: dict | None = None,
    company: dict | None = None,
) -> dict:
    """Construye el reporte completo para un ticker. `company`: de `src.company.load_company`."""
    benchmarks = benchmarks or load_benchmarks()
    explanations = explanations or load_explanations()

    facts = edgar_client.get_company_facts(ticker)
    table = build_annual_table(facts)
    if table.empty:
        raise ValueError(f"No annual data could be normalized for {ticker}")

    latest_fy = table.index[-1]
    row = table.loc[latest_fy]

    peer_averages: dict[str, float] = {}
    peer_counts: dict[str, int] = {}
    industry_info: dict[str, dict] = {}
    search_error: str | None = None
    if compute_industry and price_provider is not None:
        try:
            peers = find_peer_candidates(edgar_client, price_provider, ticker, int(latest_fy))
        except Exception as exc:
            peers, search_error = [], type(exc).__name__

        peer_tickers = [p["ticker"] for p in peers]
        for metric_key, spec in benchmarks.items():
            company_value = get_metric_value(row, metric_key)
            direction = spec.get("direction", "higher_is_better")
            try:
                peer_values = compute_peer_values(edgar_client, peers, metric_key) if peers else {}
            except Exception:
                peer_values = {}

            percentile = compute_percentile(company_value, list(peer_values.values()), direction)
            peer_average = float(pd.Series(list(peer_values.values())).mean()) if peer_values else None

            industry_info[metric_key] = {
                "peer_tickers": peer_tickers,
                "value_tickers": list(peer_values),
                "n_peers": len(peer_values),
                "peer_average": peer_average,
                "percentile": percentile,
            }
            if spec.get("relative_to_industry") and peer_average is not None:
                peer_averages[metric_key] = peer_average
                peer_counts[metric_key] = len(peer_values)

    score_result = score_company(row, benchmarks, peer_averages=peer_averages, peer_counts=peer_counts)
    compared = bool(compute_industry and price_provider is not None)

    marks = failures(check_coherence(facts, table), int(latest_fy))
    marked_figures = {figure for figures in marks["figures"] for figure in figures.split(";")}
    rejected = [f for f, years in table.attrs.get("rejected_sign", {}).items() if int(latest_fy) in years]

    metric_blocks = []
    for metric_key, metric_result in score_result["metrics"].items():
        explanation = explanations.get(metric_key, {})
        metric_blocks.append(
            {
                "key": metric_key,
                "label": explanation.get("label", metric_key),
                "value": metric_result["value"],
                "formatted_value": format_metric_value(metric_key, metric_result["value"]),
                "rating": metric_result["rating"],
                "points": metric_result["points"],
                "category": metric_result["category"],
                "thresholds": metric_thresholds(metric_key, benchmarks[metric_key], metric_result["used_peer_average"]),
                "threshold_note": threshold_note(
                    benchmarks[metric_key], metric_result["value"], industry_info.get(metric_key), search_error, compared
                ),
                "history": metric_history(table, metric_key),
                "unknown_reason": unknown_reason(metric_key, row, rejected) if metric_result["rating"] == "unknown" else None,
                "marked_inputs": sorted(marked_figures & set(metrics_module.METRIC_INPUTS.get(metric_key, ()))),
                "formula": explanation.get("formula"),
                "what_it_means": explanation.get("what_it_means"),
                "why_buffett_cares": explanation.get("why_buffett_cares"),
                "trend": _metric_window_stats(table, metric_key),
                "industry": industry_info.get(metric_key),
            }
        )

    red_flag_scan = scan_red_flags(ticker, table, price_provider, facts)
    context_warnings = flag_buyback_distortion(row)

    profile = None
    if company is not None:
        profile = {k: v for k, v in company.items() if k != "filings"}
        profile["annual_filing"] = annual_filing(company, facts, int(latest_fy))

    return {
        "report_format": REPORT_FORMAT,
        "engine_version": engine_version(),
        "ticker": ticker.upper(),
        "company": profile,
        "industry_compared": compared,
        "fixed_threshold_notes": [
            f"{b['label']}: {b['threshold_note']}" for b in metric_blocks
            if compared and "fixed threshold" in (b["threshold_note"] or "")
        ],
        "fiscal_year": int(latest_fy),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "verdict": score_result["verdict"],
        "score": {
            "points": score_result["total_points"],
            "max_points": score_result["max_points"],
            "pct": score_result["pct"],
        },
        "missing_data": {
            "count": len(score_result["missing_metrics"]),
            "total": score_result["n_metrics"],
            "metrics": [explanations.get(k, {}).get("label", k) for k in score_result["missing_metrics"]],
            "reasons": {b["label"]: b["unknown_reason"] for b in metric_blocks if b["rating"] == "unknown"},
        },
        "data_checks": marks[["check", "figures", "detail"]].to_dict("records"),
        "measured_error": measured_error_notice(),
        "metrics": metric_blocks,
        "red_flags": red_flag_scan["flags"],
        "checks_not_run": red_flag_scan["not_run"],
        "context_warnings": context_warnings,
    }


def company_lines(report: dict) -> list[tuple[str, str]]:
    """Datos de identificación para el encabezado (los que haya)."""
    company = report.get("company") or {}
    filing = company.get("annual_filing") or {}
    lines = [
        ("Company", company.get("name")),
        ("Industry", " · ".join(x for x in (company.get("industry"), company.get("sector")) if x)),
        ("Fiscal year ended", filing.get("period_end")),
        ("10-K filed", filing.get("filed")),
        ("10-K" if filing.get("is_document") else "10-K list", filing.get("url")),
        ("Engine version", report.get("engine_version")),
    ]
    return [(label, value) for label, value in lines if value]


def company_warnings(report: dict) -> list[str]:
    company = report.get("company") or {}
    return [*company.get("warnings", []), *(company.get("annual_filing") or {}).get("warnings", [])]


def threshold_text(metric: dict) -> str:
    """Umbrales aplicados y, en las métricas relativas a la industria, de dónde salieron."""
    note = metric.get("threshold_note")
    return metric["thresholds"]["text"] + (f". {note}" if note else "")


def verdict_text(verdict: str) -> str:
    return verdict.replace("_", " ").upper()


def score_pct_text(report: dict) -> str:
    pct = report["score"]["pct"]
    return "N/A" if pct is None or report["verdict"] == INSUFFICIENT_DATA else f"{pct:.1%}"


def missing_data_text(report: dict) -> str:
    missing = report["missing_data"]
    text = f"{missing['count']} of {missing['total']} metrics without data"
    if missing["count"]:
        text += f": {', '.join(missing['metrics'])}"
    if report["verdict"] == INSUFFICIENT_DATA:
        text += f". No verdict: at least {MIN_METRICS_FOR_VERDICT} metrics with data are required"
    return text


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
    summary.append(["Verdict", verdict_text(report["verdict"])])
    summary.append(["Generated At", report["generated_at"]])
    for label, value in company_lines(report):
        summary.append([label, value])
    for warning in company_warnings(report):
        summary.append(["Warning", warning])
    summary.append(["Missing data", missing_data_text(report)])
    for label, reason in report["missing_data"]["reasons"].items():
        summary.append(["Without data", f"{label}: {reason}"])
    for check in report["data_checks"]:
        summary.append(["Figure to check", f"{check['check']}: {check['detail']}"])
    for note in report["fixed_threshold_notes"]:
        summary.append(["Industry comparison", note])
    summary.append(["Measured error", report["measured_error"]])
    for row_cells in summary.iter_rows(min_row=1, max_row=4, min_col=1, max_col=1):
        row_cells[0].font = Font(bold=True)

    scorecard = wb.create_sheet("Scorecard")
    scorecard.append(["Metric", "Value", "Formatted", "Rating", "Points", "What it means", "Why Buffett cares", "Thresholds applied"])
    for cell in scorecard[1]:
        cell.font = Font(bold=True)
    for metric in report["metrics"]:
        scorecard.append(
            [
                metric["label"],
                metric["value"],
                metric["formatted_value"],
                metric["rating"].upper(),
                metric["points"],
                metric["what_it_means"],
                metric["why_buffett_cares"],
                threshold_text(metric),
            ]
        )
        fill = PatternFill(start_color=RATING_COLORS[metric["rating"]], fill_type="solid")
        font = Font(color=RATING_TEXT_COLORS[metric["rating"]])
        rating_cell = scorecard.cell(row=scorecard.max_row, column=4)
        rating_cell.fill = fill
        rating_cell.font = font
    scorecard.column_dimensions["F"].width = 50
    scorecard.column_dimensions["G"].width = 50
    scorecard.column_dimensions["H"].width = 50

    flags_sheet = wb.create_sheet("Red Flags")
    flags_sheet.append(["Flag", "Severity", "Detail"])
    for cell in flags_sheet[1]:
        cell.font = Font(bold=True)
    for flag in report["red_flags"]:
        flags_sheet.append([flag.get("label", flag["flag"]), flag["severity"].upper(), flag["detail"]])
        severity_fill = PatternFill(
            start_color=RATING_COLORS.get(flag["severity"], "FFFFFF"), fill_type="solid"
        )
        flags_sheet.cell(row=flags_sheet.max_row, column=2).fill = severity_fill
    for check in report["checks_not_run"]:
        flags_sheet.append([check.get("label", check["check"]), "NOT RUN", check["reason"]])
    flags_sheet.column_dimensions["C"].width = 80

    wb.save(path)


def _rating_badge_html(rating: str) -> str:
    emoji = {"green": "\U0001F7E2", "yellow": "\U0001F7E1", "red": "\U0001F534", "unknown": "⚪", INSUFFICIENT_DATA: "⚪"}
    return f'<span style="font-weight:bold">{emoji.get(rating, "")} {html.escape(verdict_text(rating))}</span>'


def to_html(report: dict) -> str:
    rows = []
    for metric in report["metrics"]:
        rows.append(
            f"<tr>"
            f"<td>{html.escape(metric['label'])}{' ⚠ check inputs' if metric['marked_inputs'] else ''}</td>"
            f"<td>{html.escape(metric['formatted_value'])}<br><small>{html.escape(threshold_text(metric))}</small></td>"
            f"<td>{_rating_badge_html(metric['rating'])}</td>"
            f"<td>{metric['points']}</td>"
            f"<td>{html.escape(metric['why_buffett_cares'] or '')}</td>"
            f"</tr>"
        )

    industry_items = "".join(f"<li>{html.escape(note)}</li>" for note in report["fixed_threshold_notes"])
    missing_items = "".join(
        f"<li>{html.escape(label)}: {html.escape(reason)}</li>" for label, reason in report["missing_data"]["reasons"].items()
    )
    check_items = "".join(
        f"<li>{html.escape(c['check'])} — {html.escape(c['detail'])}</li>" for c in report["data_checks"]
    )
    flag_items = "".join(
        f"<li><b>{html.escape(f.get('label', f['flag']))}</b> ({html.escape(f['severity'])}): {html.escape(f['detail'])}</li>"
        for f in report["red_flags"]
    )
    not_run_items = "".join(
        f"<li>{html.escape(c.get('label', c['check']))}: {html.escape(c['reason'])}</li>" for c in report["checks_not_run"]
    )
    warning_items = "".join(f"<li>{html.escape(w)}</li>" for w in [*company_warnings(report), *report["context_warnings"]])
    company_items = "".join(
        f'<li>{html.escape(label)}: <a href="{html.escape(value)}">{html.escape(value)}</a></li>'
        if value.startswith("https://") else f"<li>{html.escape(label)}: {html.escape(value)}</li>"
        for label, value in company_lines(report)
    )

    return f"""<!doctype html>
<html>
<head><meta charset="utf-8"><title>Buffett Engine Report — {html.escape(report['ticker'])}</title></head>
<body>
<h1>{html.escape(report['ticker'])} — FY{report['fiscal_year']}</h1>
<ul>{company_items}</ul>
<p>Score: {report['score']['points']} / {report['score']['max_points']}
({score_pct_text(report)}) — Verdict: {_rating_badge_html(report['verdict'])}</p>
<p>{html.escape(missing_data_text(report))}. They are rated unknown and left out of the score.</p>
<ul>{missing_items}</ul>
<p><b>{html.escape(report['measured_error'])}</b></p>
<h2>Figures that do not add up</h2>
<ul>{check_items or '<li>None in the latest fiscal year.</li>'}</ul>
{f'<h2>Industry comparison not used</h2><ul>{industry_items}</ul>' if industry_items else ''}
<h2>Scorecard</h2>
<table border="1" cellpadding="6">
<tr><th>Metric</th><th>Value</th><th>Rating</th><th>Points</th><th>Why Buffett cares</th></tr>
{''.join(rows)}
</table>
<h2>Red Flags</h2>
<ul>{flag_items or '<li>None detected.</li>'}</ul>
<h2>Checks not run</h2>
<ul>{not_run_items or '<li>None.</li>'}</ul>
<h2>Context Warnings</h2>
<ul>{warning_items or '<li>None.</li>'}</ul>
<p><small>Generated {html.escape(report['generated_at'])}. This is a business-quality filter, not a buy/sell recommendation.</small></p>
</body>
</html>
"""

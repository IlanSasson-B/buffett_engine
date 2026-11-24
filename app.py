"""Buffett Engine — página web (Streamlit). Entrada: ticker. Salida: reporte
visual con semáforos 🟢🟡🔴 y gráficas de tendencia (brief §11).

No usa ningún LLM: todo el texto viene de src/report.py, src/ui.py y
config/metric_explanations.json. app.py solo arma la interfaz. Lo que se muestra
sale del reporte guardado, nunca de un recálculo: un reporte viejo no se mezcla
con cifras nuevas.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from src.company import CannotReport, clean_ticker, explain_error, load_company
from src.db import ReportHistory
from src.edgar_client import EdgarClient, TickerNotFound
from src.prices import YFinancePriceProvider
from src.report import build_company_report, company_warnings, measured_error_notice, score_pct_text, threshold_text, to_excel, to_html, to_json
from src.scorer import INSUFFICIENT_DATA
from src.ui import (
    CHECK_LABELS, EMOJI, GROUPS, VERDICT_MEANING, badge, generated_text, group_summary, history_label,
    industry_text, is_current_format, is_older_engine, no_chart_text, plain, trend_chart, trend_rows,
)

st.set_page_config(page_title="Buffett Engine", page_icon="📊", layout="wide")


@st.cache_resource
def _get_edgar_client() -> EdgarClient:
    return EdgarClient()


@st.cache_resource
def _get_price_provider() -> YFinancePriceProvider:
    return YFinancePriceProvider()


@st.cache_resource
def _get_history() -> ReportHistory:
    return ReportHistory()


def _analyze(text: str, compute_industry: bool) -> None:
    """Construye y guarda un reporte; si no se puede, deja el motivo en la sesión."""
    st.session_state.pop("report", None)
    st.session_state.pop("error", None)
    try:
        ticker = clean_ticker(text)
        with st.spinner(f"Reading {ticker}'s filings and scoring them..."):
            client = _get_edgar_client()
            company = load_company(client, ticker)
            report = build_company_report(
                ticker, client, _get_price_provider(), compute_industry=compute_industry, company=company
            )
            _get_history().save(report)
        st.session_state["report"] = report
    except Exception as exc:
        detail = None if isinstance(exc, (CannotReport, TickerNotFound)) else f"{type(exc).__name__}: {exc}"
        st.session_state["error"] = (explain_error(text.strip().upper(), exc), detail)


def _render_header(report: dict) -> None:
    company = report.get("company") or {}
    filing = company.get("annual_filing") or {}
    st.header(f"{plain(company.get('name') or report['ticker'])} ({report['ticker']})")
    facts = [
        " · ".join(x for x in (company.get("industry"), company.get("sector")) if x),
        f"Fiscal year {report['fiscal_year']}" + (f", ended {filing['period_end']}" if filing.get("period_end") else ""),
    ]
    st.caption(plain(" | ".join(f for f in facts if f)))
    if filing.get("url"):
        st.markdown(f"[{'Open the 10-K' if filing.get('is_document') else 'Open the list of 10-K filings'}]({filing['url']})")

    verdict, score, missing = st.columns([2, 1, 1])
    with verdict:
        st.caption("Verdict")
        st.subheader(badge(report["verdict"]), anchor=False)
        st.caption(VERDICT_MEANING.get(report["verdict"], ""))
    with score:
        st.caption("Score")
        st.subheader(f"{report['score']['points']} of {report['score']['max_points']} points", anchor=False)
        if report["verdict"] != INSUFFICIENT_DATA:
            st.caption(score_pct_text(report))
    with missing:
        data = report.get("missing_data")
        if data:
            st.caption("Metrics with data")
            st.subheader(f"{data['total'] - data['count']} of {data['total']}", anchor=False)
            if data["count"]:
                st.caption("Metrics without data are left out of the score.")


def _render_alerts(report: dict) -> None:
    for warning in [*company_warnings(report), *report["context_warnings"]]:
        st.warning(plain(warning))

    reasons = report["missing_data"]["reasons"]
    if reasons:
        st.subheader("Metrics without data")
        st.markdown("\n".join(f"- **{plain(label)}**: {plain(reason)}" for label, reason in reasons.items()))

    if report["data_checks"]:
        st.subheader("Figures that do not add up")
        st.caption(
            "Automatic accounting checks on the latest fiscal year. A mismatch can be an engine error or an item outside "
            "these figures (for example, preferred shares classified outside equity). Compare them with the 10-K."
        )
        st.markdown("\n".join(
            f"- **{plain(CHECK_LABELS.get(c['check'], c['check']))}**: {plain(c['detail'])}" for c in report["data_checks"]
        ))

    if report.get("fixed_threshold_notes"):
        st.subheader("Industry comparison not used")
        st.markdown("\n".join(f"- {plain(note)}" for note in report["fixed_threshold_notes"]))

    st.subheader("Red flags")
    if report["red_flags"]:
        st.markdown("\n".join(
            f"- {EMOJI.get(f['severity'], '🟡')} **{plain(f['label'])}**: {plain(f['detail'])}" for f in report["red_flags"]
        ))
    elif report["checks_not_run"]:
        st.markdown("None among the checks that could be run.")
    else:
        st.markdown("None found.")
    for check in report["checks_not_run"]:
        st.caption(f"Not checked: {plain(check['label'])} ({plain(check['reason'])})")


def _render_metric(metric: dict, report: dict) -> None:
    mark = " ⚠️ check inputs" if metric["marked_inputs"] else ""
    value = "" if metric["rating"] == "unknown" else f": {plain(metric['formatted_value'])}"
    with st.expander(f"{badge(metric['rating'])} · **{plain(metric['label'])}**{value}{mark}"):
        text, chart = st.columns([1, 1])
        with text:
            if metric["rating"] == "unknown":
                st.markdown(f"**Why there is no data:** {plain(metric['unknown_reason'])}")
            st.markdown(f"**Thresholds:** {plain(threshold_text(metric))}")
            if metric["marked_inputs"]:
                st.markdown(f"⚠️ Figures to check: {plain(', '.join(metric['marked_inputs']).replace('_', ' '))}")
            if metric["formula"]:
                st.caption(f"Formula: {plain(metric['formula'])}")
            if metric["what_it_means"]:
                st.write(plain(metric["what_it_means"]))
            if metric["why_buffett_cares"]:
                st.caption(f"Why Buffett cares: {plain(metric['why_buffett_cares'])}")
            industry = industry_text(metric, report["industry_compared"])
            if industry:
                st.caption(plain(industry))
        with chart:
            figure = trend_chart(metric)
            if figure is None:
                st.caption(plain(no_chart_text(metric)))
            else:
                st.plotly_chart(figure, width="stretch", key=f"chart_{metric['key']}", config={"displayModeBar": False})
        if metric["trend"]:
            st.dataframe(trend_rows(metric), hide_index=True, width="stretch", key=f"trend_{metric['key']}")


def _render_export(report: dict) -> None:
    st.subheader("Export")
    json_col, excel_col, html_col = st.columns(3)
    json_col.download_button("Download JSON", to_json(report), file_name=f"{report['ticker']}_report.json")
    if not is_current_format(report):
        return
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "report.xlsx"
        to_excel(report, path)
        excel_col.download_button("Download Excel", path.read_bytes(), file_name=f"{report['ticker']}_report.xlsx")
    html_col.download_button("Download HTML", to_html(report), file_name=f"{report['ticker']}_report.html")


def _render_version(report: dict) -> None:
    version = report.get("engine_version")
    stamp = f"Report generated {generated_text(report['generated_at'])}, engine {version or 'before versions were recorded'}."
    if not is_older_engine(version):
        st.caption(stamp)
        return
    st.warning(f"{stamp} The engine has changed since then: these results may differ from today's.")
    if st.button("Regenerate with the current engine", key="regenerate"):
        _analyze(report["ticker"], report.get("industry_compared", False))
        st.rerun()


def render_report(report: dict) -> None:
    _render_version(report)
    _render_header(report)
    st.info(plain(report.get("measured_error") or measured_error_notice()))
    if is_current_format(report):
        _render_alerts(report)
        for key, title in GROUPS:
            metrics = [m for m in report["metrics"] if m["category"] == key]
            st.subheader(title)
            st.caption(group_summary(metrics))
            for metric in metrics:
                _render_metric(metric, report)
    else:
        st.subheader("Metrics")
        st.caption("This report was saved by an earlier version, without yearly values or thresholds. Regenerate it for the full view.")
        st.markdown("\n".join(
            f"- {badge(m['rating'])} · **{plain(m['label'])}**: {plain(m['formatted_value'])}" for m in report["metrics"]
        ))
    _render_export(report)


def main() -> None:
    st.title("📊 Buffett Engine")
    st.caption(
        "Scores a US company on 14 metrics from its 10-K filings. Banks and insurers are out of scope. "
        "It is a business-quality filter, not a recommendation to buy or sell."
    )

    with st.form("analyze"):
        ticker = st.text_input("Ticker", placeholder="KO")
        compute_industry = st.checkbox("Compare against industry peers (slower)")
        submitted = st.form_submit_button("Analyze", type="primary")
    if submitted:
        _analyze(ticker, compute_industry)

    with st.sidebar:
        st.subheader("Saved reports")
        rows = _get_history().list_recent(limit=15)
        if not rows:
            st.caption("None yet.")
        for row in rows:
            if st.button(history_label(row), key=f"history_{row['id']}", width="stretch"):
                st.session_state["report"] = _get_history().get(row["id"])
                st.session_state.pop("error", None)

    if "error" in st.session_state:
        message, detail = st.session_state["error"]
        st.error(plain(message))
        if detail:
            with st.expander("Technical detail"):
                st.code(detail)
    elif st.session_state.get("report"):
        render_report(st.session_state["report"])
    else:
        st.info("Enter a ticker and press Analyze.")


if __name__ == "__main__":
    main()

"""Buffett Engine — página web (Streamlit). Entrada: ticker. Salida: reporte
visual con tarjetas, semáforos 🟢🟡🔴 y gráficas de tendencia (brief §11).

No usa ningún LLM: todo el texto viene de src/report.py y
config/metric_explanations.json. app.py solo arma la interfaz.
"""
from __future__ import annotations

import io
import tempfile
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

from src.db import ReportHistory
from src.edgar_client import EdgarClient
from src.normalizer import build_annual_table
from src.prices import YFinancePriceProvider
from src.report import build_company_report, get_metric_series, measured_error_notice, missing_data_text, score_pct_text, to_excel, to_html, to_json, verdict_text

st.set_page_config(page_title="Buffett Engine", page_icon="📊", layout="wide")

RATING_EMOJI = {"green": "🟢", "yellow": "🟡", "red": "🔴", "unknown": "⚪"}


@st.cache_resource
def _get_edgar_client() -> EdgarClient:
    return EdgarClient()


@st.cache_resource
def _get_price_provider() -> YFinancePriceProvider:
    return YFinancePriceProvider()


@st.cache_resource
def _get_history() -> ReportHistory:
    return ReportHistory()


def _rating_badge(rating: str) -> str:
    return f"{RATING_EMOJI.get(rating, '⚪')} {verdict_text(rating)}"


def _render_metric_trend_chart(annual_table, metric_key: str, label: str) -> None:
    series = get_metric_series(annual_table, metric_key).dropna()
    if series.empty:
        st.caption("No historical series available for this metric.")
        return
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=series.index.astype(str), y=series.values, mode="lines+markers"))
    fig.update_layout(
        height=220,
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis_title="Fiscal Year",
        yaxis_title=label,
    )
    st.plotly_chart(fig, use_container_width=True)


def render_report(report: dict, annual_table) -> None:
    header_cols = st.columns([2, 1, 1])
    with header_cols[0]:
        st.header(f"{report['ticker']} — FY{report['fiscal_year']}")
    with header_cols[1]:
        st.metric("Score", f"{report['score']['points']} / {report['score']['max_points']}",
                   score_pct_text(report))
    with header_cols[2]:
        st.metric("Verdict", _rating_badge(report["verdict"]))

    if "missing_data" in report:
        st.caption(f"{missing_data_text(report)}. Unknown metrics are left out of the score.")
        for label, reason in report["missing_data"].get("reasons", {}).items():
            st.caption(f"⚪ {label}: {reason}")

    st.info(report.get("measured_error") or measured_error_notice())

    if report.get("data_checks"):
        st.subheader("⚠️ Figures that do not add up")
        for check in report["data_checks"]:
            st.markdown(f"**{check['check']}** — {check['detail']}")

    if report["context_warnings"]:
        for warning in report["context_warnings"]:
            st.warning(warning)

    if report["red_flags"]:
        st.subheader("🚩 Red Flags")
        for flag in report["red_flags"]:
            icon = "🔴" if flag["severity"] == "red" else "🟡"
            st.markdown(f"{icon} **{flag['flag']}** — {flag['detail']}")
    else:
        st.success("No additional red flags detected beyond the scored checklist.")

    for check in report.get("checks_not_run", []):
        st.caption(f"Check not run: {check['check']} ({check['reason']})")

    st.subheader("Scorecard")
    for metric in report["metrics"]:
        with st.expander(f"{_rating_badge(metric['rating'])}  {metric['label']} — {metric['formatted_value']}{' ⚠️' if metric.get('marked_inputs') else ''}"):
            cols = st.columns([1, 1])
            with cols[0]:
                if metric["formula"]:
                    st.caption(f"Formula: {metric['formula']}")
                if metric["what_it_means"]:
                    st.write(metric["what_it_means"])
                if metric["why_buffett_cares"]:
                    st.caption(f"Why Buffett cares: {metric['why_buffett_cares']}")
                industry = metric.get("industry")
                if industry and industry.get("n_peers"):
                    pct = industry.get("percentile")
                    pct_text = f"{pct:.0f}th percentile" if pct is not None else "n/a"
                    st.caption(
                        f"Industry: {pct_text} among {industry['n_peers']} peers "
                        f"({', '.join(industry['peer_tickers'][:5])})"
                    )
            with cols[1]:
                _render_metric_trend_chart(annual_table, metric["key"], metric["label"])

    st.subheader("Export")
    export_cols = st.columns(3)
    with export_cols[0]:
        st.download_button("Download JSON", to_json(report), file_name=f"{report['ticker']}_report.json")
    with export_cols[1]:
        with tempfile.TemporaryDirectory() as tmp:
            xlsx_path = Path(tmp) / "report.xlsx"
            to_excel(report, xlsx_path)
            st.download_button(
                "Download Excel",
                xlsx_path.read_bytes(),
                file_name=f"{report['ticker']}_report.xlsx",
            )
    with export_cols[2]:
        st.download_button("Download HTML", to_html(report), file_name=f"{report['ticker']}_report.html")


def main() -> None:
    st.title("📊 Buffett Engine")
    st.caption(
        "Enter a US ticker (10-K filer on EDGAR). This is a business-quality filter, "
        "not a buy/sell recommendation — see the report's own disclaimer."
    )

    client = _get_edgar_client()
    prices = _get_price_provider()
    history = _get_history()

    with st.sidebar:
        st.subheader("Recent reports")
        for row in history.list_recent(limit=15):
            label = f"{row['ticker']} FY{row['fiscal_year']} — {_rating_badge(row['verdict'] or 'unknown')}"
            if st.button(label, key=f"history_{row['id']}"):
                st.session_state["loaded_report"] = history.get(row["id"])
                st.session_state["loaded_ticker"] = row["ticker"]

    col1, col2, col3 = st.columns([2, 2, 1])
    with col1:
        ticker = st.text_input("Ticker", value="KO").strip().upper()
    with col2:
        compute_industry = st.checkbox("Compare against industry peers (slower)", value=False)
    with col3:
        st.write("")
        analyze = st.button("Analyze", type="primary")

    if analyze and ticker:
        with st.spinner(f"Fetching and scoring {ticker}..."):
            try:
                report = build_company_report(ticker, client, prices, compute_industry=compute_industry)
                history.save(report)
                st.session_state["loaded_report"] = report
                st.session_state["loaded_ticker"] = ticker
            except Exception as exc:
                st.error(f"Could not build a report for {ticker}: {exc}")
                return

    report = st.session_state.get("loaded_report")
    if report is None:
        st.info("Enter a ticker and click Analyze to get started.")
        return

    facts = client.get_company_facts(report["ticker"])
    annual_table = build_annual_table(facts)
    render_report(report, annual_table)


if __name__ == "__main__":
    main()

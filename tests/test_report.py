"""Tests de src/report.py: estructura del reporte, y que los 3 formatos de
salida (JSON/Excel/HTML) se generen correctamente, usando la fixture real
de KO (sin red: EdgarClient usa la fixture local, sin PriceProvider para
mantener el test determinista y offline)."""
from __future__ import annotations

import html
import json
from pathlib import Path
from unittest.mock import MagicMock

import openpyxl
import pytest

from src.report import build_company_report, format_metric_value, to_excel, to_html, to_json

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture
def ko_facts():
    path = FIXTURES_DIR / "KO.json"
    if not path.exists():
        pytest.skip(f"Fixture {path} does not exist. Run: python -m scripts.fetch_fixtures")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


@pytest.fixture
def fake_client(ko_facts):
    client = MagicMock()
    client.get_company_facts.return_value = ko_facts
    return client


@pytest.fixture
def report(fake_client):
    return build_company_report("KO", fake_client, price_provider=None, compute_industry=False)


def test_report_has_all_14_metrics(report):
    assert len(report["metrics"]) == 14
    for metric in report["metrics"]:
        assert metric["label"]
        assert metric["rating"] in {"green", "yellow", "red", "unknown"}


def test_report_score_matches_scorer_output(report):
    assert 0 <= report["score"]["points"] <= report["score"]["max_points"]
    assert report["verdict"] in {"green", "yellow", "red", "insufficient_data"}


def test_report_includes_buyback_context_warning(report):
    # KO's Treasury Stock dwarfs its equity in every fixture snapshot so far.
    assert any("buyback" in w.lower() for w in report["context_warnings"])


def test_report_includes_red_flags_list(report):
    assert isinstance(report["red_flags"], list)


def test_metric_trend_has_10y_5y_1y(report):
    gross_margin = next(m for m in report["metrics"] if m["key"] == "gross_profit_margin")
    assert set(gross_margin["trend"].keys()) == {"10Y", "5Y", "1Y"}
    assert gross_margin["trend"]["10Y"]["n_observations"] > 0


def test_industry_field_is_none_when_industry_not_computed(report):
    for metric in report["metrics"]:
        assert metric["industry"] is None


def test_report_raises_for_empty_normalized_data():
    client = MagicMock()
    client.get_company_facts.return_value = {"facts": {"us-gaap": {}}}
    with pytest.raises(ValueError):
        build_company_report("NOTHING", client, compute_industry=False)


# --- Export formats ------------------------------------------------------------

def test_to_json_round_trips(report):
    parsed = json.loads(to_json(report))
    assert parsed["ticker"] == "KO"
    assert len(parsed["metrics"]) == 14


def test_to_excel_creates_expected_sheets(report, tmp_path):
    out_path = tmp_path / "report.xlsx"
    to_excel(report, out_path)
    wb = openpyxl.load_workbook(out_path)
    assert set(wb.sheetnames) == {"Summary", "Scorecard", "Red Flags"}
    scorecard = wb["Scorecard"]
    assert scorecard.max_row == 15  # header + 14 metrics
    assert scorecard["A1"].value == "Metric"


def test_to_excel_colors_ratings(report, tmp_path):
    out_path = tmp_path / "report.xlsx"
    to_excel(report, out_path)
    wb = openpyxl.load_workbook(out_path)
    scorecard = wb["Scorecard"]
    assert scorecard["D1"].value == "Rating"
    first_metric_rating = report["metrics"][0]["rating"]
    expected_rgb = "00" + {"green": "C6EFCE", "yellow": "FFEB9C", "red": "FFC7CE", "unknown": "D9D9D9"}[
        first_metric_rating
    ]
    rating_cell = scorecard.cell(row=2, column=4)
    assert rating_cell.fill.start_color.rgb == expected_rgb


def test_to_html_contains_ticker_and_metrics(report):
    output = to_html(report)
    assert "KO" in output
    assert "Gross Profit Margin" in output
    assert "<table" in output


def test_to_html_escapes_content(report):
    report["red_flags"] = [{"flag": "test", "severity": "red", "detail": "<script>alert(1)</script>"}]
    output = to_html(report)
    assert "<script>alert(1)</script>" not in output
    assert "&lt;script&gt;" in output


# --- format_metric_value -------------------------------------------------------

def test_format_metric_value_percentage():
    assert format_metric_value("gross_profit_margin", 0.5952) == "59.5%"


def test_format_metric_value_dollar():
    assert format_metric_value("free_cash_flow", 9747000000.0) == "$9.75B"


def test_format_metric_value_years():
    assert format_metric_value("long_term_debt_years_to_pay", 3.3178) == "3.3 years"


def test_format_metric_value_multiple():
    assert format_metric_value("total_debt_to_equity", 2.7664) == "2.77x"


def test_format_metric_value_none_or_nan():
    assert format_metric_value("gross_profit_margin", None) == "N/A"
    assert format_metric_value("gross_profit_margin", float("nan")) == "N/A"


def test_format_metric_value_unformatted_metric_passthrough():
    assert format_metric_value("preferred_stock_value", 0.0) == "$0"


# --- Mínimo de pares de industria ----------------------------------------------

def _report_with_peers(monkeypatch, client, n, company_rnd=0.2, peer_rnd=1.0, error=None):
    from src import report as report_module

    peers = [{"ticker": f"P{i}"} for i in range(n)]

    def find(*args, **kwargs):
        if error:
            raise error
        return peers

    monkeypatch.setattr(report_module, "find_peer_candidates", find)
    monkeypatch.setattr(report_module, "compute_peer_values", lambda c, p, key: {x["ticker"]: peer_rnd for x in p} if key == "rnd_pct_of_gross_profit" else {})
    real = report_module.build_annual_table

    def table(facts):
        t = real(facts)
        t["research_and_development"] = t["gross_profit"] * company_rnd
        t["preferred_stock_value"] = 1e9
        return t

    monkeypatch.setattr(report_module, "build_annual_table", table)
    prices = MagicMock()
    prices.get_daily_history.side_effect = RuntimeError("no network in tests")
    report = build_company_report("KO", client, prices, compute_industry=True)
    return report, next(m for m in report["metrics"] if m["key"] == "rnd_pct_of_gross_profit")


def test_four_peers_fall_back_to_the_fixed_threshold_and_the_report_says_so(monkeypatch, fake_client, tmp_path):
    report, rnd = _report_with_peers(monkeypatch, fake_client, 4)
    assert rnd["rating"] == "yellow" and rnd["thresholds"]["green"] == 0.15
    note = "Only 4 industry peers with this figure found (P0, P1, P2, P3); at least 5 are required, so the guide's fixed threshold was used."
    assert rnd["threshold_note"] == note
    assert any(note in n for n in report["fixed_threshold_notes"])
    assert any(n.startswith("Preferred Stock: No industry peers") for n in report["fixed_threshold_notes"])
    assert html.escape(note) in to_html(report) and "Industry comparison not used" in to_html(report)
    to_excel(report, tmp_path / "r.xlsx")
    wb = openpyxl.load_workbook(tmp_path / "r.xlsx")
    assert any(note in str(r[1].value) for r in wb["Summary"].iter_rows(max_col=2))
    assert any(note in str(r[7].value) for r in wb["Scorecard"].iter_rows(max_col=8))


def test_five_peers_use_the_industry_average(monkeypatch, fake_client):
    report, rnd = _report_with_peers(monkeypatch, fake_client, 5)
    assert rnd["rating"] == "green" and rnd["thresholds"]["green"] == 0.5
    assert rnd["threshold_note"] == "Compared with the average of 5 industry peers (P0, P1, P2, P3, P4)."
    assert not any(n.startswith("R&D") for n in report["fixed_threshold_notes"])


@pytest.mark.parametrize("n, kwargs, text", [
    (1, {}, "Only 1 industry peer with this figure found (P0)"),
    (5, {"peer_rnd": 0.0}, "The average of 5 industry peers is not above zero"),
    (5, {"error": ConnectionError("x")}, "The search for industry peers failed (ConnectionError)"),
    (5, {"company_rnd": 0.0}, "Zero is green whatever the industry."),
])
def test_threshold_note_gives_the_reason(monkeypatch, fake_client, n, kwargs, text):
    _, rnd = _report_with_peers(monkeypatch, fake_client, n, **kwargs)
    assert text in rnd["threshold_note"]


def test_threshold_note_only_for_rated_industry_relative_metrics(report):
    from src.report import threshold_note
    from src.scorer import load_benchmarks

    assert all(m["threshold_note"] is None for m in report["metrics"])  # KO no reporta R&D ni preferentes
    assert report["fixed_threshold_notes"] == [] and "Industry comparison not used" not in to_html(report)
    spec = load_benchmarks()["rnd_pct_of_gross_profit"]
    assert "were not compared" in threshold_note(spec, 0.2, None, None, False)


def test_report_states_how_many_metrics_lack_data(report):
    missing = report["missing_data"]
    unknown = [m["label"] for m in report["metrics"] if m["rating"] == "unknown"]
    assert (missing["count"], missing["total"], missing["metrics"]) == (len(unknown), 14, unknown)
    assert f"{len(unknown)} of 14 metrics without data" in to_html(report)


def test_report_without_enough_data_gives_no_verdict(report, tmp_path):
    report["verdict"] = "insufficient_data"
    report["score"]["pct"] = None
    output = to_html(report)
    assert "INSUFFICIENT DATA" in output and "No verdict: at least 10 metrics" in output and "(N/A)" in output
    to_excel(report, tmp_path / "r.xlsx")
    assert openpyxl.load_workbook(tmp_path / "r.xlsx")["Summary"]["B4"].value == "INSUFFICIENT DATA"


def test_report_shows_reasons_marks_and_measured_error(report, tmp_path):
    unknown = [m for m in report["metrics"] if m["rating"] == "unknown"]
    assert all(m["unknown_reason"] for m in unknown)
    assert set(report["missing_data"]["reasons"]) == {m["label"] for m in unknown}
    report["data_checks"] = [{"check": "gross profit = revenue - cost", "figures": "gross_profit", "detail": "45 vs 40"}]
    output = to_html(report)
    assert "of the figures compared were wrong" in output and "45 vs 40" in output
    for label, reason in report["missing_data"]["reasons"].items():
        assert html.escape(f"{label}: {reason}") in output
    to_excel(report, tmp_path / "r.xlsx")
    cells = [str(r[1].value) for r in openpyxl.load_workbook(tmp_path / "r.xlsx")["Summary"].iter_rows(max_col=2)]
    assert report["measured_error"] in cells and any("45 vs 40" in c for c in cells)


def test_notice_numbers_come_from_the_first_blind_pass():
    from src.report import MEASURED_ERROR_PATH

    root = MEASURED_ERROR_PATH.parent.parent
    notice = json.loads(MEASURED_ERROR_PATH.read_text())
    source = json.loads((root / "results" / "phase8a" / "layer1_criterion.json").read_text())
    assert notice["wrong_rate"] == source["all_figures"]["wrong_rate"]
    assert notice["criterion_met"] == source["met"]


def test_unknown_reason_names_the_cause():
    import pandas as pd

    from src.report import unknown_reason

    assert "negative sign" in unknown_reason("interest_expense_pct_of_operating_income", pd.Series({"operating_income": 1.0}), ["interest_expense"])
    assert unknown_reason("rnd_pct_of_gross_profit", pd.Series({"gross_profit": 1.0}), []) == "no data for research and development"
    assert "not positive" in unknown_reason("return_on_equity", pd.Series({"net_income": 1.0, "stockholders_equity": -2.0}), [])

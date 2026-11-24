"""Pruebas de la página completa (Streamlit AppTest), sin red y sin tocar la base real."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from src.db import ReportHistory
from src.edgar_client import TickerNotFound

ROOT = Path(__file__).resolve().parent.parent
SUBMISSION = {
    "cik": "0000021344", "name": "COCA COLA CO", "sic": "2080", "sicDescription": "Beverages",
    "filings": {"recent": {"form": ["10-K"], "reportDate": ["2099-12-31"], "filingDate": ["2100-02-20"],
                           "accessionNumber": ["0-0-0"], "primaryDocument": ["x.htm"]}},
}


@pytest.fixture
def client(monkeypatch):
    path = ROOT / "tests" / "fixtures" / "KO.json"
    if not path.exists():
        pytest.skip(f"Fixture {path} does not exist. Run: python -m scripts.fetch_fixtures")
    mock = MagicMock()
    mock.get_company_facts.return_value = json.loads(path.read_text(encoding="utf-8"))
    mock.get_submission.return_value = SUBMISSION
    prices = MagicMock()
    prices.get_daily_history.side_effect = RuntimeError("network down")
    monkeypatch.setattr("src.edgar_client.EdgarClient", lambda: mock)
    mock.pruned = MagicMock()
    monkeypatch.setattr("src.cache_policy.prune", mock.pruned)
    monkeypatch.setattr("src.prices.YFinancePriceProvider", lambda: prices)
    return mock


@pytest.fixture
def history(monkeypatch, tmp_path):
    store = ReportHistory(db_path=tmp_path / "h.sqlite")
    monkeypatch.setattr("src.db.ReportHistory", lambda: store)
    return store


@pytest.fixture
def app(client, history):
    st.cache_resource.clear()
    yield AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    st.cache_resource.clear()


def _button(app, text):
    return next(b for b in app.button if text in b.label)


def _analyze(app, ticker):
    app.text_input[0].input(ticker)
    _button(app, "Analyze").click()
    app.run()


def _text(app):
    return "\n".join(str(e.value) for kind in (app.markdown, app.caption, app.info, app.warning, app.error, app.header, app.subheader) for e in kind)


def test_starts_without_a_report(app):
    assert not app.exception and "Enter a ticker" in app.info[0].value


def test_full_report(app, history):
    _analyze(app, "ko")
    assert not app.exception and not app.error
    text = _text(app)
    assert "COCA COLA CO (KO)" in text and "Beverages" in text
    assert "of the figures compared were wrong" in text
    assert "Balance sheet" in text and "Cash flow" in text
    assert len([e for e in app.expander]) == 14
    assert "Not checked: Price/earnings ratio" in text and "eps_no_clear" not in text and "eps\\_no" not in text
    assert len(history.list_recent()) == 1 and "older engine" not in "".join(b.label for b in app.button)


def test_there_is_no_industry_comparison(app):
    assert not app.checkbox
    _analyze(app, "ko")
    assert "Industry:" not in _text(app)


def test_cache_is_limited_after_each_analysis_and_a_busy_cache_is_not_an_error(app, client):
    client.pruned.side_effect = sqlite3.OperationalError("database is locked")
    _analyze(app, "ko")
    client.pruned.assert_called_once_with(client.cache)
    assert not app.error and "COCA COLA CO" in _text(app)


def test_missing_data_is_listed_once(app):
    _analyze(app, "KO")
    missing = app.session_state["report"]["missing_data"]["reasons"]
    blocks = [m.value for m in app.markdown if m.value.startswith("- **")]
    for label in missing:
        assert sum(f"**{label}**:" in b for b in blocks) == 1


@pytest.mark.parametrize("ticker, text", [("", "not a ticker"), ("A B", "not a ticker")])
def test_invalid_input(app, history, ticker, text):
    _analyze(app, ticker)
    assert not app.exception and text in app.error[0].value and history.list_recent() == []


def test_bank_is_rejected_and_nothing_is_saved(app, client, history):
    client.get_submission.return_value = {**SUBMISSION, "name": "JPMORGAN CHASE & CO", "sic": "6021"}
    _analyze(app, "JPM")
    assert "out of scope" in app.error[0].value and history.list_recent() == []


def test_error_replaces_the_previous_report(app, client):
    _analyze(app, "KO")
    client.get_submission.side_effect = TickerNotFound("ZZZZZ")
    _analyze(app, "ZZZZZ")
    assert "not in the SEC's list" in app.error[0].value and "COCA COLA" not in _text(app)


OLD_REPORT = {
    "ticker": "KO", "fiscal_year": 2024, "generated_at": "2026-11-03T00:14:29+00:00", "verdict": "green",
    "score": {"points": 24, "max_points": 28, "pct": 24 / 28}, "context_warnings": [], "red_flags": [],
    "metrics": [{"key": "gross_profit_margin", "label": "Gross Profit Margin", "formatted_value": "60.0%", "rating": "green"}],
}


def test_old_report_is_labelled_and_can_be_regenerated(client, history):
    history.save(OLD_REPORT)
    st.cache_resource.clear()
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    _button(app, "older engine").click()
    app.run()
    assert not app.exception and "engine has changed" in _text(app) and "saved by an earlier version" in _text(app)
    client.get_company_facts.assert_not_called()  # no se mezcla con cifras de hoy
    _button(app, "Regenerate").click()
    app.run()
    assert not app.exception and "engine has changed" not in _text(app) and len(history.list_recent()) == 2
    st.cache_resource.clear()

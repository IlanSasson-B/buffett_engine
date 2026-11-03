"""Tests de src/db.py — ReportHistory (EdgarCache ya se prueba indirectamente
en tests/test_edgar_client.py)."""
from __future__ import annotations

from src.db import ReportHistory


def test_save_and_get_round_trips(tmp_path):
    history = ReportHistory(db_path=tmp_path / "history.sqlite")
    report = {
        "ticker": "KO",
        "fiscal_year": 2023,
        "generated_at": "2026-01-01T00:00:00+00:00",
        "verdict": "green",
        "score": {"points": 24, "max_points": 28, "pct": 24 / 28},
        "metrics": [],
    }
    report_id = history.save(report)
    fetched = history.get(report_id)
    assert fetched["ticker"] == "KO"
    assert fetched["score"]["pct"] == 24 / 28


def test_list_recent_orders_newest_first(tmp_path):
    history = ReportHistory(db_path=tmp_path / "history.sqlite")
    for ticker in ["AAA", "BBB", "CCC"]:
        history.save(
            {
                "ticker": ticker,
                "fiscal_year": 2023,
                "generated_at": "2026-01-01T00:00:00+00:00",
                "verdict": "green",
                "score": {"pct": 0.5},
            }
        )
    recent = history.list_recent(limit=2)
    assert len(recent) == 2
    assert recent[0]["ticker"] == "CCC"
    assert recent[1]["ticker"] == "BBB"


def test_get_missing_id_returns_none(tmp_path):
    history = ReportHistory(db_path=tmp_path / "history.sqlite")
    assert history.get(999) is None

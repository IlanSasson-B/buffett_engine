"""Tests de src/cache_policy.py."""
from __future__ import annotations

import json

import pytest

from src import cache_policy
from src.cache_policy import CannotPrune, compact, is_protected, prune
from src.db import EdgarCache, ReportHistory

MB = "x" * 1_000_000


@pytest.fixture
def cache(tmp_path, monkeypatch):
    (tmp_path / "ml_universe.json").write_text(json.dumps({"tickers": ["KO"]}))
    (tmp_path / "cache_policy.json").write_text(json.dumps({"max_mb": 2, "protected_prices": ["SPY"]}))
    monkeypatch.setattr(cache_policy, "CONFIG", tmp_path)
    monkeypatch.setattr(cache_policy, "load_predecessors", lambda: {"21344": ["999"]})
    store = EdgarCache(db_path=tmp_path / "c.sqlite")
    store.set("company_tickers", "company_tickers", {"0": {"ticker": "KO", "cik_str": 21344}})
    return store


def _fill(cache, *keys):
    for i, key in enumerate(keys):  # el primero es el más viejo
        cache.set(key, "x", {"v": MB})
        cache._conn.execute("UPDATE edgar_cache SET fetched_at = ? WHERE key = ?", (i, key))


def _keys(cache):
    return {k for (k,) in cache._conn.execute("SELECT key FROM edgar_cache")}


def test_oldest_downloads_go_first_and_the_limit_is_kept(cache):
    _fill(cache, "companyfacts:1", "companyfacts:2", "companyfacts:3", "companyfacts:4")
    result = prune(cache, max_mb=2.5)
    assert _keys(cache) == {"company_tickers", "companyfacts:3", "companyfacts:4"}
    assert result["deleted"] == 2 and result["kept_mb"] <= 2.5


def test_study_data_and_saved_reports_are_never_deleted(cache, tmp_path):
    history = ReportHistory(db_path=tmp_path / "c.sqlite")
    report_id = history.save({"ticker": "KO", "generated_at": "2026-01-01T00:00:00+00:00"})
    study = ["companyfacts:21344", "submission:21344", "subfile:CIK0000021344-submissions-001.json", "companyfacts:999",
             "price:daily_v2:KO", "price:daily_v2:SPY"]
    _fill(cache, *study, "companyfacts:213440", "price:daily_v2:PEP", "price:daily:KO", "submission:5")
    prune(cache, max_mb=0)
    assert _keys(cache) == {"company_tickers", *study}
    assert history.get(report_id)["ticker"] == "KO"


def test_under_the_limit_nothing_is_deleted(cache):
    _fill(cache, "companyfacts:1")
    assert prune(cache)["deleted"] == 0 and "companyfacts:1" in _keys(cache)


def test_dry_run_deletes_nothing(cache):
    _fill(cache, "companyfacts:1", "companyfacts:2", "companyfacts:3")
    assert prune(cache, max_mb=0, dry_run=True)["deleted"] == 3 and len(_keys(cache)) == 4


def test_without_the_ticker_list_nothing_is_deleted(cache):
    _fill(cache, "companyfacts:1")
    cache._conn.execute("DELETE FROM edgar_cache WHERE key = 'company_tickers'")
    with pytest.raises(CannotPrune):
        prune(cache, max_mb=0)
    assert "companyfacts:1" in _keys(cache)


def test_compact_shrinks_the_file(cache):
    _fill(cache, "companyfacts:1", "companyfacts:2")
    cache._conn.commit()
    before = cache.db_path.stat().st_size
    prune(cache, max_mb=0)
    compact(cache)
    assert cache.db_path.stat().st_size < before / 10


def test_every_verified_filing_belongs_to_the_protected_study():
    from scripts.verify_10k import SETS

    universe = set(json.loads((cache_policy.CONFIG / "ml_universe.json").read_text())["tickers"])
    assert {filing[0] for s in SETS.values() for filing in s["filings"]} <= universe


def test_is_protected_matches_the_whole_cik():
    assert is_protected("submission:0000021344", {"21344"}, set())
    assert not is_protected("submission:213", {"21344"}, set()) and not is_protected("sic:5", {"21344"}, set())

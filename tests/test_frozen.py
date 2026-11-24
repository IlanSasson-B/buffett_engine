"""Tests de src/frozen.py y de que la regresión no depende de la caché de la app."""
from __future__ import annotations

import json
import os

import pytest

from src.frozen import FROZEN_DIR, FrozenCache, FrozenDataError, freeze


@pytest.fixture
def copy(tmp_path):
    freeze({"companyfacts:1": (1.0, '{"a": 1}'), "subfile:CIK1-001.json": (2.0, '{"b": 2}')}, tmp_path / "f", "why", "2026-11-24")
    return tmp_path / "f"


def test_reads_what_was_frozen(copy):
    cache = FrozenCache(copy)
    assert cache.get("companyfacts:1") == {"a": 1} and cache.get("subfile:CIK1-001.json") == {"b": 2}
    assert cache.manifest["reason"] == "why" and cache.manifest["entries"]["companyfacts:1"]["fetched_at"] == 1.0


def test_missing_data_is_an_error_not_a_download(copy):
    from src.edgar_client import EdgarClient

    client = EdgarClient(cache=FrozenCache(copy))
    client._get = lambda url: pytest.fail("went to the network")
    with pytest.raises(FrozenDataError, match="not in the frozen copy"):
        client._company_facts_by_cik("2")


def test_is_read_only(copy):
    with pytest.raises(FrozenDataError, match="read-only"):
        FrozenCache(copy).set("companyfacts:1", "companyfacts", {})
    with pytest.raises(FrozenDataError, match="already holds"):
        freeze({"x": (1.0, "{}")}, copy, "again", "2026-11-25")
    assert not any(os.stat(p).st_mode & 0o222 for p in copy.iterdir())


def test_altered_file_is_detected(copy):
    import gzip

    path = copy / FrozenCache(copy).manifest["entries"]["companyfacts:1"]["file"]
    os.chmod(path, 0o644)
    path.write_bytes(gzip.compress(b'{"a": 2}'))
    with pytest.raises(FrozenDataError, match="fingerprint"):
        FrozenCache(copy).get("companyfacts:1")


def test_every_frozen_file_matches_its_fingerprint():
    cache = FrozenCache()
    for key in cache.manifest["entries"]:
        cache.get(key)
    on_disk = {p.name for p in FROZEN_DIR.iterdir()} - {"manifest.json"}
    assert on_disk == {e["file"] for e in cache.manifest["entries"].values()}


def test_the_60_companies_are_frozen():
    cache = FrozenCache()
    by_ticker = {e["ticker"]: str(e["cik_str"]) for e in cache.get("company_tickers").values()}
    universe = json.loads((FROZEN_DIR.parent.parent / "config" / "ml_universe.json").read_text())["tickers"]
    assert len(universe) == 60 and all(f"companyfacts:{by_ticker[t]}" in cache.manifest["entries"] for t in universe)


def test_regression_never_opens_the_app_cache(monkeypatch):
    from scripts import check_regression as cr
    from src import edgar_client

    monkeypatch.setattr(edgar_client, "EdgarCache", lambda *a, **k: pytest.fail("opened the app cache"))
    monkeypatch.setattr(cr, "SETS", {})
    monkeypatch.setattr(cr, "build_annual_table", lambda facts: __import__("pandas").DataFrame({"revenue": [1.0]}, index=[2025]))
    assert len(cr.snapshot()["labels"]) == 60

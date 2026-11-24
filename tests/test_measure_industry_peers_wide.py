"""Tests de scripts/measure_industry_peers_wide.py (sin red)."""
import json
from pathlib import Path

import pytest

from scripts.measure_industry_peers_wide import METRICS, by_size, count_useful, fiscal_year_ends, in_band, is_recent, latest_closes
from src.edgar_client import EdgarClient
from src.frozen import FrozenCache
from src.normalizer import build_annual_table

ROOT = Path(__file__).resolve().parent.parent


def test_band_is_a_tenth_to_ten_times():
    assert in_band(10, 100) and in_band(1000, 100) and not in_band(9.9, 100) and not in_band(1001, 100)
    assert not in_band(None, 100) and not in_band(100, None)


def test_figures_older_than_three_years_do_not_count():
    assert is_recent("2022-12-31", "2025-12-31") and not is_recent("2022-12-30", "2025-12-31")


def test_closest_size_first_and_unknown_size_last():
    assert by_size([("FAR", 900), ("NONE", None), ("NEAR", 120), ("HALF", 50)], 100) == ["NEAR", "HALF", "FAR", "NONE"]


def test_only_peers_with_the_recent_figure_count():
    data = {f"P{i}": {"a": "2025-12-31", "b": "2019-12-31"} for i in range(6)} | {"EMPTY": {}}
    r = count_useful(["EMPTY", *[f"P{i}" for i in range(6)]], ["a", "b", "c"], "2025-12-31", data.get)
    assert r["counts"] == {"a": 6, "b": 0, "c": 0} and not r["reaches"] and r["looked"] == 7
    r = count_useful(["EMPTY", *[f"P{i}" for i in range(6)]], ["a", "b"], "2025-12-31", data.get)
    assert r["reaches"] and r["counts"]["a"] == 5 and r["looked"] == 6  # para al llegar


@pytest.mark.parametrize("ticker, year, close", [("KO", 2025, "2025-12-31"), ("DIS", 2026, "2026-10-03"), ("FIVE", 2026, "2026-01-31")])
def test_real_year_ends(ticker, year, close):
    assert fiscal_year_ends(EdgarClient(cache=FrozenCache()).get_company_facts(ticker))[year] == close


def test_every_company_of_the_study_has_a_close_and_dated_figures():
    client = EdgarClient(cache=FrozenCache())
    for ticker in json.loads((ROOT / "config" / "ml_universe.json").read_text())["tickers"]:
        facts = client.get_company_facts(ticker)
        ends, table = fiscal_year_ends(facts), build_annual_table(facts)
        assert int(table.index[-1]) in ends, ticker
        recent = set(table.index[-5:])  # solo importan los últimos años: los viejos no cuentan
        assert recent <= set(ends), (ticker, sorted(recent - set(ends)))
        assert latest_closes(facts), ticker
    assert len(METRICS) == 14

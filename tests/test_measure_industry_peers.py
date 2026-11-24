"""Tests de scripts/measure_industry_peers.py (sin red)."""
import pandas as pd

from scripts.measure_industry_peers import fiscal_year_ends, primary_tickers, reaches, usable_peers


def test_reaches_needs_half_of_the_metrics():
    assert reaches({"a": 5, "b": 4}) and not reaches({"a": 5, "b": 4, "c": 0}) and not reaches({})


def test_old_figures_are_not_usable():
    table = pd.DataFrame({"preferred_stock_value": [1.0, None]}, index=[2021, 2025])
    close = pd.Timestamp("2025-12-31")
    assert not usable_peers(table, {2021: "2021-12-31"}, "preferred_stock_value", close)
    assert usable_peers(table, {2021: "2022-12-31"}, "preferred_stock_value", close)  # justo 3 años
    assert not usable_peers(table, {}, "preferred_stock_value", close)


def test_fiscal_year_end_is_the_real_one():
    facts = {"facts": {"us-gaap": {"Assets": {"units": {"USD": [{"val": 10, "end": "2026-01-31"}, {"val": 9, "end": "2025-02-01"}]}}}}}
    table = pd.DataFrame({"total_assets": [9.0, 10.0]}, index=[2025, 2026])
    assert fiscal_year_ends(facts, table) == {2025: "2025-02-01", 2026: "2026-01-31"}


def test_first_ticker_of_a_company_is_used():
    class Client:
        _cik_map = {"INTU": "1", "BRK-B": "2", "BRK-A": "2"}

        def _load_cik_map(self):
            return self._cik_map

    assert primary_tickers(Client()) == {"1": "INTU", "2": "BRK-B"}

"""Tests de src/sectors.py."""
from __future__ import annotations

from src.sectors import sector_for_sic


def test_known_sics_map_to_expected_sectors():
    assert sector_for_sic("3571") == "Technology"  # AAPL
    assert sector_for_sic("7372") == "Technology"  # MSFT
    assert sector_for_sic("2080") == "Consumer Staples"  # KO
    assert sector_for_sic("2834") == "Healthcare"  # pharma
    assert sector_for_sic("2911") == "Energy"  # XOM
    assert sector_for_sic("5331") == "Consumer Discretionary & Retail"  # WMT
    assert sector_for_sic("7320") == "Business Services & Data"  # MCO


def test_previously_unmapped_universe_members():
    assert sector_for_sic("2670") == "Consumer Staples"  # KMB
    assert sector_for_sic("7990") == "Communication & Media"  # DIS
    assert sector_for_sic("5140") == "Consumer Discretionary & Retail"  # DPZ


def test_missing_or_unknown_sic_is_other():
    assert sector_for_sic(None) == "Other"
    assert sector_for_sic("") == "Other"
    assert sector_for_sic("9999") == "Other"


def test_ticker_overrides_fix_misleading_sics():
    from src.sectors import sector_for

    assert sector_for("GE", "3600") == "Industrials"
    assert sector_for("MMM", "3841") == "Industrials"
    assert sector_for("ABT", "2834") == "Healthcare"

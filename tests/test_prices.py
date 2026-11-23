"""Tests de src/prices.py con yfinance simulado (sin red)."""
from __future__ import annotations

from datetime import date
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.db import EdgarCache
from src.prices import YFinancePriceProvider


@pytest.fixture
def provider(tmp_path):
    cache = EdgarCache(db_path=tmp_path / "prices.sqlite")
    return YFinancePriceProvider(cache=cache)


def _fake_ticker(fast_info=None, history_df=None):
    fake = MagicMock()
    fake.fast_info = fast_info or {}
    fake.history.return_value = history_df if history_df is not None else pd.DataFrame()
    return fake


def test_get_current_price(provider):
    with patch.object(provider, "_ticker", return_value=_fake_ticker(fast_info={"lastPrice": 95.83})):
        assert provider.get_current_price("KO") == 95.83


def test_get_current_price_is_cached(provider):
    fake = _fake_ticker(fast_info={"lastPrice": 95.83})
    with patch.object(provider, "_ticker", return_value=fake) as mock_ticker:
        provider.get_current_price("KO")
        provider.get_current_price("KO")
    assert mock_ticker.call_count == 1


def test_get_market_cap(provider):
    with patch.object(provider, "_ticker", return_value=_fake_ticker(fast_info={"marketCap": 4.1e11})):
        assert provider.get_market_cap("KO") == 4.1e11


def test_get_price_history_returns_series(provider):
    index = pd.to_datetime(["2023-01-31", "2023-02-28", "2023-03-31"])
    hist_df = pd.DataFrame({"Close": [60.0, 61.0, 62.0]}, index=index)
    with patch.object(provider, "_ticker", return_value=_fake_ticker(history_df=hist_df)):
        series = provider.get_price_history("KO", date(2023, 1, 1), date(2023, 4, 1))
    assert list(series.values) == [60.0, 61.0, 62.0]


def test_get_price_near_picks_closest_date(provider):
    index = pd.to_datetime(["2023-10-31", "2023-11-30", "2023-12-31"])
    hist_df = pd.DataFrame({"Close": [50.0, 52.0, 54.0]}, index=index)
    with patch.object(provider, "_ticker", return_value=_fake_ticker(history_df=hist_df)):
        price = provider.get_price_near("KO", date(2023, 12, 28), window_days=15)
    assert price == 54.0


def test_get_price_history_empty_when_no_data(provider):
    with patch.object(provider, "_ticker", return_value=_fake_ticker(history_df=pd.DataFrame())):
        series = provider.get_price_history("KO", date(2023, 1, 1), date(2023, 4, 1))
    assert series.empty


# --- un-split prices and on-or-after lookup (Target B) -----------------------

from src.prices import first_on_or_after, unsplit_close


def test_unsplit_close_undoes_later_splits():
    index = pd.to_datetime(["2020-08-28", "2020-08-31", "2020-09-01"])
    close = pd.Series([125.0, 129.0, 134.0], index=index)  # ya ajustado por split 4:1
    splits = pd.Series([4.0], index=pd.to_datetime(["2020-08-31"]))
    raw = unsplit_close(close, splits)
    assert raw.iloc[0] == 500.0  # antes del split: 125 × 4
    assert raw.iloc[1] == 129.0  # el día del split ya cotiza en base nueva
    assert raw.iloc[2] == 134.0


def test_unsplit_close_compounds_multiple_splits():
    index = pd.to_datetime(["2010-01-04", "2015-01-05", "2021-01-04"])
    close = pd.Series([1.0, 1.0, 1.0], index=index)
    splits = pd.Series([7.0, 4.0], index=pd.to_datetime(["2014-06-09", "2020-08-31"]))
    raw = unsplit_close(close, splits)
    assert list(raw) == [28.0, 4.0, 1.0]


def test_unsplit_close_without_splits_is_unchanged():
    close = pd.Series([10.0, 11.0], index=pd.to_datetime(["2020-01-02", "2020-01-03"]))
    assert (unsplit_close(close, pd.Series(dtype=float)) == close).all()


def test_first_on_or_after_skips_weekend():
    series = pd.Series([1.0, 2.0], index=pd.to_datetime(["2023-03-03", "2023-03-06"]))
    result = first_on_or_after(series, pd.Timestamp("2023-03-04"))
    assert result == (pd.Timestamp("2023-03-06"), 2.0)


def test_first_on_or_after_never_looks_backward():
    series = pd.Series([1.0], index=pd.to_datetime(["2023-03-01"]))
    assert first_on_or_after(series, pd.Timestamp("2023-03-02")) is None


def test_first_on_or_after_respects_max_days():
    series = pd.Series([1.0], index=pd.to_datetime(["2023-04-01"]))
    assert first_on_or_after(series, pd.Timestamp("2023-03-01"), max_days=10) is None


def test_split_factor_after_reads_later_splits_only():
    from src.prices import split_factor_after

    index = pd.to_datetime(["2023-01-03", "2024-02-26"])
    daily = pd.DataFrame({"close": [50.0, 60.0], "raw_close": [150.0, 60.0]}, index=index)
    assert split_factor_after(daily, pd.Timestamp("2023-01-01")) == 3.0
    assert split_factor_after(daily, pd.Timestamp("2024-02-26")) == 1.0
    assert split_factor_after(daily, pd.Timestamp("2025-01-01")) is None

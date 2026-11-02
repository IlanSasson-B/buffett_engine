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

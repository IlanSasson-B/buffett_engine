"""Fuente de precios de mercado, detrás de una interfaz intercambiable.

EDGAR no trae precios (brief, sección 5). Por ahora se usa `yfinance`
(gratis, no oficial) vía `YFinancePriceProvider`. Cuando el proyecto se
lance, la idea es cambiar a un proveedor de pago (FMP/Polygon/etc.)
implementando la misma interfaz `PriceProvider`, sin tocar el resto del
motor (scorer.py, report.py solo dependen de esta interfaz, no de yfinance).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import date, datetime

import pandas as pd

from src.db import EdgarCache

PRICE_CACHE_TTL_SECONDS = 6 * 3600  # precios se refrescan más seguido que companyfacts


class PriceProvider(ABC):
    """Interfaz que cualquier fuente de precios debe implementar."""

    @abstractmethod
    def get_current_price(self, ticker: str) -> float | None:
        """Último precio conocido por acción."""

    @abstractmethod
    def get_market_cap(self, ticker: str) -> float | None:
        """Capitalización de mercado actual."""

    @abstractmethod
    def get_price_history(self, ticker: str, start: date, end: date) -> pd.Series:
        """Precios de cierre mensuales entre `start` y `end`, indexados por fecha."""

    def get_price_near(self, ticker: str, target_date: date, window_days: int = 10) -> float | None:
        """Precio de cierre más cercano a `target_date` (± `window_days`)."""
        start = (pd.Timestamp(target_date) - pd.Timedelta(days=window_days)).date()
        end = (pd.Timestamp(target_date) + pd.Timedelta(days=window_days)).date()
        history = self.get_price_history(ticker, start, end)
        if history.empty:
            return None
        idx = history.index.get_indexer([pd.Timestamp(target_date)], method="nearest")[0]
        return float(history.iloc[idx])


class YFinancePriceProvider(PriceProvider):
    def __init__(self, cache: EdgarCache | None = None):
        self.cache = cache or EdgarCache(ttl_seconds=PRICE_CACHE_TTL_SECONDS)

    def _ticker(self, ticker: str):
        import yfinance as yf

        return yf.Ticker(ticker.upper())

    def get_current_price(self, ticker: str) -> float | None:
        cache_key = f"price:current:{ticker.upper()}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached.get("price")
        fast_info = self._ticker(ticker).fast_info
        price = fast_info.get("lastPrice")
        self.cache.set(cache_key, "yfinance_price", {"price": price})
        return price

    def get_market_cap(self, ticker: str) -> float | None:
        cache_key = f"price:market_cap:{ticker.upper()}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached.get("market_cap")
        fast_info = self._ticker(ticker).fast_info
        market_cap = fast_info.get("marketCap")
        self.cache.set(cache_key, "yfinance_market_cap", {"market_cap": market_cap})
        return market_cap

    def get_price_history(self, ticker: str, start: date, end: date) -> pd.Series:
        cache_key = f"price:history:{ticker.upper()}:{start.isoformat()}:{end.isoformat()}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            index = pd.to_datetime(cached["dates"])
            return pd.Series(cached["closes"], index=index)

        hist = self._ticker(ticker).history(
            start=datetime.combine(start, datetime.min.time()),
            end=datetime.combine(end, datetime.min.time()),
            interval="1mo",
        )
        closes = hist["Close"] if "Close" in hist.columns else pd.Series(dtype=float)
        if not closes.empty and isinstance(closes.index, pd.DatetimeIndex):
            closes.index = closes.index.tz_localize(None)

        dates = [d.isoformat() for d in closes.index] if isinstance(closes.index, pd.DatetimeIndex) else []
        self.cache.set(
            cache_key,
            "yfinance_history",
            {"dates": dates, "closes": closes.tolist()},
        )
        return closes

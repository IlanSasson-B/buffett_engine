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


def unsplit_close(close: pd.Series, splits: pd.Series) -> pd.Series:
    """Precio realmente negociado en cada fecha, a partir de un `close`
    ajustado por splits.

    Yahoo entrega `Close` ya ajustado por todos los splits posteriores; el EPS
    de un 10-K está en la base de acciones de su fecha de filing. Para un P/E
    de entrada correcto hay que deshacer los splits posteriores a cada fecha:
    raw(t) = close(t) × producto de los ratios de split con fecha > t.
    """
    splits = splits[splits > 0].sort_index()
    if splits.empty:
        return close.copy()
    factor = pd.Series(1.0, index=close.index)
    for split_date, ratio in splits.items():
        factor[close.index < split_date] *= ratio
    return close * factor


def first_on_or_after(
    series: pd.Series, when: pd.Timestamp, max_days: int = 10
) -> tuple[pd.Timestamp, float] | None:
    """Primer valor en o después de `when`, si cae dentro de `max_days`."""
    after = series[series.index >= when].dropna()
    if after.empty:
        return None
    first_date = after.index[0]
    if (first_date - when).days > max_days:
        return None
    return first_date, float(after.iloc[0])


def split_factor_after(daily: pd.DataFrame, when: pd.Timestamp) -> float | None:
    """Producto de los splits posteriores a `when` (1.0 si no hubo)."""
    after = daily[daily.index >= when]
    if after.empty or after["close"].iloc[0] == 0:
        return None
    return float(after["raw_close"].iloc[0] / after["close"].iloc[0])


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

    @abstractmethod
    def get_daily_history(self, ticker: str) -> pd.DataFrame:
        """Historia diaria completa: `adj_close` (splits + dividendos, para retornos
        totales), `close` (solo splits) y `raw_close` (precio realmente negociado)."""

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

    def get_daily_history(self, ticker: str) -> pd.DataFrame:
        cache_key = f"price:daily_v2:{ticker.upper()}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return pd.DataFrame(
                {k: cached[k] for k in ("adj_close", "close", "raw_close")},
                index=pd.to_datetime(cached["dates"]),
            )

        hist = self._ticker(ticker).history(period="max", auto_adjust=False, actions=True)
        if hist.empty or "Close" not in hist.columns:
            frame = pd.DataFrame(columns=["adj_close", "close", "raw_close"], dtype=float)
        else:
            hist.index = pd.DatetimeIndex(hist.index).tz_localize(None).normalize()
            splits = hist["Stock Splits"] if "Stock Splits" in hist.columns else pd.Series(dtype=float)
            frame = pd.DataFrame(
                {
                    "adj_close": hist["Adj Close"],
                    "close": hist["Close"],
                    "raw_close": unsplit_close(hist["Close"], splits),
                }
            )

        self.cache.set(
            cache_key,
            "yfinance_daily",
            {
                "dates": [d.isoformat() for d in frame.index],
                "adj_close": frame["adj_close"].tolist(),
                "close": frame["close"].tolist(),
                "raw_close": frame["raw_close"].tolist(),
            },
        )
        return frame

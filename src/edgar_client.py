"""Cliente para la API de SEC EDGAR (data.sec.gov).

Resuelve ticker -> CIK, descarga companyfacts y frames, con caché local
(src/db.py) y límite de velocidad (~10 solicitudes/seg) con reintentos
de espera exponencial.

El User-Agent requerido por la SEC se lee de la variable de entorno
SEC_USER_AGENT (archivo .env). Nunca se escribe en el código.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import requests
from dotenv import load_dotenv
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from src.db import EdgarCache

load_dotenv()

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
COMPANY_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:0>10}.json"
FRAMES_URL = "https://data.sec.gov/api/xbrl/frames/us-gaap/{tag}/{unit}/{period}.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:0>10}.json"

MAX_REQUESTS_PER_SECOND = 10

PREDECESSORS_PATH = Path(__file__).resolve().parent.parent / "config" / "cik_predecessors.json"


def load_predecessors(path: Path | str = PREDECESSORS_PATH) -> dict[str, list[str]]:
    with open(path, encoding="utf-8") as fh:
        return {k: v for k, v in json.load(fh).items() if not k.startswith("_")}


def merge_company_facts(current: dict, predecessors: list[dict]) -> dict:
    """Une observaciones de la empresa actual con las de sus CIK anteriores."""
    merged = {**current, "facts": {}}
    for source in [current, *predecessors]:
        for taxonomy, tags in source.get("facts", {}).items():
            for tag, body in tags.items():
                target = merged["facts"].setdefault(taxonomy, {}).setdefault(tag, {"units": {}})
                for unit, observations in body.get("units", {}).items():
                    target["units"].setdefault(unit, []).extend(observations)
    return merged


class SecRequestError(RuntimeError):
    """Error recuperable en una solicitud a la SEC (HTTP 429/5xx)."""


class MissingUserAgent(RuntimeError):
    """Falta SEC_USER_AGENT en el entorno."""


class TickerNotFound(KeyError):
    """El ticker no está en company_tickers.json."""


class RateLimiter:
    """Token bucket simple para no superar ~10 solicitudes/seg a la SEC."""

    def __init__(self, max_per_second: float = MAX_REQUESTS_PER_SECOND):
        self._min_interval = 1.0 / max_per_second
        self._lock = threading.Lock()
        self._last_call = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_call
            if elapsed < self._min_interval:
                time.sleep(self._min_interval - elapsed)
            self._last_call = time.monotonic()


class EdgarClient:
    def __init__(self, cache: EdgarCache | None = None, rate_limiter: RateLimiter | None = None):
        self.cache = cache or EdgarCache()
        self.rate_limiter = rate_limiter or RateLimiter()
        self._cik_map: dict[str, str] | None = None

    def _user_agent(self) -> str:
        user_agent = os.environ.get("SEC_USER_AGENT")
        if not user_agent:
            raise MissingUserAgent(
                "SEC_USER_AGENT no está definida. Crea un archivo .env con "
                "SEC_USER_AGENT='Tu Nombre tu-email@example.com' (ver .env.example)."
            )
        return user_agent

    @retry(
        reraise=True,
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1, min=1, max=30),
        retry=retry_if_exception_type(SecRequestError),
    )
    def _get(self, url: str) -> dict:
        self.rate_limiter.wait()
        response = requests.get(
            url,
            headers={"User-Agent": self._user_agent(), "Accept-Encoding": "gzip, deflate"},
            timeout=15,
        )
        if response.status_code == 429 or response.status_code >= 500:
            raise SecRequestError(f"{response.status_code} al pedir {url}")
        response.raise_for_status()
        return response.json()

    def _cached_get(self, cache_key: str, endpoint: str, url: str) -> dict:
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached
        payload = self._get(url)
        self.cache.set(cache_key, endpoint, payload)
        return payload

    def _load_cik_map(self) -> dict[str, str]:
        if self._cik_map is not None:
            return self._cik_map
        data = self._cached_get("company_tickers", "company_tickers", TICKERS_URL)
        # company_tickers.json tiene forma {"0": {"cik_str": .., "ticker": .., "title": ..}, ...}
        self._cik_map = {
            entry["ticker"].upper(): str(entry["cik_str"]) for entry in data.values()
        }
        return self._cik_map

    def cik_to_ticker_map(self) -> dict[str, str]:
        """Mapa inverso CIK (sin ceros a la izquierda, como string) -> ticker."""
        cik_map = self._load_cik_map()
        return {cik: ticker for ticker, cik in cik_map.items()}

    def resolve_cik(self, ticker: str) -> str:
        cik_map = self._load_cik_map()
        cik = cik_map.get(ticker.upper())
        if cik is None:
            raise TickerNotFound(f"Ticker no encontrado en company_tickers.json: {ticker}")
        return cik

    def get_company_facts(self, ticker: str) -> dict:
        cik = self.resolve_cik(ticker)
        current = self._company_facts_by_cik(cik)
        previous = load_predecessors().get(cik, [])
        if not previous:
            return current
        return merge_company_facts(current, [self._company_facts_by_cik(p) for p in previous])

    def _company_facts_by_cik(self, cik: str) -> dict:
        url = COMPANY_FACTS_URL.format(cik=int(cik))
        return self._cached_get(f"companyfacts:{cik}", "companyfacts", url)

    def get_frame(self, tag: str, unit: str, period: str) -> dict:
        url = FRAMES_URL.format(tag=tag, unit=unit, period=period)
        return self._cached_get(f"frame:{tag}:{unit}:{period}", "frames", url)

    def get_submission(self, ticker_or_cik: str) -> dict:
        """Metadata del filer (incluye `sic`, `sicDescription`, nombre, tickers).

        Acepta un ticker (se resuelve a CIK) o un CIK ya resuelto.
        """
        if ticker_or_cik.isdigit():
            cik = ticker_or_cik
        else:
            cik = self.resolve_cik(ticker_or_cik)
        url = SUBMISSIONS_URL.format(cik=int(cik))
        return self._cached_get(f"submission:{cik}", "submissions", url)

    def get_sic(self, ticker_or_cik: str) -> str | None:
        return self.get_submission(ticker_or_cik).get("sic")

"""Límite de la caché local: borra primero lo descargado hace más tiempo.

Todo lo que borra se puede volver a descargar. Nunca toca los datos del estudio
(los usan los scripts de las Capas 1 y 2; la regresión tiene su copia en frozen/), los reportes guardados ni .cache/filings.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from src.db import EdgarCache
from src.edgar_client import load_predecessors

CONFIG = Path(__file__).resolve().parent.parent / "config"
CIK_KEY = re.compile(r"^(?:companyfacts|submission|subfile|sic):(?:CIK)?0*(\d+)")
PRICE_KEY = re.compile(r"^price:(daily_v2|history):([^:]+)")


class CannotPrune(RuntimeError):
    """No se sabe qué hay que proteger, así que no se borra nada."""


def load_policy() -> dict:
    return json.loads((CONFIG / "cache_policy.json").read_text(encoding="utf-8"))


def protected_names(cache: EdgarCache) -> tuple[set[str], set[str]]:
    """(CIK, tickers) de los datos del estudio."""
    tickers = json.loads((CONFIG / "ml_universe.json").read_text(encoding="utf-8"))["tickers"]
    row = cache._conn.execute("SELECT payload FROM edgar_cache WHERE key = 'company_tickers'").fetchone()
    if row is None:
        raise CannotPrune("the SEC ticker list is not in the cache, so the study's companies cannot be identified")
    by_ticker = {e["ticker"].upper(): str(e["cik_str"]) for e in json.loads(row[0]).values()}
    unknown = [t for t in tickers if t not in by_ticker]
    if unknown:
        raise CannotPrune(f"study companies missing from the SEC ticker list: {', '.join(unknown)}")
    ciks = {by_ticker[t] for t in tickers}
    predecessors = load_predecessors()
    return ciks | {p for c in ciks for p in predecessors.get(c, [])}, {*tickers, *load_policy()["protected_prices"]}


def is_protected(key: str, ciks: set[str], tickers: set[str]) -> bool:
    if key == "company_tickers":
        return True
    cik, price = CIK_KEY.match(key), PRICE_KEY.match(key)
    return bool(cik and cik.group(1) in ciks) or bool(price and price.group(2) in tickers)


def prune(cache: EdgarCache, max_mb: float | None = None, dry_run: bool = False) -> dict:
    """Borra lo no protegido, de lo más viejo a lo más nuevo, hasta caber en `max_mb`."""
    limit = (load_policy()["max_mb"] if max_mb is None else max_mb) * 1e6
    ciks, tickers = protected_names(cache)
    rows = cache._conn.execute("SELECT key, length(CAST(payload AS BLOB)), fetched_at FROM edgar_cache ORDER BY fetched_at").fetchall()
    free = [(key, size) for key, size, _ in rows if not is_protected(key, ciks, tickers)]
    total, used, doomed = sum(size for _, size, _ in rows), sum(size for _, size in free), []
    protected = total - used
    for key, size in free:
        if used <= limit:
            break
        doomed.append(key)
        used -= size
    if not dry_run and doomed:
        cache._conn.executemany("DELETE FROM edgar_cache WHERE key = ?", [(k,) for k in doomed])
        cache._conn.commit()
    return {"deleted": len(doomed), "freed_mb": (total - protected - used) / 1e6, "kept_mb": used / 1e6, "protected_mb": protected / 1e6}


def compact(cache: EdgarCache) -> None:
    """Devuelve al disco el espacio liberado (reescribe el archivo entero)."""
    cache._conn.execute("VACUUM")

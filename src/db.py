"""Caché local en SQLite para respuestas de la API de EDGAR."""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / ".cache" / "buffett_engine.sqlite"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS edgar_cache (
    key TEXT PRIMARY KEY,
    endpoint TEXT NOT NULL,
    fetched_at REAL NOT NULL,
    payload TEXT NOT NULL
);
"""


class EdgarCache:
    """Caché clave-valor con TTL para respuestas JSON de data.sec.gov."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH, ttl_seconds: float = 24 * 3600):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.ttl_seconds = ttl_seconds
        self._conn = sqlite3.connect(self.db_path)
        self._conn.execute(_SCHEMA)
        self._conn.commit()

    def get(self, key: str) -> dict | None:
        row = self._conn.execute(
            "SELECT fetched_at, payload FROM edgar_cache WHERE key = ?", (key,)
        ).fetchone()
        if row is None:
            return None
        fetched_at, payload = row
        if time.time() - fetched_at > self.ttl_seconds:
            return None
        return json.loads(payload)

    def set(self, key: str, endpoint: str, payload: dict) -> None:
        self._conn.execute(
            "INSERT INTO edgar_cache (key, endpoint, fetched_at, payload) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(key) DO UPDATE SET fetched_at = excluded.fetched_at, payload = excluded.payload",
            (key, endpoint, time.time(), json.dumps(payload)),
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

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

_REPORT_HISTORY_SCHEMA = """
CREATE TABLE IF NOT EXISTS report_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker TEXT NOT NULL,
    fiscal_year INTEGER,
    generated_at TEXT NOT NULL,
    verdict TEXT,
    score_pct REAL,
    report_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_report_history_ticker ON report_history(ticker);
"""


class EdgarCache:
    """Caché clave-valor con TTL para respuestas JSON de data.sec.gov."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH, ttl_seconds: float = 24 * 3600):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.ttl_seconds = ttl_seconds
        # check_same_thread=False: Streamlit puede re-ejecutar el script en un
        # hilo distinto al que creó el objeto (st.cache_resource lo comparte
        # entre reruns). El acceso real sigue siendo efectivamente secuencial
        # (una sesión de usuario de escritorio, no un servidor concurrente).
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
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


class ReportHistory:
    """Historial de reportes generados (src/report.py), por ticker y fecha."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.executescript(_REPORT_HISTORY_SCHEMA)
        columns = {row[1] for row in self._conn.execute("PRAGMA table_info(report_history)")}
        if "engine_version" not in columns:  # bases creadas antes de guardar la versión
            self._conn.execute("ALTER TABLE report_history ADD COLUMN engine_version TEXT")
        self._conn.commit()

    def save(self, report: dict) -> int:
        cursor = self._conn.execute(
            "INSERT INTO report_history (ticker, fiscal_year, generated_at, verdict, score_pct, report_json, engine_version) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                report["ticker"],
                report.get("fiscal_year"),
                report["generated_at"],
                report.get("verdict"),
                report.get("score", {}).get("pct"),
                json.dumps(report, default=str),
                report.get("engine_version"),
            ),
        )
        self._conn.commit()
        return cursor.lastrowid

    def list_recent(self, limit: int = 20) -> list[dict]:
        rows = self._conn.execute(
            "SELECT id, ticker, fiscal_year, generated_at, verdict, score_pct, engine_version "
            "FROM report_history ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        columns = ["id", "ticker", "fiscal_year", "generated_at", "verdict", "score_pct", "engine_version"]
        return [dict(zip(columns, row)) for row in rows]

    def get(self, report_id: int) -> dict | None:
        row = self._conn.execute(
            "SELECT report_json FROM report_history WHERE id = ?", (report_id,)
        ).fetchone()
        return json.loads(row[0]) if row else None

    def close(self) -> None:
        self._conn.close()

"""Descarga companyfacts reales para los tickers de validación y los guarda
en tests/fixtures/ para que los tests corran offline y de forma determinista.

Uso: python -m scripts.fetch_fixtures
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.edgar_client import EdgarClient

TICKERS = ["KO", "MSFT", "AAPL", "MCO", "WMT", "EFX", "TRU"]
FIXTURES_DIR = Path(__file__).resolve().parent.parent / "tests" / "fixtures"


def main() -> None:
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    client = EdgarClient()
    for ticker in TICKERS:
        print(f"Descargando companyfacts de {ticker}...")
        facts = client.get_company_facts(ticker)
        out_path = FIXTURES_DIR / f"{ticker}.json"
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(facts, fh)
        print(f"  guardado en {out_path} ({out_path.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()

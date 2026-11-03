"""Descarga companyfacts de todo config/ml_universe.json a la caché local
(no a tests/fixtures/ — este dataset es de entrenamiento, no fixtures de
test, y es demasiado grande (~250MB) para versionar en git).

Uso: python -m scripts.fetch_ml_universe
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.edgar_client import EdgarClient

UNIVERSE_PATH = Path(__file__).resolve().parent.parent / "config" / "ml_universe.json"


def main() -> None:
    with open(UNIVERSE_PATH, encoding="utf-8") as fh:
        tickers = json.load(fh)["tickers"]

    client = EdgarClient()
    ok, failed = [], []
    for i, ticker in enumerate(tickers, 1):
        try:
            client.get_company_facts(ticker)
            ok.append(ticker)
            print(f"[{i}/{len(tickers)}] {ticker} ok")
        except Exception as exc:
            failed.append(ticker)
            print(f"[{i}/{len(tickers)}] {ticker} FAILED: {exc}")

    print(f"\n{len(ok)} ok, {len(failed)} failed: {failed}")


if __name__ == "__main__":
    main()

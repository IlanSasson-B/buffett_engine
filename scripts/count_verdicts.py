"""Veredicto y métricas con dato del último año de las 60 empresas (sin pares de industria).

Uso: python -m scripts.count_verdicts  -> results/phase8a/verdicts_60.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.edgar_client import EdgarClient
from src.normalizer import build_annual_table
from src.scorer import score_company


def main() -> None:
    client, rows = EdgarClient(), []
    for ticker in json.loads((ROOT / "config" / "ml_universe.json").read_text())["tickers"]:
        table = build_annual_table(client.get_company_facts(ticker))
        s = score_company(table.iloc[-1])
        rows.append({"ticker": ticker, "fiscal_year": int(table.index[-1]), "verdict": s["verdict"], "pct": s["pct"],
                     "rated": s["n_metrics"] - len(s["missing_metrics"]), "missing": ";".join(s["missing_metrics"])})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "phase8a" / "verdicts_60.csv", index=False)
    print(out["verdict"].value_counts().to_string())
    print(out[out["verdict"] == "insufficient_data"][["ticker", "rated"]].to_string(index=False))


if __name__ == "__main__":
    main()

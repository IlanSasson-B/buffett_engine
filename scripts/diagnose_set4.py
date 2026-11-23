"""Informativo, posterior a la primera pasada: valores que la SEC publica (companyfacts)
iguales a las cifras que el motor no trajo o trajo mal, y qué tag los trae.

Uso: python -m scripts.diagnose_set4  -> results/phase8a/diagnose_set4.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.edgar_client import EdgarClient


def main() -> None:
    r = json.loads((ROOT / "results" / "phase8a" / "layer1_criterion.json").read_text())
    v = pd.read_csv(ROOT / "results" / "phase8a" / "10k_verification_set4_firstpass.csv")
    client, rows = EdgarClient(), []
    for item in r["wrong"] + r["no_data"]:
        m = v[(v.ticker == item["ticker"]) & (v.fiscal_year == item["fiscal_year"]) & (v.field == item["field"])].iloc[0]
        tags = set()
        target = m["value_10k"]
        if pd.notna(target) and target != 0:
            for tag, body in client.get_company_facts(m["ticker"])["facts"]["us-gaap"].items():
                for o in body["units"].get("USD", []):
                    if o["end"] == m["period_end"] and o["filed"] <= m["filed"] and abs(abs(o["val"]) - abs(target)) < 0.5e6:
                        tags.add(tag)
        rows.append({"ticker": m["ticker"], "fiscal_year": m["fiscal_year"], "field": m["field"], "value_10k": target,
                     "value_engine": m["value_engine"], "tags_with_the_10k_value": ";".join(sorted(tags)) or "none"})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "phase8a" / "diagnose_set4.csv", index=False)
    print(out.to_string())


if __name__ == "__main__":
    main()

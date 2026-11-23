"""Informativo: mismas cifras de la cuarta tanda con el motor de antes de la última
ronda (commit 188eff1) y con el congelado. No cambia el resultado de la primera pasada.

Uso: python -m scripts.compare_round_effect  -> results/phase8a/round_effect_set4.csv
"""
from __future__ import annotations

import json
import subprocess
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.edgar_client import EdgarClient

BEFORE = "188eff1"
OUT = ROOT / "results" / "phase8a" / "round_effect_set4.csv"


def show(path: str) -> str:
    return subprocess.run(["git", "show", f"{BEFORE}:{path}"], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def main() -> None:
    old = types.ModuleType("old_normalizer")
    old.__file__ = str(ROOT / "src" / "normalizer.py")
    exec(compile(show("src/normalizer.py"), "old_normalizer", "exec"), old.__dict__)
    tag_map = json.loads(show("config/xbrl_tag_map.json"))
    v = pd.read_csv(ROOT / "results" / "phase8a" / "10k_verification_set4_firstpass.csv")
    client, tables = EdgarClient(), {}
    before = []
    for r in v.itertuples():
        key = (r.ticker, r.filed)
        if key not in tables:
            tables[key] = old.build_annual_table(client.get_company_facts(r.ticker), tag_map, as_of=r.filed)
        t = tables[key]
        before.append(t[r.field].get(r.fiscal_year) if r.field in t.columns else None)
    v["value_engine_before"] = before
    same = (v["value_engine"] == v["value_engine_before"]) | (v["value_engine"].isna() & v["value_engine_before"].isna())
    diff = v[~same][["ticker", "fiscal_year", "field", "value_10k", "value_engine_before", "value_engine", "status"]]
    diff.to_csv(OUT, index=False)
    print(diff.to_string())


if __name__ == "__main__":
    main()

"""Escribe config/measured_error.json (aviso del reporte) desde la primera pasada
ciega de la Capa 1. No usa mediciones posteriores: esas empresas ya sirvieron para corregir.

Uso: python -m scripts.update_measured_error
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results" / "phase8a"


def main() -> None:
    c = json.loads((R / "layer1_criterion.json").read_text())
    v = pd.read_csv(R / "10k_verification_set4_firstpass.csv")
    fig, inp = c["all_figures"], c["metric_inputs"]
    out = {
        "_comment": "Generado por scripts/update_measured_error.py; no editar a mano.",
        "companies": sorted(v["ticker"].unique()),
        "filings": int(v.groupby(["ticker", "fiscal_year"]).ngroups),
        "wrong": fig["wrong"], "correct": fig["correct"], "no_data": fig["no data"],
        "wrong_rate": fig["wrong_rate"], "no_data_rate": fig["no_data_rate"],
        "wrong_rate_ci": fig["company_bootstrap_95"],
        "wrong_rate_metric_inputs": inp["wrong_rate"],
        "color_changes": len(c["color_changes"]),
        "criterion_met": c["met"],
        "source": "docs/phase8a_layer1_criterion.md",
    }
    (ROOT / "config" / "measured_error.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

"""Carga las explicaciones estáticas (en inglés) de cada métrica, usadas por
report.py para redactar el reporte sin ningún LLM.

El texto en `config/metric_explanations.json` fue escrito a partir del
contenido de `docs/Buffett_Metrics_Guide.xlsx` (la guía original está en
español; el reporte de salida se pidió en inglés). Es texto estático,
versionado y auditable — no se traduce ni se genera en tiempo de ejecución.
"""
from __future__ import annotations

import json
from pathlib import Path

EXPLANATIONS_PATH = Path(__file__).resolve().parent.parent / "config" / "metric_explanations.json"


def load_explanations(path: Path | str = EXPLANATIONS_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    return {k: v for k, v in data.items() if not k.startswith("_")}


def get_explanation(metric_key: str, explanations: dict | None = None) -> dict:
    explanations = explanations or load_explanations()
    return explanations.get(
        metric_key,
        {
            "label": metric_key,
            "formula": None,
            "what_it_means": None,
            "why_buffett_cares": None,
        },
    )

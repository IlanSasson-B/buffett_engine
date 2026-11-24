"""Compara verificaciones 10-K y conteos de etiquetas contra la foto base.

Correr antes y después de CADA cambio del motor (regla de CLAUDE.md):
    python -m scripts.check_regression                  # compara; falla si algo cambió
    python -m scripts.check_regression --accept "motivo" # fija la nueva base y anota el motivo

Usa solo la copia congelada (frozen/regression, src/frozen.py) y los 10-K de .cache/filings, para que una
diferencia venga del código y no de datos nuevos. No lee la caché de la app.
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd

from src import metrics
from src.edgar_client import EdgarClient
from src.features import FEATURE_METRICS, build_target_a_labels
from src.frozen import FrozenCache
from src.normalizer import build_annual_table
from scripts.verify_10k import SETS, evaluate

BASELINE = ROOT / "results" / "baseline" / "snapshot.json"
CHANGES = ROOT / "results" / "baseline" / "changes.md"
OFFLINE_TTL = 10**10


def snapshot(cache=None) -> dict:
    client = EdgarClient(cache=cache or FrozenCache())
    verification = {}
    for which in SETS:
        for r in evaluate(which, client).itertuples():
            verification[f"{which}/{r.ticker}/{r.fiscal_year}/{r.field}"] = r.status
    labels, values = {}, {}
    for ticker in json.loads((ROOT / "config" / "ml_universe.json").read_text())["tickers"]:
        table = build_annual_table(client.get_company_facts(ticker))
        label = build_target_a_labels(table).dropna()
        labels[ticker] = {"labelled": len(label), "positive": int(label.sum())}
        rated = {m: table.apply(metrics.METRIC_FUNCTIONS[m], axis=1) for m in FEATURE_METRICS}
        values[ticker] = {m: int(pd.Series(v, dtype=float).notna().sum()) for m, v in rated.items()}
    return {"verification": verification, "labels": labels, "metric_values": values}


def flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        out.update(flatten(v, f"{prefix}{k}/") if isinstance(v, dict) else {f"{prefix}{k}": v})
    return out


def differences(before: dict, after: dict) -> list[str]:
    a, b = flatten(before), flatten(after)
    return [f"{k}: {a.get(k)} -> {b.get(k)}" for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]


def summary(s: dict) -> str:
    status = pd.Series(list(s["verification"].values())).value_counts().to_dict()
    total = {k: sum(v[k] for v in s["labels"].values()) for k in ("labelled", "positive")}
    return f"verification {status}; labels {total}; metric values {sum(sum(v.values()) for v in s['metric_values'].values())}"


def main(argv: list[str]) -> int:
    current = snapshot()
    print("now:   ", summary(current))
    before = json.loads(BASELINE.read_text()) if BASELINE.exists() else None
    diff = differences(before, current) if before else ["no baseline yet"]
    if before:
        print("before:", summary(before))
    for line in diff[:200]:
        print("  ", line)
    print(f"{len(diff)} differences")
    if argv and argv[0] == "--accept":
        if len(argv) < 2 or not argv[1].strip():
            print("--accept needs a reason")
            return 2
        BASELINE.parent.mkdir(parents=True, exist_ok=True)
        BASELINE.write_text(json.dumps(current, indent=1, sort_keys=True))
        with open(CHANGES, "a", encoding="utf-8") as fh:
            fh.write(f"\n## {date.today()} — {argv[1]}\n\n" + (f"Before: {summary(before)}\n\n" if before else "")
                     + f"After: {summary(current)}\n\n" + "\n".join(f"- {d}" for d in diff) + "\n")
        return 0
    return 1 if diff else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

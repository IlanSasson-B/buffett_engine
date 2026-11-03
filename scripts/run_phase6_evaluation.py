"""Corre la evaluación completa de la Capa 2 (Target A) en ambas variantes
(naive vs as-of-correct) y guarda los resultados para docs/phase6_validation.md.

Uso: python -m scripts.run_phase6_evaluation
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.edgar_client import EdgarClient
from src.features import FEATURE_METRICS, build_dataset
from src.ml.cv import final_holdout_split, group_kfold_splits, walk_forward_splits
from src.ml.evaluate import run_cv_evaluation, summarize_acceptance

UNIVERSE_PATH = Path(__file__).resolve().parent.parent / "config" / "ml_universe.json"
OUT_DIR = Path(__file__).resolve().parent.parent / ".cache" / "phase6"


def run_variant(dataset: pd.DataFrame, label: str, n_trials: int = 8) -> dict:
    print(f"\n=== {label} ===")
    print("dataset shape:", dataset.shape, "positive rate:", dataset["target_a"].mean())

    train_pool, holdout = final_holdout_split(dataset, holdout_years=2)
    print("train_pool years:", sorted(train_pool["fiscal_year"].unique())[-5:], "...")
    print("holdout years:", sorted(holdout["fiscal_year"].unique()))

    wf_folds = walk_forward_splits(train_pool, min_train_years=6)
    print(f"{len(wf_folds)} walk-forward folds")
    t0 = time.time()
    wf_results = run_cv_evaluation(train_pool, FEATURE_METRICS, wf_folds, use_optuna=True, n_trials=n_trials)
    print(f"walk-forward eval done in {time.time() - t0:.1f}s")

    gk_folds = group_kfold_splits(train_pool, n_splits=5)
    print(f"{len(gk_folds)} group-k-fold folds (new companies)")
    t0 = time.time()
    gk_results = run_cv_evaluation(train_pool, FEATURE_METRICS, gk_folds, use_optuna=True, n_trials=n_trials)
    print(f"group-k-fold eval done in {time.time() - t0:.1f}s")

    wf_acceptance = summarize_acceptance(wf_results)
    gk_acceptance = summarize_acceptance(gk_results)

    return {
        "label": label,
        "dataset_shape": list(dataset.shape),
        "positive_rate": float(dataset["target_a"].mean()),
        "walk_forward_results": wf_results,
        "group_kfold_results": gk_results,
        "walk_forward_acceptance": wf_acceptance,
        "group_kfold_acceptance": gk_acceptance,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(UNIVERSE_PATH, encoding="utf-8") as fh:
        tickers = json.load(fh)["tickers"]

    client = EdgarClient()

    print("Building naive dataset...")
    naive_df = build_dataset(tickers, client, as_of_correct=False)
    print("Building as-of-correct dataset...")
    asof_df = build_dataset(tickers, client, as_of_correct=True)

    naive_result = run_variant(naive_df, "naive")
    asof_result = run_variant(asof_df, "as_of_correct")

    for result in (naive_result, asof_result):
        result["walk_forward_results"].to_csv(OUT_DIR / f"{result['label']}_walk_forward.csv", index=False)
        result["group_kfold_results"].to_csv(OUT_DIR / f"{result['label']}_group_kfold.csv", index=False)

    summary = {
        "naive": {
            "dataset_shape": naive_result["dataset_shape"],
            "positive_rate": naive_result["positive_rate"],
            "walk_forward_acceptance": naive_result["walk_forward_acceptance"],
            "group_kfold_acceptance": naive_result["group_kfold_acceptance"],
        },
        "as_of_correct": {
            "dataset_shape": asof_result["dataset_shape"],
            "positive_rate": asof_result["positive_rate"],
            "walk_forward_acceptance": asof_result["walk_forward_acceptance"],
            "group_kfold_acceptance": asof_result["group_kfold_acceptance"],
        },
    }
    with open(OUT_DIR / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=str)

    print("\n\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()

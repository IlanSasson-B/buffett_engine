"""Corre Target B completo según docs/phase7_preregistration.md.

Corrida CORREGIDA de la Fase 8a: datos corregidos, y walk-forward / GroupKFold
sobre todo lo anterior al holdout (antes se purgaban contra el holdout sin
necesidad). El holdout ya se había visto en la Fase 7: no es intocado.

Las 6 especificaciones pasan por el MISMO pipeline; la principal (12 meses,
entradas anuales) está fijada de antemano y las demás se reportan como
robustez, completas. Resultados en .cache/phase7/.

Uso: python -m scripts.run_phase7_target_b
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from src.edgar_client import EdgarClient
from src.ml.bootstrap import bootstrap_metrics
from src.ml.cv import Fold, final_holdout_split_by_date, group_kfold_splits, walk_forward_splits_by_date
from src.ml.evaluate import precision_at_top_decile
from src.ml.evaluate_b import BASELINES, MODELS, PRIMARY_MODEL, fold_majority, run_folds
from src.prices import YFinancePriceProvider
from src.target_b import HORIZONS_MONTHS, build_panel, prepare_spec

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / ".cache" / "phase8a_target_b"
RESULTS_PATH = ROOT / "results" / "phase8a" / "target_b_results.json"
UNIVERSE_PATH = ROOT / "config" / "ml_universe.json"

SPECS = [
    {"cadence": "annual", "horizon": 12, "primary": True},
    {"cadence": "annual", "horizon": 36, "primary": False},
    {"cadence": "annual", "horizon": 60, "primary": False},
    {"cadence": "quarterly", "horizon": 12, "primary": False},
    {"cadence": "quarterly", "horizon": 36, "primary": False},
    {"cadence": "quarterly", "horizon": 60, "primary": False},
]
COMPARISONS = [(PRIMARY_MODEL, other) for other in [*BASELINES, "lightgbm_without_pe", "logistic_regression"]]
SECTOR_MODELS = [PRIMARY_MODEL, "baseline_buffett_score", "baseline_pe_only"]
N_TRIALS = 8
N_BOOT = 1000


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sample_summary(spec_df: pd.DataFrame, horizon: int) -> dict:
    labeled = spec_df[spec_df["label"].notna()]
    windows = 0
    for _, group in spec_df.groupby("ticker"):
        span_months = (group["entry_date"].max() - group["entry_date"].min()).days / 30.44
        windows += int(span_months // horizon) + 1
    return {
        "rows": int(len(spec_df)),
        "labeled_rows": int(len(labeled)),
        "companies": int(spec_df["ticker"].nunique()),
        "cohorts": int(spec_df["cohort"].nunique()),
        "entry_years": [int(spec_df["entry_year"].min()), int(spec_df["entry_year"].max())],
        "non_overlapping_windows": windows,
        "positive_rate": float(labeled["label"].mean()) if len(labeled) else None,
    }


def boot(oof: pd.DataFrame, models: list[str], scheme: str = "two_way", comparisons=None) -> dict:
    return bootstrap_metrics(
        y=oof["label"].to_numpy(),
        predictions={m: oof[m].to_numpy() for m in models},
        companies=oof["ticker"].to_numpy(),
        years=oof["entry_year"].to_numpy(),
        cohorts=oof["cohort"].to_numpy(),
        scheme=scheme,
        comparisons=comparisons,
        n_boot=N_BOOT,
    )


def calibration_table(oof: pd.DataFrame, model: str, bins: int = 5) -> list[dict]:
    frame = oof[[model, "label"]].copy()
    frame["bin"] = pd.qcut(frame[model], q=bins, duplicates="drop")
    table = frame.groupby("bin", observed=True).agg(
        n=("label", "size"), mean_predicted=(model, "mean"), observed_rate=("label", "mean")
    )
    return [
        {"bin": str(idx), "n": int(r.n), "mean_predicted": float(r.mean_predicted), "observed_rate": float(r.observed_rate)}
        for idx, r in table.iterrows()
    ]


def precision_at_decile(oof: pd.DataFrame) -> dict:
    return {m: precision_at_top_decile(oof["label"].to_numpy(), oof[m].to_numpy()) for m in MODELS}


def run_spec(spec_df: pd.DataFrame, spec: dict) -> dict:
    name = f"{spec['cadence']}_{spec['horizon']}m"
    result: dict = {"spec": name, **spec, "sample": sample_summary(spec_df, spec["horizon"])}
    log(f"{name}: sample {result['sample']}")

    train_pool, holdout = final_holdout_split_by_date(spec_df, holdout_periods=2)

    # la purga contra el holdout solo aplica al modelo que se evalúa en el holdout
    before = spec_df[spec_df["entry_year"] < holdout["entry_year"].min()]

    wf_folds = walk_forward_splits_by_date(before, min_train_periods=3, embargo_days=365)
    log(f"{name}: {len(wf_folds)} walk-forward folds")
    oof_wf, fm_wf = run_folds(before, wf_folds, n_trials=N_TRIALS)

    gk_folds = group_kfold_splits(before, n_splits=5)
    log(f"{name}: {len(gk_folds)} group-k-fold folds")
    oof_gk, fm_gk = run_folds(before, gk_folds, n_trials=N_TRIALS)

    holdout_fold = Fold(name="holdout", train_index=train_pool.index, test_index=holdout.index)
    oof_ho, fm_ho = run_folds(spec_df, [holdout_fold], n_trials=N_TRIALS)
    log(f"{name}: training done; bootstrapping")

    for label, oof, fm in (("walk_forward", oof_wf, fm_wf), ("group_kfold", oof_gk, fm_gk), ("holdout", oof_ho, fm_ho)):
        oof.to_csv(OUT_DIR / f"{name}_{label}_oof.csv")
        fm.to_csv(OUT_DIR / f"{name}_{label}_fold_metrics.csv", index=False)
        result[label] = {
            "n_folds": int(fm["fold"].nunique()) if not fm.empty else 0,
            "calibration_status": fm[fm["model"] == PRIMARY_MODEL]["calibration"].value_counts().to_dict() if not fm.empty else {},
            "bootstrap_two_way": boot(oof, MODELS, "two_way", COMPARISONS) if not oof.empty else None,
            "precision_at_top_decile": precision_at_decile(oof) if not oof.empty else None,
        }

    result["walk_forward"]["fold_majority"] = fold_majority(fm_wf) if not fm_wf.empty else None
    if not oof_wf.empty:
        result["walk_forward"]["calibration_primary"] = calibration_table(oof_wf, PRIMARY_MODEL)
        result["sectors"] = {}
        for sector, group in oof_wf.groupby("sector"):
            entry = {"n": int(len(group)), "companies": int(group["ticker"].nunique())}
            entry["bootstrap_two_way"] = (
                boot(group, SECTOR_MODELS, "two_way") if group["label"].nunique() == 2 else None
            )
            result["sectors"][sector] = entry
        if spec["primary"]:
            result["walk_forward"]["bootstrap_cohort"] = boot(oof_wf, MODELS, "cohort", COMPARISONS)
    return result


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    tickers = json.loads(UNIVERSE_PATH.read_text(encoding="utf-8"))["tickers"]
    client = EdgarClient()
    prices = YFinancePriceProvider()

    as_of_cache: dict = {}
    panels = {}
    for cadence in ("annual", "quarterly"):
        log(f"building {cadence} panel")
        panels[cadence] = build_panel(tickers, client, prices, cadence, HORIZONS_MONTHS, as_of_cache=as_of_cache)
        panels[cadence].to_csv(OUT_DIR / f"panel_{cadence}.csv", index=False)
        log(f"{cadence} panel: {len(panels[cadence])} rows, {panels[cadence]['ticker'].nunique()} companies")

    all_results = []
    for spec in SPECS:
        spec_df = prepare_spec(panels[spec["cadence"]], spec["horizon"])
        result = run_spec(spec_df, spec)
        all_results.append(result)
        RESULTS_PATH.write_text(json.dumps(all_results, indent=2, default=float), encoding="utf-8")
        log(f"{result['spec']} saved")

    log("done")


if __name__ == "__main__":
    main()

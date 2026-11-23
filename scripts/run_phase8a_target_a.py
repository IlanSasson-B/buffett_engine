"""Corrida CORREGIDA de Target A (reemplaza a run_phase6_evaluation.py).

Correcciones: etiquetas con dato faltante excluidas, baseline "última etiqueta
conocida" sin fuga, aceptación por AUC fold por fold, holdout purgado, sesgo de
look-ahead con intervalo. El holdout (2 últimos años) YA se había visto en la
Fase 6: no es intocado.

Uso: python -m scripts.run_phase8a_target_a
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

import pandas as pd

from src import metrics
from src.edgar_client import EdgarClient
from src.features import (FEATURE_METRICS, GROSS_MARGIN_THRESHOLD, LAST_KNOWN_LABEL, ROE_THRESHOLD, YEARS_AHEAD,
                          build_dataset, build_target_a_labels)
from src.ml.bootstrap import bootstrap_metrics
from src.ml.cv import Fold, final_holdout_split, group_kfold_splits, walk_forward_splits
from src.ml.evaluate import EXTRA_BASELINES, REQUIRED_BASELINES, run_cv_evaluation, summarize_acceptance
from src.normalizer import build_annual_table

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "phase8a"
DOC = ROOT / "docs" / "phase8a_target_a_tables.md"
MODELS = ["lightgbm", "logistic_regression", *REQUIRED_BASELINES, *EXTRA_BASELINES]
N_TRIALS = 8


def label_accounting(tickers, client) -> dict:
    out = {"company_years_with_3_future_years": 0, "labelled": 0, "excluded_missing_data": 0,
           "excluded_with_an_observed_failure_in_another_year": 0}
    for t in tickers:
        table = build_annual_table(client.get_company_facts(t))
        roe = table.apply(metrics.return_on_equity, axis=1).astype(float)
        gm = table.apply(metrics.gross_profit_margin, axis=1).astype(float)
        for fy, label in build_target_a_labels(table).items():
            future = [fy + i for i in range(1, YEARS_AHEAD + 1)]
            if not all(y in table.index for y in future):
                continue
            out["company_years_with_3_future_years"] += 1
            if pd.notna(label):
                out["labelled"] += 1
                continue
            out["excluded_missing_data"] += 1
            if ((roe[future] < ROE_THRESHOLD) | (gm[future] < GROSS_MARGIN_THRESHOLD)).any():
                out["excluded_with_an_observed_failure_in_another_year"] += 1
    return out


def boot(oof, models, comparisons):
    return bootstrap_metrics(oof["target_a"], {m: oof[m] for m in models}, oof["ticker"], oof["fiscal_year"], comparisons=comparisons)


def evaluate(data, folds):
    fold_metrics, oof = run_cv_evaluation(data, FEATURE_METRICS, folds, use_optuna=True, n_trials=N_TRIALS)
    comparisons = [("lightgbm", m) for m in MODELS if m != "lightgbm"]
    return {
        "n_folds": int(fold_metrics["fold"].nunique()), "n": len(oof), "companies": int(oof["ticker"].nunique()),
        "positive_rate": float(oof["target_a"].mean()),
        "last_known_label_available": float(data.loc[oof.index, LAST_KNOWN_LABEL].notna().mean()),
        "auc_by_fold": fold_metrics.pivot_table(index="fold", columns="model", values="auc", dropna=False)[MODELS].to_dict("index"),
        "n_by_fold": fold_metrics[fold_metrics.model == "lightgbm"].set_index("fold")[["n", "n_positive"]].to_dict("index"),
        "acceptance_required": summarize_acceptance(fold_metrics, baselines=REQUIRED_BASELINES),
        "acceptance_with_extra": summarize_acceptance(fold_metrics, baselines=[*REQUIRED_BASELINES, *EXTRA_BASELINES]),
        "bootstrap": boot(oof, MODELS, comparisons),
    }, oof


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tickers = json.loads((ROOT / "config" / "ml_universe.json").read_text())["tickers"]
    client = EdgarClient()
    result = {"labels": label_accounting(tickers, client)}

    naive, as_of = (build_dataset(tickers, client, flag) for flag in (False, True))
    keys = ["ticker", "fiscal_year"]
    common = naive[keys].merge(as_of[keys])
    naive = common.merge(naive).sort_values(keys).reset_index(drop=True)
    as_of = common.merge(as_of).sort_values(keys).reset_index(drop=True)
    assert (naive["target_a"] == as_of["target_a"]).all()
    result["dataset"] = {"rows": len(as_of), "companies": int(as_of.ticker.nunique()),
                         "years": [int(as_of.fiscal_year.min()), int(as_of.fiscal_year.max())],
                         "positive_rate": float(as_of.target_a.mean()), "companies_without_rows": sorted(set(tickers) - set(as_of.ticker))}

    cutoff = sorted(as_of.fiscal_year.unique())[-2]
    oofs = {}
    for name, data in (("as_of", as_of), ("naive", naive)):
        before = data[data.fiscal_year < cutoff]
        train, holdout = final_holdout_split(data, holdout_years=2)
        schemes = {
            "walk_forward": walk_forward_splits(before, min_train_years=6),
            "group_kfold": group_kfold_splits(before, n_splits=5),
            "holdout": [Fold("holdout", train.index, holdout.index)],
        }
        result[name] = {}
        for scheme, folds in schemes.items():
            print(name, scheme, len(folds), "folds", flush=True)
            result[name][scheme], oofs[(name, scheme)] = evaluate(data, folds)

    result["look_ahead_bias"] = {}
    for scheme in ("walk_forward", "holdout"):
        a, n = oofs[("as_of", scheme)], oofs[("naive", scheme)]
        assert (a.index == n.index).all()
        merged = a[["ticker", "fiscal_year", "target_a"]].assign(naive=n["lightgbm"], as_of=a["lightgbm"])
        result["look_ahead_bias"][scheme] = boot(merged, ["naive", "as_of"], [("naive", "as_of")])

    (OUT / "target_a_results.json").write_text(json.dumps(result, indent=2, default=float))
    render(result)
    print("done")


def f(x):
    return "—" if x is None or pd.isna(x) else f"{x:.3f}"


def ci(m):
    return f"{f(m['estimate'])} [{f(m['ci_low'])}, {f(m['ci_high'])}]"


def render(r: dict) -> None:
    o = ["# Phase 8a — Target A corrected rerun", "", "Generated by `python -m scripts.run_phase8a_target_a`; do not edit by hand.",
         "CIs: two-way bootstrap (company × fiscal year), 1,000 resamples, 95%. The holdout years were already seen in Phase 6.", "",
         "## Labels", "", "| Count | Value |", "|---|---|", *[f"| {k} | {v} |" for k, v in r["labels"].items()], "",
         "## Dataset", "", "| | |", "|---|---|", *[f"| {k} | {v} |" for k, v in r["dataset"].items()], ""]
    for variant in ("as_of", "naive"):
        for scheme, b in r[variant].items():
            o += [f"## {variant} — {scheme}", "", f"n = {b['n']}, folds = {b['n_folds']}, companies = {b['companies']}, positive rate = {f(b['positive_rate'])}, last known label available for {b['last_known_label_available']:.0%} of rows", "",
                  "AUC fold by fold:", "", "| Fold | n (pos) | " + " | ".join(MODELS) + " |", "|---" * (len(MODELS) + 2) + "|"]
            for fold, row in b["auc_by_fold"].items():
                c = b["n_by_fold"][fold]
                o.append(f"| {fold} | {c['n']} ({c['n_positive']}) | " + " | ".join(f(row[m]) for m in MODELS) + " |")
            o += ["", "| Model | Pooled AUC | ΔAUC LightGBM − model | Log-loss |", "|---|---|---|---|"]
            for m in MODELS:
                bm = b["bootstrap"]["models"][m]
                d = b["bootstrap"]["comparisons"].get(f"lightgbm - {m}")
                o.append(f"| {m} | {ci(bm['auc'])} | {ci(d['auc']) if d else '—'} | {f(bm['log_loss']['estimate'])} |")
            o += ["", "| Baseline | LightGBM AUC wins | ties | folds | majority |", "|---|---|---|---|---|"]
            for m, c in b["acceptance_with_extra"]["comparisons"].items():
                o.append(f"| {m} | {c['wins']} | {c['ties']} | {c['folds']} | {'yes' if c['majority'] else 'no'} |")
            o += ["", f"Accepted vs. the three required baselines: **{b['acceptance_required']['accepted']}**; also vs. meets-bar-now: **{b['acceptance_with_extra']['accepted']}**", ""]
    o += ["## Look-ahead bias (LightGBM, naive − as-of, same rows and folds)", "", "| Validation | n | Naive AUC | As-of AUC | ΔAUC | Δ log-loss |", "|---|---|---|---|---|---|"]
    for scheme, b in r["look_ahead_bias"].items():
        c = b["comparisons"]["naive - as_of"]
        o.append(f"| {scheme} | {b['n']} | {ci(b['models']['naive']['auc'])} | {ci(b['models']['as_of']['auc'])} | {ci(c['auc'])} | {ci(c['log_loss'])} |")
    DOC.write_text("\n".join(o) + "\n")


if __name__ == "__main__":
    main()

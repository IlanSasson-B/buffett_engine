"""Aplica el criterio de la Capa 1 (docs/phase8a_final_preregistration.md) a una tanda.

Lee el CSV de verificación y escribe results/phase8a/layer1_criterion.json y
docs/phase8a_layer1_criterion.md. Uso: python -m scripts.layer1_criterion [csv]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.scorer import MIN_METRICS_FOR_VERDICT, get_metric_value, load_benchmarks, score_metric

DEFAULT_CSV = ROOT / "results" / "phase8a" / "10k_verification_set4_firstpass.csv"
OUT_JSON = ROOT / "results" / "phase8a" / "layer1_criterion.json"
OUT_MD = ROOT / "docs" / "phase8a_layer1_criterion.md"

MAX_WRONG_RATE = 0.02
CORRECT = {"MATCH"}
NO_DATA = {"ENGINE MISSING", "MISSING AT FILING DATE, MATCHES TODAY"}
ABSENT = {"OK (absent in both)"}
WRONG = {"MISMATCH", "ENGINE VALUE, NO 10-K LINE", "DERIVED (no 10-K line)"}
METRIC_INPUTS = {
    "gross_profit_margin": ("gross_profit", "revenue"),
    "sga_pct_of_gross_profit": ("sga_expense", "gross_profit"),
    "rnd_pct_of_gross_profit": ("research_and_development", "gross_profit"),
    "depreciation_pct_of_gross_profit": ("depreciation_and_amortization", "gross_profit"),
    "interest_expense_pct_of_operating_income": ("interest_expense", "operating_income"),
    "net_profit_margin": ("net_income", "revenue"),
    "long_term_debt_years_to_pay": ("long_term_debt", "net_income"),
    "total_debt_to_equity": ("total_liabilities", "stockholders_equity"),
    "return_on_equity": ("net_income", "stockholders_equity"),
    "return_on_assets": ("net_income", "total_assets"),
    "preferred_stock_value": ("preferred_stock_value",),
    "capex_pct_of_net_earnings": ("capex", "net_income"),
    "free_cash_flow": ("operating_cash_flow", "capex"),
    "operating_cf_to_net_income": ("operating_cash_flow", "net_income"),
}
INPUTS = sorted({f for fields in METRIC_INPUTS.values() for f in fields})


def classify(status: str, value_engine) -> str:
    if status in CORRECT:
        return "correct"
    if status in NO_DATA:
        return "no data"
    if status in ABSENT:
        return "absent in both"
    if status in WRONG:
        return "wrong"
    if status == "NOT READ":
        return "no data" if pd.isna(value_engine) else "wrong"
    raise ValueError(status)


def rates(classes: pd.Series) -> dict:
    n = {k: int((classes == k).sum()) for k in ("correct", "no data", "wrong", "absent in both")}
    compared = n["correct"] + n["wrong"]
    return {**n, "wrong_rate": n["wrong"] / compared if compared else None,
            "no_data_rate": n["no data"] / (compared + n["no data"]) if compared + n["no data"] else None}


def wilson(wrong: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p, d = wrong / n, 1 + z * z / n
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    center = (p + z * z / (2 * n)) / d
    return float(center - half), float(center + half)


def company_bootstrap(df: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    per = df.groupby("ticker")["class"].agg(wrong=lambda c: (c == "wrong").sum(), correct=lambda c: (c == "correct").sum())
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        s = per.iloc[rng.integers(0, len(per), len(per))].sum()
        out.append(s["wrong"] / (s["wrong"] + s["correct"]))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def colors(group: pd.DataFrame, column: str) -> dict[str, str]:
    row = group.set_index("field")[column].astype(float)
    return {m: score_metric(m, get_metric_value(row, m), spec)[0] for m, spec in load_benchmarks().items()}


def color_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (ticker, fy), g in df.groupby(["ticker", "fiscal_year"], sort=False):
        engine, document = colors(g, "value_engine"), colors(g, "value_10k")
        for m in engine:
            e, d = engine[m], document[m]
            if e == "unknown":
                result = "unknown in both" if d == "unknown" else "no data"
            elif d == "unknown":
                result = "CHANGE (no 10-K support)"
            else:
                result = "same" if e == d else "CHANGE"
            rows.append({"ticker": ticker, "fiscal_year": fy, "metric": m, "engine": e, "document": d, "result": result})
    return pd.DataFrame(rows)


def evaluate_criterion(df: pd.DataFrame) -> dict:
    df = df.copy()
    df["class"] = [classify(s, v) for s, v in zip(df["status"], df["value_engine"])]
    inputs = df[df["field"].isin(INPUTS)]
    table = color_table(df)
    rated = table.assign(r=table["engine"] != "unknown").groupby(["ticker", "fiscal_year"], sort=False)["r"].sum()
    changes = table[table["result"].str.startswith("CHANGE")]
    all_rates, input_rates = rates(df["class"]), rates(inputs["class"])
    checks = {
        "wrong_rate_all_figures": bool(all_rates["wrong_rate"] <= MAX_WRONG_RATE),
        "wrong_rate_metric_inputs": bool(input_rates["wrong_rate"] <= MAX_WRONG_RATE),
        "no_color_change": bool(changes.empty),
        "ten_metrics_in_every_company_year": bool((rated >= MIN_METRICS_FOR_VERDICT).all()),
    }
    n = all_rates["correct"] + all_rates["wrong"]
    return {
        "all_figures": {**all_rates, "wilson_95": wilson(all_rates["wrong"], n), "company_bootstrap_95": company_bootstrap(df)},
        "metric_inputs": input_rates,
        "by_company": {t: rates(g["class"]) for t, g in df.groupby("ticker", sort=False)},
        "color_results": table["result"].value_counts().to_dict(),
        "color_changes": changes.to_dict("records"),
        "rated_metrics": {f"{t} FY{fy}": int(v) for (t, fy), v in rated.items()},
        "checks": checks,
        "met": all(checks.values()),
        "wrong": df[df["class"] == "wrong"][["ticker", "fiscal_year", "field", "value_10k", "value_engine", "engine_tag", "status", "url"]].to_dict("records"),
        "no_data": df[df["class"] == "no data"][["ticker", "fiscal_year", "field", "value_10k", "status"]].to_dict("records"),
    }


def pct(x) -> str:
    return "—" if x is None else f"{x:.1%}"


def millions(x) -> str:
    return "—" if x is None or pd.isna(x) else f"{x / 1e6:,.1f}"


def render(r: dict, source: str) -> str:
    a, i = r["all_figures"], r["metric_inputs"]
    o = ["# Layer 1 — pre-registered criterion, first pass", "",
         f"Generated by `python -m scripts.layer1_criterion` from `{source}`; definitions in `docs/phase8a_final_preregistration.md`. Do not edit by hand.", "",
         f"**Criterion met: {'YES' if r['met'] else 'NO'}**", "",
         "| Check | Result |", "|---|---|", *[f"| {k} | {'pass' if v else 'FAIL'} |" for k, v in r["checks"].items()], "",
         "| Scope | Correct | No data | Wrong | Absent in both | Wrong rate | No-data rate |", "|---|---|---|---|---|---|---|"]
    for name, x in (("All figures", a), ("Inputs of the 14 metrics", i), *r["by_company"].items()):
        o.append(f"| {name} | {x['correct']} | {x['no data']} | {x['wrong']} | {x['absent in both']} | {pct(x['wrong_rate'])} | {pct(x['no_data_rate'])} |")
    o += ["", f"Wrong rate, all figures: Wilson 95% [{pct(a['wilson_95'][0])}, {pct(a['wilson_95'][1])}] (optimistic, errors cluster by company); "
          f"resampling the {len(r['by_company'])} companies [{pct(a['company_bootstrap_95'][0])}, {pct(a['company_bootstrap_95'][1])}].", "",
          "Rated metrics out of 14: " + ", ".join(f"{k} {v}" for k, v in r["rated_metrics"].items()) + ".", "",
          "Colors: " + ", ".join(f"{k} {v}" for k, v in r["color_results"].items()) + ".", "", "## Color changes", "",
          "| Company | Year | Metric | Engine | 10-K | Result |", "|---|---|---|---|---|---|"]
    o += [f"| {c['ticker']} | FY{c['fiscal_year']} | {c['metric']} | {c['engine']} | {c['document']} | {c['result']} |" for c in r["color_changes"]] or ["| none | | | | | |"]
    o += ["", "## Wrong values (USD millions)", "", "| Company | Year | Figure | 10-K | Engine | Tag | Status | Link |", "|---|---|---|---|---|---|---|---|"]
    o += [f"| {w['ticker']} | FY{w['fiscal_year']} | {w['field']} | {millions(w['value_10k'])} | {millions(w['value_engine'])} | {w['engine_tag']} | {w['status']} | [10-K]({w['url']}) |" for w in r["wrong"]] or ["| none | | | | | | | |"]
    o += ["", "## No data", "", "| Company | Year | Figure | 10-K | Status |", "|---|---|---|---|---|"]
    o += [f"| {w['ticker']} | FY{w['fiscal_year']} | {w['field']} | {millions(w['value_10k'])} | {w['status']} |" for w in r["no_data"]] or ["| none | | | | |"]
    return "\n".join(o) + "\n"


def main(path: Path = DEFAULT_CSV) -> None:
    result = evaluate_criterion(pd.read_csv(path))
    OUT_JSON.write_text(json.dumps(result, indent=1, default=float))
    OUT_MD.write_text(render(result, str(path.relative_to(ROOT))), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("met", "checks")}, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else DEFAULT_CSV)

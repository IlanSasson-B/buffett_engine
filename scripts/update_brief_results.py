"""Escribe los resultados de la Fase 8a en el brief (§8) desde results/phase8a/.
Ningún número se transcribe a mano.

Uso: python -m scripts.update_brief_results
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
BRIEF = ROOT / "docs" / "Buffett_Engine_Brief.md"
R = ROOT / "results" / "phase8a"
START, END = "<!-- phase8a:start -->", "<!-- phase8a:end -->"


def ci(m):
    return f"{m['estimate']:.3f} [{m['ci_low']:.3f}, {m['ci_high']:.3f}]"


def wins(c):
    return f"{c['wins']}/{c['folds']}"


def build() -> str:
    def tally(name):
        v = pd.read_csv(R / name)
        bad = v[v["status"].isin(["MISMATCH", "ENGINE MISSING"])]
        return v, int((v["status"] == "MATCH").sum()), bad

    def bad_table(bad):
        rows = ["| Empresa | Año | Cifra | 10-K (M) | Motor (M) | Estado |", "|---|---|---|---|---|---|"]
        for r in bad.itertuples():
            engine = "—" if pd.isna(r.value_engine) else f"{r.value_engine / 1e6:,.1f}"
            rows.append(f"| {r.ticker} | FY{r.fiscal_year} | {r.field} | {r.value_10k / 1e6:,.1f} | {engine} | {r.status} |")
        return rows

    used, used_match, used_bad = tally("10k_verification.csv")
    first, first_match, first_bad = tally("10k_verification_new_firstpass.csv")
    new, new_match, new_bad = tally("10k_verification_new.csv")
    late = int((new["status"] == "MISSING AT FILING DATE, MATCHES TODAY").sum())
    third, third_match, third_bad = tally("10k_verification_set3_firstpass.csv")
    unread = third[third["status"] == "NOT READ"]
    o = ["## 8. Implementation Results & Evaluation", "",
         "Generado por `python -m scripts.update_brief_results` desde `results/phase8a/`. No editar a mano. La versión anterior de esta sección contenía afirmaciones incorrectas; está en `docs/superseded/brief_section8_original.md` y sus errores en las notas de corrección de `docs/phase1_validation.md` a `phase7_validation.md`.", "",
         "### Capa 1 — motor contra los documentos 10-K", "",
         "**La Capa 1 no se da por cumplida (decisión del usuario).** Dos años por empresa; coincidencia = igual al redondeo del 10-K.", "",
         "| Grupo | Empresas | Coinciden | Comparables | % |", "|---|---|---|---|---|",
         f"| **Tercera tanda (sorteada), primera pasada, sin cambios después** | {', '.join(sorted(third.ticker.unique()))} | {third_match} | {third_match + len(third_bad)} | {third_match / (third_match + len(third_bad)):.1%} |",
         f"| Segunda tanda, primera pasada (motor `1701564`, sin cambios) | {', '.join(sorted(first.ticker.unique()))} | {first_match} | {first_match + len(first_bad)} | {first_match / (first_match + len(first_bad)):.1%} |",
         f"| Segunda tanda, después de corregirla con ella misma (además, intereses de PEP y LLY leídos de las notas) | {', '.join(sorted(new.ticker.unique()))} | {new_match} | {new_match + len(new_bad) + late} | {new_match / (new_match + len(new_bad) + late):.1%} |",
         f"| Primera tanda, usada para corregir | {', '.join(sorted(used.ticker.unique()))} | {used_match} | {used_match + len(used_bad)} | {used_match / (used_match + len(used_bad)):.1%} |", "",
         "Solo las primeras pasadas estiman la precisión en empresas nuevas. Evidencia por cifra: `docs/phase8a_10k_verification_set3_firstpass.md`, `docs/phase8a_10k_verification_new_firstpass.md`, `docs/phase8a_10k_verification_new.md`, `docs/phase8a_10k_verification.md`. Sorteo: `results/phase8a/verification_draw_3.txt`.", "",
         f"En la segunda tanda, {late} cifras no estaban en los datos de la SEC a la fecha del 10-K y hoy sí coinciden; no cuentan como coincidencia.", "",
         f"Diferencias de la tercera tanda (sin corregir). Además, {len(unread)} cifras no se pudieron leer: {', '.join(f'{r.ticker} FY{r.fiscal_year} {r.field} (motor {r.value_engine / 1e6:,.1f})' for r in unread.itertuples())}. ORCL FY2023 impuestos es diferencia de signo de presentación; en CVX la línea del 10-K es neta de ventas de acciones y el motor usa compras brutas.", "", *bad_table(third_bad), "",
         "Diferencias abiertas de la segunda tanda (el dato no está en companyfacts):", "", *bad_table(new_bad), "",
         "Diferencias abiertas de la primera tanda (el dato no está en companyfacts):", "", *bad_table(used_bad), ""]
    o.pop()

    a = json.loads((R / "target_a_results.json").read_text())
    lab = a["labels"]
    o += ["", "### Capa 2 — Target A (corrida corregida)", "",
          f"Etiquetas con dato faltante excluidas: {lab['excluded_missing_data']} de {lab['company_years_with_3_future_years']} ({lab['excluded_with_an_observed_failure_in_another_year']} de ellas tenían además un fallo observado en otro año; se excluyen igual, lo que sube la proporción de positivos). Dataset: {a['dataset']['rows']} empresas-año, {a['dataset']['companies']} empresas (sin filas: {', '.join(a['dataset']['companies_without_rows'])}).", "",
          "| Validación (as-of) | LightGBM AUC | Última etiqueta conocida | Score Buffett | Cumple hoy | Folds ganados por AUC: última etiqueta / Buffett / aleatorio / cumple hoy |", "|---|---|---|---|---|---|"]
    for scheme, name in (("walk_forward", "Walk-forward"), ("group_kfold", "GroupKFold"), ("holdout", "Holdout (ya visto)")):
        b = a["as_of"][scheme]
        m = b["bootstrap"]["models"]
        c = b["acceptance_with_extra"]["comparisons"]
        o.append(f"| {name}, n={b['n']} | {ci(m['lightgbm']['auc'])} | {ci(m['baseline_last_known_label']['auc'])} | {ci(m['baseline_buffett_score']['auc'])} | {ci(m['baseline_meets_bar_now']['auc'])} | "
                 + " / ".join(wins(c[k]) for k in ("baseline_last_known_label", "baseline_buffett_score", "baseline_random", "baseline_meets_bar_now")) + " |")
    wf, gk = a["as_of"]["walk_forward"], a["as_of"]["group_kfold"]
    d = wf["bootstrap"]["comparisons"]
    o += ["", f"Regla de mayoría de folds contra los 3 baselines obligatorios: walk-forward **{'pasa' if wf['acceptance_required']['accepted'] else 'no pasa'}**, GroupKFold **{'pasa' if gk['acceptance_required']['accepted'] else 'no pasa'}**. Diferencias de AUC en walk-forward: contra la última etiqueta conocida {ci(d['lightgbm - baseline_last_known_label']['auc'])}; contra el score Buffett {ci(d['lightgbm - baseline_buffett_score']['auc'])}; contra «cumple hoy» {ci(d['lightgbm - baseline_meets_bar_now']['auc'])}. Los intervalos de todas esas diferencias y los cambios entre corridas (`results/phase8a/first_rerun`, `second_rerun`) muestran que el resultado es inestable; la aceptación anunciada en la Fase 6 queda retirada y la decisión es del usuario.", "",
          "### Sesgo de look-ahead (naive − as-of, LightGBM, mismas filas y folds)", "",
          "| Validación | n | AUC naive | AUC as-of | ΔAUC (sesgo) | Δ log-loss |", "|---|---|---|---|---|---|"]
    for scheme, b in a["look_ahead_bias"].items():
        c = b["comparisons"]["naive - as_of"]
        o.append(f"| {scheme} | {b['n']} | {b['models']['naive']['auc']['estimate']:.3f} | {b['models']['as_of']['auc']['estimate']:.3f} | {ci(c['auc'])} | {ci(c['log_loss'])} |")
    o += ["", "Reemplaza el valor de −0.0072, que venía de un holdout sin purgar y sin intervalo.", "",
          "### Capa 2 — Target B (corrida corregida, retorno en exceso del S&P 500)", "",
          "| Especificación | Walk-forward AUC | Folds | ΔAUC vs. solo P/E | Folds ganados a solo P/E | Holdout (ya visto) | GroupKFold |", "|---|---|---|---|---|---|---|"]
    for r in json.loads((R / "target_b_results.json").read_text()):
        w = r["walk_forward"]
        bt = w["bootstrap_two_way"]
        name = f"**{r['spec']} (principal)**" if r["primary"] else r["spec"]
        key = "lightgbm_with_pe"
        o.append(f"| {name} | {ci(bt['models'][key]['auc'])} | {w['n_folds']} | {ci(bt['comparisons'][key + ' - baseline_pe_only']['auc'])} | {wins(w['fold_majority']['baseline_pe_only'])} | "
                 f"{ci(r['holdout']['bootstrap_two_way']['models'][key]['auc'])} | {ci(r['group_kfold']['bootstrap_two_way']['models'][key]['auc'])} |")
    o += ["", "Todas las tablas: `docs/phase8a_target_a_tables.md`, `docs/phase8a_target_b_tables.md`, `docs/phase8a_scorecards.md`."]
    return "\n".join(o)


def main() -> None:
    text = BRIEF.read_text(encoding="utf-8")
    block = f"{START}\n{build()}\n{END}\n\n"
    if START in text:
        text = re.sub(re.escape(START) + r".*?" + re.escape(END) + r"\n\n", lambda _: block, text, flags=re.S)
    else:
        begin, stop = text.index("## 8. Implementation Results"), text.index("## 9. Observaciones")
        old = ROOT / "docs" / "superseded" / "brief_section8_original.md"
        old.write_text("> Superseded by Phase 8a; contains incorrect claims.\n\n" + text[begin:stop], encoding="utf-8")
        text = text[:begin] + block + text[stop:]
    BRIEF.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()

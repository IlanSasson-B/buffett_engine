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
    third, third_match, third_bad = tally("10k_verification_set3_firstpass.csv")
    third2, third2_match, third2_bad = tally("10k_verification_set3.csv")
    c = json.loads((R / "layer1_criterion.json").read_text())
    fig, inp = c["all_figures"], c["metric_inputs"]
    effect = pd.read_csv(R / "round_effect_set4.csv")
    after = json.loads((R / "layer1_criterion_after.json").read_text())
    verdict = (f"**Capa 1 cerrada como BETA por decisión del usuario, NO como cumplida.** El criterio prerregistrado {'se cumplió' if c['met'] else 'no se cumplió'}. "
               f"Tasa de error medida (primera pasada ciega): **{fig['wrong_rate']:.1%} de valores equivocados** en todas las cifras, {inp['wrong_rate']:.1%} en las entradas de las 14 métricas, {fig['no_data_rate']:.1%} sin dato, {len(c['color_changes'])} colores cambiados. Cada reporte muestra este aviso (`config/measured_error.json`).")

    def row(label, v):
        st = v["status"]
        missing = int(st.isin(["ENGINE MISSING", "MISSING AT FILING DATE, MATCHES TODAY"]).sum())
        correct, wrong, no_line = int((st == "MATCH").sum()), int((st == "MISMATCH").sum()), int((st == "ENGINE VALUE, NO 10-K LINE").sum())
        unread = int((st == "NOT READ").sum())
        return f"| {label} | {', '.join(sorted(v.ticker.unique()))} | {correct} | {missing} | {wrong} | {wrong / (correct + wrong):.1%} | {no_line} / {unread} |"

    o = ["## 8. Implementation Results & Evaluation", "",
         "Generado por `python -m scripts.update_brief_results` desde `results/phase8a/`. No editar a mano. La versión anterior de esta sección contenía afirmaciones incorrectas; está en `docs/superseded/brief_section8_original.md` y sus errores en las notas de corrección de `docs/phase1_validation.md` a `phase7_validation.md`.", "",
         "### Capa 1 — motor contra los documentos 10-K", "", verdict, "",
         "Medición final: cuarta tanda, sorteada con semilla y prerregistrada (`docs/phase8a_final_preregistration.md`), motor congelado, una sola primera pasada, dos 10-K por empresa. Definiciones de cada línea y del criterio: en el prerregistro.", "",
         "| Alcance | Correcto | Sin dato | Valor equivocado | Ausente en ambos | % equivocado | % sin dato |", "|---|---|---|---|---|---|---|"]
    for name, x in (("**Todas las cifras**", fig), ("**Entradas de las 14 métricas**", inp), *c["by_company"].items()):
        o.append(f"| {name} | {x['correct']} | {x['no data']} | {x['wrong']} | {x['absent in both']} | {x['wrong_rate']:.1%} | {x['no_data_rate']:.1%} |")
    names = {"wrong_rate_all_figures": "≤ 2% equivocados, todas las cifras", "wrong_rate_metric_inputs": "≤ 2% equivocados, entradas de las métricas",
             "no_color_change": "ningún color cambia", "ten_metrics_in_every_company_year": "≥ 10 de 14 métricas con dato en cada empresa-año"}
    o += ["", f"Intervalo del % equivocado (todas las cifras): Wilson 95% [{fig['wilson_95'][0]:.1%}, {fig['wilson_95'][1]:.1%}], optimista porque los errores se agrupan por empresa; remuestreando las 5 empresas [{fig['company_bootstrap_95'][0]:.1%}, {fig['company_bootstrap_95'][1]:.1%}].", "",
          "| Condición | Resultado |", "|---|---|", *[f"| {names[k]} | {'cumple' if v else '**no cumple**'} |" for k, v in c["checks"].items()], "",
          "Métricas con dato: " + ", ".join(f"{k} {v}" for k, v in c["rated_metrics"].items()) + ". Colores: " + ", ".join(f"{k} {v}" for k, v in c["color_results"].items()) + ".", "",
          "Colores que cambian: " + (", ".join(f"{x['ticker']} FY{x['fiscal_year']} {x['metric']} (motor {x['engine']}, 10-K {x['document']})" for x in c["color_changes"]) or "ninguno") + ".", "",
          "| Empresa | Año | Cifra equivocada | 10-K (M) | Motor (M) | Estado |", "|---|---|---|---|---|---|"]
    m = lambda x: "—" if x is None or pd.isna(x) else f"{x / 1e6:,.1f}"
    o += [f"| {w['ticker']} | FY{w['fiscal_year']} | {w['field']} | {m(w['value_10k'])} | {m(w['value_engine'])} | {w['status']} |" for w in c["wrong"]]
    o += ["", "Sin dato: " + ", ".join(f"{w['ticker']} FY{w['fiscal_year']} {w['field']}" for w in c["no_data"]) + ".", "",
          "Efecto de esta ronda sobre las mismas cifras (motor anterior → congelado): " + "; ".join(f"{r.ticker} FY{r.fiscal_year} {r.field}: {m(r.value_engine_before)} → {m(r.value_engine)} (10-K {m(r.value_10k)})" for r in effect.itertuples()) + f". Cifras de intereses cambiadas por la regla de intereses: {int((effect.field == 'interest_expense').sum())}.", "",
          f"Después de medir se agregó la regla de signo y rango plausible (gasto negativo, razón fuera de rango o con denominador no positivo → desconocido), que corrige los colores de DIS. Recalculado con las mismas empresas, **no es una estimación del error**: {after['all_figures']['wrong']} equivocados, {after['all_figures']['no data']} sin dato, {len(after['color_changes'])} colores cambiados; métricas con dato: " + ", ".join(f"{k} {v}" for k, v in after["rated_metrics"].items()) + " (`docs/phase8a_layer1_criterion_after.md`). Coherencia contable de las 60 empresas: `docs/phase8a_coherence.md`.", "",
          "Tandas anteriores, con las definiciones de entonces (no prerregistradas; «equivocado» = distinto del 10-K):", "",
          "| Grupo | Empresas | Correcto | Sin dato | Valor equivocado | % equivocado | Valor sin línea en el 10-K / no leídas |", "|---|---|---|---|---|---|---|",
          row("Tercera tanda, primera pasada", third), row("Tercera tanda, después de diseñar las reglas con ella", third2),
          row("Segunda tanda, primera pasada", first), row("Segunda tanda, después de corregirla con ella misma", new), row("Primera tanda, usada para corregir", used), "",
          "Solo las primeras pasadas estiman la precisión en empresas nuevas. Evidencia por cifra: `docs/phase8a_10k_verification*.md`; criterio: `docs/phase8a_layer1_criterion.md`; sorteos: `results/phase8a/verification_draw_3.txt`, `verification_draw_4.txt`; causas (posterior a la medición): `results/phase8a/diagnose_set4.csv`.", ""]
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
    o += ["", f"Regla de mayoría de folds contra los 3 baselines obligatorios: walk-forward **{'pasa' if wf['acceptance_required']['accepted'] else 'no pasa'}**, GroupKFold **{'pasa' if gk['acceptance_required']['accepted'] else 'no pasa'}**. Diferencias de AUC en walk-forward: contra la última etiqueta conocida {ci(d['lightgbm - baseline_last_known_label']['auc'])}; contra el score Buffett {ci(d['lightgbm - baseline_buffett_score']['auc'])}; contra «cumple hoy» {ci(d['lightgbm - baseline_meets_bar_now']['auc'])}. Los intervalos de todas esas diferencias y los cambios entre corridas (`results/phase8a/first_rerun`, `second_rerun`, `third_rerun`, `fourth_rerun`) muestran que el resultado es inestable.", "",
          f"**Target A NO aceptado (decisión del usuario): el ML no aporta sobre las reglas simples.** La regla «cumple hoy ROE ≥ 15% y margen ≥ 40%», sin entrenar nada, obtiene AUC {wf['bootstrap']['models']['baseline_meets_bar_now']['auc']['estimate']:.3f} contra {wf['bootstrap']['models']['lightgbm']['auc']['estimate']:.3f} del LightGBM en walk-forward y {gk['bootstrap']['models']['baseline_meets_bar_now']['auc']['estimate']:.3f} contra {gk['bootstrap']['models']['lightgbm']['auc']['estimate']:.3f} en GroupKFold. La aceptación anunciada en la Fase 6 queda retirada. Pasar la regla de mayoría de folds no basta: no incluía esa regla simple y las diferencias con los demás baselines incluyen el cero.", "",
          "### Sesgo de look-ahead (naive − as-of, LightGBM, mismas filas y folds)", "",
          "| Validación | n | AUC naive | AUC as-of | ΔAUC (sesgo) | Δ log-loss |", "|---|---|---|---|---|---|"]
    for scheme, b in a["look_ahead_bias"].items():
        c = b["comparisons"]["naive - as_of"]
        o.append(f"| {scheme} | {b['n']} | {b['models']['naive']['auc']['estimate']:.3f} | {b['models']['as_of']['auc']['estimate']:.3f} | {ci(c['auc'])} | {ci(c['log_loss'])} |")
    o += ["", "Reemplaza el valor de −0.0072, que venía de un holdout sin purgar y sin intervalo.", "",
          "### Capa 2 — Target B (corrida corregida, retorno en exceso del S&P 500)", "",
          "Calibración sigmoide en orden temporal. " + "Folds del modelo principal (walk-forward, especificación principal): " + ", ".join(f"{k} ×{v}" for k, v in next(r for r in json.loads((R / "target_b_results.json").read_text()) if r["primary"])["walk_forward"]["calibration_status"].items()) + ". Corridas anteriores: `results/phase8a/third_rerun/` (calibración sin orden temporal) y `fourth_rerun/` (antes de la regla de signo y rango).", "",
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

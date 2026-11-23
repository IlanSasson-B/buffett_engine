
## 2026-11-23 — Base inicial (c077023), antes de la última ronda de la Capa 1

After: verification {'MATCH': 701, 'OK (absent in both)': 47, 'DERIVED (no 10-K line)': 13, 'ENGINE VALUE, NO 10-K LINE': 12, 'ENGINE MISSING': 11, 'MISMATCH': 11, 'MISSING AT FILING DATE, MATCHES TODAY': 3, 'NOT READ': 2}; labels {'labelled': 763, 'positive': 263}; metric values 15138

- no baseline yet

## 2026-11-23 — Regla D&A (total mayor; descartar total menor que un componente; si no, sumar componentes; si no, desconocido) y regla de intereses netos. ORCL y TXN: 4 cifras de MISMATCH a MATCH. CSCO FY2026: valor equivocado (700) pasa a sin dato. Conteos de depreciacion que bajan (GOOGL, NKE, AVGO, AMD, CSCO, INTC, TGT): solo tenian Depreciation sin amortizacion, o un total menor que su componente. Etiquetas sin cambio.

Before: verification {'MATCH': 701, 'OK (absent in both)': 47, 'DERIVED (no 10-K line)': 13, 'ENGINE VALUE, NO 10-K LINE': 12, 'ENGINE MISSING': 11, 'MISMATCH': 11, 'MISSING AT FILING DATE, MATCHES TODAY': 3, 'NOT READ': 2}; labels {'labelled': 763, 'positive': 263}; metric values 15138

After: verification {'MATCH': 705, 'OK (absent in both)': 47, 'DERIVED (no 10-K line)': 13, 'ENGINE VALUE, NO 10-K LINE': 12, 'ENGINE MISSING': 12, 'MISMATCH': 6, 'MISSING AT FILING DATE, MATCHES TODAY': 3, 'NOT READ': 2}; labels {'labelled': 763, 'positive': 263}; metric values 15111

- metric_values/AMD/depreciation_pct_of_gross_profit: 18 -> 15
- metric_values/AVGO/depreciation_pct_of_gross_profit: 10 -> 7
- metric_values/CSCO/depreciation_pct_of_gross_profit: 15 -> 13
- metric_values/GOOGL/depreciation_pct_of_gross_profit: 5 -> 0
- metric_values/INTC/depreciation_pct_of_gross_profit: 19 -> 18
- metric_values/NKE/depreciation_pct_of_gross_profit: 19 -> 7
- metric_values/TGT/depreciation_pct_of_gross_profit: 19 -> 18
- verification/set3/CSCO/2026/depreciation_and_amortization: MISMATCH -> ENGINE MISSING
- verification/set3/ORCL/2023/depreciation_and_amortization: MISMATCH -> MATCH
- verification/set3/ORCL/2026/depreciation_and_amortization: MISMATCH -> MATCH
- verification/set3/TXN/2022/depreciation_and_amortization: MISMATCH -> MATCH
- verification/set3/TXN/2025/depreciation_and_amortization: MISMATCH -> MATCH

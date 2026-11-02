# Validación de la Capa 1 — Fase 1 (edgar_client + normalizer)

Metodología: para cada empresa se tomó el año fiscal más reciente ya cerrado
(10-K publicado) y se comparó el valor que entrega `build_annual_table()`
contra el número reportado públicamente en el 10-K / earnings release de esa
empresa para ese año fiscal.

| Empresa | Año fiscal | Métrica | Valor del motor | Valor en el 10-K | Coincide |
|---|---|---|---|---|---|
| Coca-Cola (KO) | FY2023 | Revenue | $45,754,000,000 | $45,754,000,000 | ✅ |
| Coca-Cola (KO) | FY2023 | Net Income | $10,714,000,000 | $10,714,000,000 | ✅ |
| Coca-Cola (KO) | FY2023 | Diluted EPS | $2.47 | $2.47 | ✅ |
| Microsoft (MSFT) | FY2024 (cierra jun) | Revenue | $245,122,000,000 | $245,122,000,000 | ✅ |
| Microsoft (MSFT) | FY2024 | Net Income | $88,136,000,000 | $88,136,000,000 | ✅ |
| Microsoft (MSFT) | FY2024 | Diluted EPS | $11.80 | $11.80 | ✅ |
| Apple (AAPL) | FY2023 (cierra sep) | Revenue | $383,285,000,000 | $383,285,000,000 | ✅ |
| Apple (AAPL) | FY2023 | Net Income | $96,995,000,000 | $96,995,000,000 | ✅ |
| Apple (AAPL) | FY2023 | Diluted EPS | $6.13 | $6.13 | ✅ |
| Moody's (MCO) | FY2023 | Revenue | $5,916,000,000 | $5,916,000,000 | ✅ |
| Moody's (MCO) | FY2023 | Net Income | $1,607,000,000 | $1,607,000,000 | ✅ |
| Moody's (MCO) | FY2023 | Diluted EPS | $8.73 | $8.73 | ✅ |
| Walmart (WMT) | FY2024 (cierra ene) | Revenue | $642,637,000,000 | $642,637,000,000 | ✅ |
| Walmart (WMT) | FY2024 | Net Income | $15,511,000,000 | $15,511,000,000 | ✅ |
| Walmart (WMT) | FY2024 | Diluted EPS | $1.91 | $1.91 | ✅ |

## Hallazgo importante durante la validación

El primer intento de `normalizer.py` indexaba cada observación por el campo
`fy` que entrega la API de la SEC. Eso produjo años desalineados (p. ej. el
revenue de KO aparecía 2 años corrido: el valor real de 2020 salía bajo el
índice 2022). La causa: `fy`/`fp` en `companyfacts` identifican el año fiscal
**del filing** (el 10-K en el que aparece el dato), no el periodo que ese
dato específico cubre — un 10-K reporta 2-3 años de Income Statement
comparativo bajo el mismo `fy` del filing.

**Corrección aplicada:** el año fiscal real de cada observación ahora se
deriva del año de la fecha `end` (fin del periodo), y la deduplicación de
reexpresiones usa `(start, end)` en vez de `(fy, fp, form)`, quedándose con
el `filed` más reciente. Esto se verificó manualmente para los 5 tickers y
coincide con los 10-K reales.

## Cobertura del mapa de tags (`config/xbrl_tag_map.json`)

Las 5 empresas devolvieron valores para todas las métricas núcleo (revenue,
cost_of_revenue, gross_profit, sga_expense, operating_income, net_income,
eps_diluted, long_term_debt, stockholders_equity, operating_cash_flow,
capex). No se detectaron tags faltantes en esta muestra; se ampliará el mapa
si aparecen huecos al correr más empresas en fases posteriores.

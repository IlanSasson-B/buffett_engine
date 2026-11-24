# Buffett Engine — Brief técnico

Proyecto: motor que recibe un ticker de EE.UU. (NYSE/NASDAQ), descarga 10 años de datos de la SEC, calcula las métricas del libro *Warren Buffett and the Interpretation of Financial Statements*, las compara contra los benchmarks de Buffett y contra la industria, y entrega un veredicto 🟢🟡🔴 con su evolución a 10 años, 5 años, 1 año y 6 meses.

Estado: Capas 1 y 2 construidas y corregidas en la Fase 8a. La Capa 1 está cerrada como beta con su tasa de error documentada (no cumplió el criterio prerregistrado). El Target A no fue aceptado: el ML no aporta sobre las reglas simples. La Fase 8b está en pausa. Resultados en la sección 8, generados por script. La aplicación (`app.py`) está pulida: alcance y errores, encabezado con enlace al 10-K, umbrales y tendencias 10Y/5Y/1Y, historial con versión del motor (`docs/app_notes.md`). La ventana de 6 meses no está en la app: los datos trimestrales no se han comprobado contra los 10-Q.

---

## 0. Decisión clave de diseño (leer primero)

Hay dos cosas distintas y conviene no mezclarlas:

| Capa | Qué hace | ¿Tiene loss function, capas, gradientes? |
|---|---|---|
| **Capa 1 — Motor determinista** | Descarga, calcula, compara contra umbrales fijos de Buffett | **No.** Son reglas `if/else`. No se entrena, no hay overfitting posible. |
| **Capa 2 — Validación ML (opcional)** | Entrena un modelo supervisado para comprobar si el score de Buffett realmente predice algo, con cross-validation | **Sí**, según el modelo elegido (secciones 6 y 7). |

La Capa 1 es el producto. La Capa 2 responde la pregunta "¿estos umbrales funcionan con datos reales y cuánto?". Sin Capa 2 el motor sigue siendo completo y no usa ningún LLM ni token.

Nada en este brief usa Claude ni otro LLM. Las explicaciones salen de plantillas con el texto de la guía (`Buffett_Metrics_Guide.xlsx`).

---

## 1. Objetivo y alcance

- Entrada: ticker. Salida: reporte con métricas, semáforo, tendencias y comparación con la industria.
- Solo empresas de EE.UU. con 10-K en EDGAR.
- Fuera de alcance en v1: bancos y aseguradoras (sus estados financieros son distintos y los umbrales de Buffett no aplican igual), análisis cualitativo del texto del 10-K, recomendaciones de compra.

## 2. Método y approach

1. **Datos estructurados, no texto.** Se usa la API XBRL de la SEC (`data.sec.gov`), que ya entrega los números en JSON. No hay NLP ni OCR.
2. **Reglas explícitas y auditables.** Cada veredicto se puede rastrear a un número, una fórmula y un umbral.
3. **Ventanas de tiempo.** Cada métrica se evalúa en 10Y, 5Y, 1Y y 6M (TTM contra TTM de hace 6 meses).
4. **Validación estadística aparte.** La Capa 2 mide si el score predice resultados futuros, usando validación cruzada que respeta el orden temporal.

## 3. Arquitectura

```mermaid
flowchart TD
    A[Ticker] --> B[Resolver: ticker a CIK<br/>company_tickers.json]
    B --> C[Cliente EDGAR<br/>companyfacts + frames<br/>cache local + rate limit]
    C --> D[Normalizador<br/>mapeo de tags XBRL<br/>deduplicación, TTM, años fiscales]
    D --> E[Motor de métricas<br/>márgenes, ROE, D/E, CapEx/NI, FCF...]
    E --> F[Ventanas 10Y / 5Y / 1Y / 6M<br/>cambio, CAGR, promedio, consistencia, pendiente]
    F --> G[Scorer por reglas<br/>JSON de benchmarks Buffett]
    F --> H[Comparador de industria<br/>frames por SIC]
    F --> I[Constructor de features]
    I --> J[Capa 2 ML<br/>CV temporal + modelo]
    G --> K[Generador de reporte<br/>plantillas con texto de la guía]
    H --> K
    J --> K
    K --> L[Salida: Excel / JSON / HTML]
```

Estructura de carpetas sugerida:

```
buffett_engine/
  config/benchmarks.json        # umbrales (sale del Excel)
  config/xbrl_tag_map.json      # tags alternativos por métrica
  src/edgar_client.py
  src/normalizer.py
  src/metrics.py
  src/windows.py
  src/scorer.py
  src/industry.py
  src/features.py
  src/ml/cv.py, train.py, evaluate.py
  src/report.py
  src/db.py
  app.py                        # Streamlit
  tests/
```

## 4. Qué hace cada módulo y qué algoritmo usa

| Módulo | Qué hace | Algoritmo / técnica |
|---|---|---|
| `edgar_client.py` | Resuelve ticker a CIK, descarga `companyfacts` y `frames`, guarda en caché | HTTP con header `User-Agent`, límite de ~10 solicitudes/seg, reintentos con espera exponencial |
| `normalizer.py` | Convierte el JSON de la SEC en una tabla limpia por métrica y periodo | Mapeo con prioridad de tags alternativos; deduplicación por `form`, `fy`, `fp`, `filed` (se queda la versión más reciente); alineación por fecha de cierre fiscal |
| `normalizer.py` (TTM) | Obtiene valores de 12 meses móviles | Q4 = año completo menos 9M acumulados; TTM = suma de 4 trimestres derivados |
| `metrics.py` | Calcula márgenes, ROE, D/E, años para pagar deuda, CapEx/utilidad neta, FCF, etc. | Aritmética con protección contra denominador cero |
| `windows.py` | Evolución por ventana | Cambio absoluto y %, CAGR, promedio, conteo de años con mejora, pendiente por regresión lineal (OLS) |
| `scorer.py` | Asigna 🟢🟡🔴 y puntaje | Comparación contra umbrales de `benchmarks.json` (dirección ≥ o ≤) |
| `industry.py` | Compara contra pares | Percentil de la empresa dentro de su código SIC usando `frames` |
| `features.py` | Arma la matriz para la Capa 2 | Features solo con datos publicados antes de la fecha de corte (sin fuga de información) |
| `ml/*` | Capa 2 | Secciones 6 y 7 |
| `report.py` | Redacta el reporte | Plantillas de texto, sin LLM |
| `app.py` | Página web (Streamlit): input de ticker y reporte visual | Lee/escribe en SQLite; llama al motor |
| `db.py` | Caché de EDGAR e historial de reportes | SQLite |

## 5. Librerías

**Núcleo (Capa 1):** `requests` o `httpx`, `pandas`, `numpy`, `pydantic` (validación), `tenacity` (reintentos), `pytest`, `openpyxl` (salida a Excel), `streamlit` (página web), `plotly` (gráficas), `sqlite3` (incluido en Python). Opcional: `edgartools` como atajo para EDGAR.

**Precios (solo si se usa el target B de la sección 6):** EDGAR no trae precios. Opciones: `yfinance` (gratis, no oficial) o un proveedor de pago como FMP/Polygon.

**ML (Capa 2):**
- `scikit-learn`: regresión logística regularizada, pipelines, métricas, `TimeSeriesSplit` y validación cruzada agrupada.
- `LightGBM` o `XGBoost`: gradient boosting para datos tabulares.
- `Optuna`: búsqueda de hiperparámetros.
- `SHAP`: interpretabilidad de qué métricas pesan.
- `PyTorch` o `Keras`: solo si se prueba la red neuronal opcional de la sección 7.
- `MAPIE` o la calibración de `scikit-learn`: intervalos y probabilidades calibradas.

## 6. Capa 2 — Validación ML y cross-validation

### 6.1 Qué se predice (target)

Hay que definirlo antes de entrenar. Dos opciones:

- **Target A (sin precios):** "fundamentos duraderos". Etiqueta 1 si la empresa mantiene ROE ≥ 15% y margen bruto ≥ 40% durante los próximos 3 años. Limitación: es parcialmente circular, porque predice las mismas métricas de entrada.
- **Target B (con precios):** retorno futuro a 3 o 5 años por encima del índice. Es la prueba real de Buffett, pero necesita precios y es mucho más ruidosa.

Recomendación: empezar con A para depurar el pipeline y usar B como prueba final.

### 6.2 Cross-validation para evitar overfitting

Los datos financieros son series de tiempo agrupadas por empresa. Un K-fold aleatorio filtraría el futuro hacia el entrenamiento y daría resultados falsamente buenos. Se usa:

1. **Walk-forward (expanding window):** entrenar con años ≤ T, validar en T+1 (o T+1 a T+3), avanzar la ventana y repetir.
2. **Purga y embargo:** quitar del entrenamiento las observaciones cuyo horizonte del target se solapa con el periodo de validación, más un margen de 1 año (método de López de Prado).
3. **Agrupación por empresa:** una misma empresa no aparece en entrenamiento y validación del mismo fold cuando se evalúa generalización a empresas nuevas (`GroupKFold`). Se reportan ambas pruebas: "empresas nuevas" y "años nuevos".
4. **Validación anidada:** el bucle interno elige hiperparámetros (Optuna), el externo mide el rendimiento. Así el rendimiento reportado no se contamina con la búsqueda.
5. **Holdout final intocable:** los últimos 2 o 3 años se reservan y se miran una sola vez.

### 6.3 Otras defensas contra overfitting

- Pocas features y con sentido económico (las métricas de la guía, no cientos de ratios).
- Regularización L1/L2, profundidad máxima baja y `min_child_samples` alto en árboles.
- Early stopping sobre un conjunto de validación temporal.
- Comparación obligatoria contra baselines: (a) score de Buffett sin ML, (b) predicción "igual que el año pasado", (c) modelo aleatorio. Si el ML no los supera de forma consistente, no se usa.

### 6.4 Modelos y loss function

| Modelo | Rol | Loss function | Cómo ayuda contra el sobreajuste |
|---|---|---|---|
| Regresión logística (baseline) | Modelo simple e interpretable | Log-loss (entropía cruzada binaria) + penalización L2 (o L1) | La penalización reduce los coeficientes; el log-loss castiga más las predicciones seguras que fallan |
| LightGBM / XGBoost | Modelo principal | `binary_logloss` para clasificación; Huber para regresión (resistente a atípicos) | Regularización L1/L2 de hojas, `max_depth` bajo, `learning_rate` pequeño, submuestreo de filas y columnas, early stopping |
| MLP (opcional) | Solo comparación | Entropía cruzada binaria con `pos_weight` si hay desbalance | Ver sección 7 |

Los árboles de boosting no tienen "capas" ni sufren desvanecimiento de gradiente. Cada árbol nuevo corrige el gradiente de la loss del conjunto anterior, y el número de árboles lo controla el early stopping.

## 7. Red neuronal opcional (MLP) y gradientes

Para datos tabulares pequeños (cientos o pocos miles de empresas-año), una red neuronal normalmente **no supera** a gradient boosting. Se incluye solo como comparación. Especificación sugerida:

- **Arquitectura:** entrada (n features) → Dense 64 → Dense 32 → Dense 16 → salida sigmoide. Son **3 capas ocultas**; más profundidad no se justifica con tan pocos datos.
- **Activación:** ReLU o GELU.
- **Inicialización:** He.
- **Normalización:** BatchNorm o LayerNorm entre capas.
- **Regularización:** Dropout 0.2 a 0.3, weight decay (AdamW), early stopping.
- **Optimizador:** AdamW con `ReduceLROnPlateau`.
- **Loss:** entropía cruzada binaria.

**Gradiente que desaparece (vanishing gradient):** con solo 3 capas el riesgo es bajo. Se mitiga con ReLU/GELU (en lugar de sigmoide/tanh en capas ocultas), inicialización He, normalización por capa y, si se profundizara, conexiones residuales. Se agrega `gradient clipping` (norma máx. 1.0) para el problema contrario, el gradiente explosivo. Se monitorea la norma del gradiente por capa en las primeras épocas para verificarlo.

<!-- phase8a:start -->
## 8. Implementation Results & Evaluation

Generado por `python -m scripts.update_brief_results` desde `results/phase8a/`. No editar a mano. La versión anterior de esta sección contenía afirmaciones incorrectas; está en `docs/superseded/brief_section8_original.md` y sus errores en las notas de corrección de `docs/phase1_validation.md` a `phase7_validation.md`.

### Capa 1 — motor contra los documentos 10-K

**Capa 1 cerrada como BETA por decisión del usuario, NO como cumplida.** El criterio prerregistrado no se cumplió. Tasa de error medida (primera pasada ciega): **3.0% de valores equivocados** en todas las cifras, 3.9% en las entradas de las 14 métricas, 6.0% sin dato, 2 colores cambiados. Cada reporte muestra este aviso (`config/measured_error.json`).

Medición final: cuarta tanda, sorteada con semilla y prerregistrada (`docs/phase8a_final_preregistration.md`), motor congelado, una sola primera pasada, dos 10-K por empresa. Definiciones de cada línea y del criterio: en el prerregistro.

| Alcance | Correcto | Sin dato | Valor equivocado | Ausente en ambos | % equivocado | % sin dato |
|---|---|---|---|---|---|---|
| **Todas las cifras** | 229 | 15 | 7 | 19 | 3.0% | 6.0% |
| **Entradas de las 14 métricas** | 122 | 11 | 5 | 12 | 3.9% | 8.0% |
| FIVE | 42 | 2 | 0 | 10 | 0.0% | 4.5% |
| ABT | 54 | 0 | 0 | 0 | 0.0% | 0.0% |
| AMD | 48 | 3 | 3 | 0 | 5.9% | 5.6% |
| DIS | 43 | 4 | 4 | 3 | 8.5% | 7.8% |
| SBUX | 42 | 6 | 0 | 6 | 0.0% | 12.5% |

Intervalo del % equivocado (todas las cifras): Wilson 95% [1.4%, 6.0%], optimista porque los errores se agrupan por empresa; remuestreando las 5 empresas [0.0%, 6.1%].

| Condición | Resultado |
|---|---|
| ≤ 2% equivocados, todas las cifras | **no cumple** |
| ≤ 2% equivocados, entradas de las métricas | **no cumple** |
| ningún color cambia | **no cumple** |
| ≥ 10 de 14 métricas con dato en cada empresa-año | **no cumple** |

Métricas con dato: FIVE FY2023 10, FIVE FY2026 10, ABT FY2022 14, ABT FY2025 14, AMD FY2022 12, AMD FY2025 13, DIS FY2023 10, DIS FY2026 10, SBUX FY2023 9, SBUX FY2026 9. Colores: same 109, no data 17, unknown in both 12, CHANGE (no 10-K support) 2.

Colores que cambian: DIS FY2023 interest_expense_pct_of_operating_income (motor green, 10-K unknown), DIS FY2026 interest_expense_pct_of_operating_income (motor green, 10-K unknown).

| Empresa | Año | Cifra equivocada | 10-K (M) | Motor (M) | Estado |
|---|---|---|---|---|---|
| AMD | FY2022 | pretax_income | 1,184.0 | 1,198.0 | MISMATCH |
| AMD | FY2025 | pretax_income | 4,140.0 | 4,166.0 | MISMATCH |
| AMD | FY2025 | depreciation_and_amortization | 3,004.0 | 2,821.0 | MISMATCH |
| DIS | FY2023 | interest_expense | 1,973.0 | -1,973.0 | MISMATCH |
| DIS | FY2023 | operating_income | — | 12,863.0 | ENGINE VALUE, NO 10-K LINE |
| DIS | FY2026 | interest_expense | 1,906.0 | -1,906.0 | MISMATCH |
| DIS | FY2026 | operating_income | — | 19,728.0 | ENGINE VALUE, NO 10-K LINE |

Sin dato: FIVE FY2023 preferred_stock_value, FIVE FY2026 preferred_stock_value, AMD FY2022 preferred_stock_value, AMD FY2022 depreciation_and_amortization, AMD FY2025 preferred_stock_value, DIS FY2023 cost_of_revenue, DIS FY2023 gross_profit, DIS FY2026 cost_of_revenue, DIS FY2026 gross_profit, SBUX FY2023 cost_of_revenue, SBUX FY2023 gross_profit, SBUX FY2023 preferred_stock_value, SBUX FY2026 cost_of_revenue, SBUX FY2026 gross_profit, SBUX FY2026 preferred_stock_value.

Efecto de esta ronda sobre las mismas cifras (motor anterior → congelado): ABT FY2022 depreciation_and_amortization: 1,254.0 → 3,267.0 (10-K 3,267.0); ABT FY2025 depreciation_and_amortization: 1,434.0 → 3,116.0 (10-K 3,116.0); AMD FY2022 depreciation_and_amortization: 439.0 → — (10-K 4,174.0); AMD FY2025 depreciation_and_amortization: 521.0 → 2,821.0 (10-K 3,004.0). Cifras de intereses cambiadas por la regla de intereses: 0.

Después de medir se agregó la regla de signo y rango plausible (gasto negativo, razón fuera de rango o con denominador no positivo → desconocido), que corrige los colores de DIS. Recalculado con las mismas empresas, **no es una estimación del error**: 5 equivocados, 17 sin dato, 0 colores cambiados; métricas con dato: FIVE FY2023 10, FIVE FY2026 10, ABT FY2022 14, ABT FY2025 14, AMD FY2022 12, AMD FY2025 13, DIS FY2023 9, DIS FY2026 9, SBUX FY2023 7, SBUX FY2026 7 (`docs/phase8a_layer1_criterion_after.md`). Coherencia contable de las 60 empresas: `docs/phase8a_coherence.md`.

Tandas anteriores, con las definiciones de entonces (no prerregistradas; «equivocado» = distinto del 10-K):

| Grupo | Empresas | Correcto | Sin dato | Valor equivocado | % equivocado | Valor sin línea en el 10-K / no leídas |
|---|---|---|---|---|---|---|
| Tercera tanda, primera pasada | CSCO, CVX, ORCL, SPGI, TXN | 231 | 4 | 11 | 4.5% | 4 / 2 |
| Tercera tanda, después de diseñar las reglas con ella | CSCO, CVX, ORCL, SPGI, TXN | 235 | 5 | 6 | 2.5% | 4 / 2 |
| Segunda tanda, primera pasada | CAT, HD, LLY, PEP, PG | 226 | 9 | 6 | 2.6% | 9 / 1 |
| Segunda tanda, después de corregirla con ella misma | CAT, HD, LLY, PEP, PG | 239 | 7 | 0 | 0.0% | 5 / 0 |
| Primera tanda, usada para corregir | DE, JNJ, KO, WMT, XOM | 231 | 3 | 0 | 0.0% | 3 / 0 |

Solo las primeras pasadas estiman la precisión en empresas nuevas. Evidencia por cifra: `docs/phase8a_10k_verification*.md`; criterio: `docs/phase8a_layer1_criterion.md`; sorteos: `results/phase8a/verification_draw_3.txt`, `verification_draw_4.txt`; causas (posterior a la medición): `results/phase8a/diagnose_set4.csv`.

### Capa 2 — Target A (corrida corregida)

Etiquetas con dato faltante excluidas: 201 de 964 (137 de ellas tenían además un fallo observado en otro año; se excluyen igual, lo que sube la proporción de positivos). Dataset: 630 empresas-año, 56 empresas (sin filas: DIS, EFX, MCD, XOM).

| Validación (as-of) | LightGBM AUC | Última etiqueta conocida | Score Buffett | Cumple hoy | Folds ganados por AUC: última etiqueta / Buffett / aleatorio / cumple hoy |
|---|---|---|---|---|---|
| Walk-forward, n=337 | 0.817 [0.725, 0.895] | 0.726 [0.612, 0.825] | 0.749 [0.628, 0.846] | 0.816 [0.721, 0.884] | 6/7 / 6/7 / 7/7 / 4/7 |
| GroupKFold, n=564 | 0.825 [0.734, 0.893] | 0.767 [0.668, 0.851] | 0.768 [0.675, 0.849] | 0.843 [0.774, 0.903] | 3/5 / 3/5 / 5/5 / 2/5 |
| Holdout (ya visto), n=66 | 0.891 [0.748, 1.000] | 0.893 [0.786, 1.000] | 0.835 [0.674, 1.000] | 0.841 [0.699, 1.000] | 0/1 / 1/1 / 1/1 / 1/1 |

Regla de mayoría de folds contra los 3 baselines obligatorios: walk-forward **pasa**, GroupKFold **pasa**. Diferencias de AUC en walk-forward: contra la última etiqueta conocida 0.091 [-0.030, 0.212]; contra el score Buffett 0.068 [-0.036, 0.190]; contra «cumple hoy» 0.001 [-0.073, 0.081]. Los intervalos de todas esas diferencias y los cambios entre corridas (`results/phase8a/first_rerun`, `second_rerun`, `third_rerun`, `fourth_rerun`) muestran que el resultado es inestable.

**Target A NO aceptado (decisión del usuario): el ML no aporta sobre las reglas simples.** La regla «cumple hoy ROE ≥ 15% y margen ≥ 40%», sin entrenar nada, obtiene AUC 0.816 contra 0.817 del LightGBM en walk-forward y 0.843 contra 0.825 en GroupKFold. La aceptación anunciada en la Fase 6 queda retirada. Pasar la regla de mayoría de folds no basta: no incluía esa regla simple y las diferencias con los demás baselines incluyen el cero.

### Sesgo de look-ahead (naive − as-of, LightGBM, mismas filas y folds)

| Validación | n | AUC naive | AUC as-of | ΔAUC (sesgo) | Δ log-loss |
|---|---|---|---|---|---|
| walk_forward | 337 | 0.844 | 0.817 | 0.027 [-0.019, 0.078] | -0.043 [-0.135, 0.031] |
| holdout | 66 | 0.887 | 0.891 | -0.003 [-0.062, 0.062] | 0.074 [-0.041, 0.219] |

Reemplaza el valor de −0.0072, que venía de un holdout sin purgar y sin intervalo.

### Capa 2 — Target B (corrida corregida, retorno en exceso del S&P 500)

Calibración sigmoide en orden temporal. Folds del modelo principal (walk-forward, especificación principal): calibrated ×7, uncalibrated: no inner folds ×2. Corridas anteriores: `results/phase8a/third_rerun/` (calibración sin orden temporal) y `fourth_rerun/` (antes de la regla de signo y rango).

| Especificación | Walk-forward AUC | Folds | ΔAUC vs. solo P/E | Folds ganados a solo P/E | Holdout (ya visto) | GroupKFold |
|---|---|---|---|---|---|---|
| **annual_12m (principal)** | 0.537 [0.442, 0.629] | 9 | -0.016 [-0.143, 0.110] | 4/9 | 0.468 [0.289, 0.655] | 0.520 [0.432, 0.610] |
| annual_36m | 0.618 [0.477, 0.762] | 5 | 0.119 [-0.065, 0.303] | 3/5 | 0.498 [0.311, 0.677] | 0.504 [0.378, 0.653] |
| annual_60m | 0.518 [0.336, 0.715] | 1 | -0.035 [-0.223, 0.165] | 0/1 | 0.463 [0.274, 0.645] | 0.665 [0.504, 0.812] |
| quarterly_12m | 0.554 [0.473, 0.624] | 10 | -0.042 [-0.121, 0.044] | 2/10 | 0.446 [0.254, 0.657] | 0.545 [0.471, 0.613] |
| quarterly_36m | 0.584 [0.465, 0.693] | 6 | 0.054 [-0.079, 0.181] | 3/6 | 0.561 [0.383, 0.740] | 0.666 [0.570, 0.763] |
| quarterly_60m | 0.587 [0.404, 0.746] | 1 | 0.016 [-0.151, 0.193] | 1/1 | 0.426 [0.260, 0.587] | 0.705 [0.583, 0.817] |

Todas las tablas: `docs/phase8a_target_a_tables.md`, `docs/phase8a_target_b_tables.md`, `docs/phase8a_scorecards.md`.
<!-- phase8a:end -->

## 9. Observaciones clave, análisis de error y limitaciones

**Limitaciones esperadas (de diseño):**
- **Etiquetas XBRL inconsistentes:** la misma métrica puede venir con tags distintos según la empresa. Es la principal fuente de errores de la Capa 1.
- **Sesgo de supervivencia — LIMITACIÓN ABIERTA, no resuelta.** Las 60 empresas del universo de la Capa 2 (Target A y B) existen hoy; el modelo nunca ve una empresa que quebró, fue absorbida o salió de bolsa. Para Target B se intentó agregar empresas deslistadas (Monsanto, Whole Foods, Time Warner, RadioShack, Bed Bath & Beyond, Sears): EDGAR conserva el registro del emisor (comprobado solo para Monsanto, CIK 1110783), pero `yfinance` no devolvió historia de precios para ninguno de los 6 símbolos probados, así que no se puede calcular su retorno ni su etiqueta. El sentido y el tamaño del efecto sobre los resultados no se han medido. Resolverlo requiere un proveedor de precios de pago con historia de empresas deslistadas (ver §12).
- **Muestra pequeña y dependiente:** los datos de una misma empresa en años consecutivos están correlacionados. El tamaño efectivo de la muestra es menor al número de filas.
- **Cambios de régimen:** tasas de interés, impuestos (35% a 21% en EE.UU.) y ciclos económicos alteran lo que significa "bueno". Los umbrales de Buffett son fijos y vienen de otra época.
- **Industrias distintas:** un D/E o un margen bruto razonable en software no lo es en retail. De ahí la comparación por industria.
- **Sin precios en EDGAR:** el análisis de valoración (P/E, equity bond) depende de una fuente externa.
- **Reexpresiones:** los datos "como se reportaron" y "como quedaron corregidos" pueden diferir. Para la Capa 2 hay que usar lo que era público en cada fecha.
- **Cobertura:** sin XBRL antes de ~2009-2010; bancos y aseguradoras fuera de alcance.

**Plan de análisis de error:**
1. Listar los falsos positivos y negativos más grandes y revisar a mano cada uno: ¿error de datos, de umbral o del modelo?
2. Desglosar el error por industria, por año y por tamaño de empresa.
3. Revisar la calibración (si el modelo dice 80%, ¿acierta ~80%?).
4. Usar SHAP para ver qué métricas pesan y si coinciden con la lógica de Buffett.
5. Registrar cada empresa donde el motor no pudo calcular una métrica (tag faltante) para ampliar el mapa de tags.

**Aviso:** el sistema es un filtro de calidad de negocio. No es una recomendación de compra ni de venta.

## 10. Orden de construcción sugerido

1. `edgar_client` + `normalizer` + mapa de tags, validado con 3 a 5 empresas.
2. `metrics` + `windows` (10Y/5Y/1Y/6M, TTM).
3. `scorer` con `benchmarks.json`.
4. `report` con plantillas.
5. Comparación por industria.
6. Capa 2: `features`, CV temporal, baseline, LightGBM, evaluación.
7. (Opcional) MLP de comparación.

## 11. Decisiones tomadas

- **Target de la Capa 2:** se usa el Target B (retorno futuro con precios), con técnicas para reducir ruido: retorno en exceso frente al índice o sector, target por rangos (tercio superior vs inferior), ventanas de 5 años sin solapamiento, P/E de entrada como feature e intervalos de confianza. Se espera una señal modesta. El Target A queda como prueba de depuración del pipeline.
- **Formato de salida:** página web sencilla donde el usuario escribe el ticker y recibe un reporte con tarjetas, semáforos 🟢🟡🔴 y gráficas de tendencia (10Y/5Y/1Y/6M). Beta en **Streamlit**; migración posterior a FastAPI + front-end si hace falta.
- **Historial:** base de datos **SQLite** (un archivo, sin servidor) con dos tablas principales: caché de datos de EDGAR y reportes guardados por ticker y fecha. Si complica la beta, se difiere.
- **Veredicto:** solo se emite con al menos 10 de las 14 métricas con dato; si no, "insufficient data".
- **Criterio de la Capa 1:** máximo 2% de valores equivocados, ninguno que cambie un color, y al menos 10 de 14 métricas con dato por empresa.
- **Industria:** los colores salen siempre del umbral fijo de la guía; la comparación con pares es solo informativa y no decide ningún color, puntaje ni veredicto. Es un cambio de regla, no una corrección de datos (`docs/fixed_threshold_rule_change.md`). La app no la ofrece: solo 12 de las 60 empresas tendrían 5 pares de su industria y tamaño (`docs/industry_peers_measurement.md`).
- **Hosting:** aplazado por el usuario.

## 12. Pendientes

- Fuente de precios: `yfinance` para la beta (decidido y en uso); proveedor de pago al lanzar el producto, detrás de la interfaz `PriceProvider` de `src/prices.py`.
- **Sesgo de supervivencia (abierto):** universo de entrenamiento con empresas deslistadas. Bloqueado por precios: `yfinance` no tiene historia de tickers deslistados (probado con 6). Requiere el proveedor de pago.
- **Target relativo al sector:** retorno en exceso frente al sector en vez de frente al S&P 500. Diferido a la fase siguiente; en la Fase 7 los resultados solo se **desglosan** por sector (descriptivo).
- **Comparación informativa con pares de industria (pendiente, fuera de la app):** medida dos veces y por debajo del criterio. Mismo tamaño: 12 de 60 (criterio 30). Banda de 0.1 a 10 veces la capitalización, con cifras de no más de 3 años: 18 de 60 (criterio 36). Solo por SIC, sin decidir: 44 de 60 (`docs/industry_peers_measurement_wide.md`). Con la banda amplia solo 19 empresas tienen siquiera 5 candidatos de su SIC: falta tamaño comparable, no cifras.
- (Opcional) MLP de comparación (§7).

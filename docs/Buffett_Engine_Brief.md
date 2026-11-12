# Buffett Engine — Brief técnico

Proyecto: motor que recibe un ticker de EE.UU. (NYSE/NASDAQ), descarga 10 años de datos de la SEC, calcula las métricas del libro *Warren Buffett and the Interpretation of Financial Statements*, las compara contra los benchmarks de Buffett y contra la industria, y entrega un veredicto 🟢🟡🔴 con su evolución a 10 años, 5 años, 1 año y 6 meses.

Estado: **diseño. Todavía no hay código ni resultados.** La sección 8 es una plantilla que se llena al ejecutar.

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

## 8. Implementation Results & Evaluation

**Pruebas de la Capa 1 (exactitud de datos):** comparado a mano contra el 10-K real de KO, MSFT, AAPL, MCO y WMT — ver `docs/phase1_validation.md` a `docs/phase5_validation.md` para el detalle completo. Revenue, Net Income y Diluted EPS coinciden exactamente (ej. KO FY2023: Revenue $45,754M, Net Income $10,714M, Diluted EPS $2.47, los tres ✅).

**Pruebas de la Capa 2 — Target A (fundamentos duraderos, promedio por modelo, 60 empresas / ~900 empresas-año, ver `docs/phase6_validation.md`):**

| Esquema de validación | Modelo | AUC | Log-loss | Precision@top-decil |
|---|---|---|---|---|
| Walk-forward (años nuevos) | Baseline aleatorio | ~0.50 | 0.947 | — |
| Walk-forward (años nuevos) | Baseline "igual que el año pasado" | — | 1.013 | — |
| Walk-forward (años nuevos) | Baseline score Buffett (sin ML) | — | 1.096 | — |
| Walk-forward (años nuevos) | Regresión logística | — | 0.593 | — |
| Walk-forward (años nuevos) | **LightGBM** | **0.839** | **0.460** | **0.65** |
| Group K-Fold (empresas nuevas) | **LightGBM** | **0.853** | **0.434** | **0.72** |

**Criterio de aceptación:** LightGBM superó a los 3 baselines obligatorios en el 100% de los folds (10/10 walk-forward, 5/5 group-k-fold), tanto por AUC como por log-loss — se acepta como modelo principal. La regresión logística también superó a los 3 baselines, aunque por un margen menor que LightGBM.

### Sesgo de look-ahead (reexpresiones) — medido, no solo teórico

Por pedido explícito del usuario, se corrió el pipeline completo DOS VECES: una con las features "naive" (usa siempre el valor más recientemente reexpresado de cada año fiscal, como en Fases 1-5) y otra con features "as-of-correct" (usa solo los datos públicos en la fecha del 10-K ORIGINAL de cada año, vía `normalizer.build_annual_table(..., as_of=...)`).

**Valor del sesgo medido** (mismo split train/holdout, mismas 865 empresas-año en ambas variantes, LightGBM):

| Métrica (holdout final) | Naive | As-of-correct | Sesgo (naive − as_of) |
|---|---|---|---|
| AUC | 0.9271 | 0.9343 | **−0.0072** |
| Log-loss | 0.2759 | 0.2755 | **+0.0003** |

**Conclusión:** para Target A, con este universo y este set de features, el sesgo de look-ahead medido es pequeño (ruido de fold, prácticamente despreciable) — y en esta corrida, en la dirección contraria a la esperada (naive salió ligeramente peor, no mejor). Esto NO invalida la preocupación teórica del §9 original (usar datos reexpresados sigue siendo conceptualmente incorrecto para ML), pero sí indica que, empíricamente, la magnitud del problema es modesta para este target y este universo — probablemente porque la mayoría de reexpresiones en los datos de EDGAR son correcciones menores, no reversiones grandes. `as_of_correct=True` se mantiene como el modo CORRECTO por default en `src/features.py`, aun con un efecto medido pequeño.

### Pruebas de la Capa 2 — Target B (retorno total en exceso del S&P 500)

Plan pre-registrado y comprometido en git **antes** de entrenar (`docs/phase7_preregistration.md`). Resultado principal fijado de antemano: horizonte de 12 meses, una entrada por 10-K original (filing + 3 días, precio del primer día hábil en o después), label = tercil del retorno en exceso dentro de la cohorte del año de entrada. Las 5 especificaciones restantes se reportan completas como robustez. Detalle en `docs/phase7_validation.md`; todas las tablas en `docs/phase7_results_tables.md` (generadas del output, sin transcripción a mano).

**Resultado principal (12 meses, entradas anuales, walk-forward con purga por fechas + embargo de 365 días; IC 95% por bootstrap agrupado empresa × año de entrada):**

| Modelo | AUC [IC 95%] |
|---|---|
| **LightGBM + P/E (principal, calibración sigmoide)** | **0.508 [0.403, 0.623]** |
| Baseline: solo P/E | 0.546 [0.417, 0.660] |
| Baseline: score Buffett (sin ML) | 0.475 [0.352, 0.605] |
| Baseline: aleatorio | 0.556 [0.437, 0.671] |

- LightGBM vs. solo P/E: ΔAUC −0.038 [−0.201, +0.138]. Con vs. sin P/E: −0.004 [−0.044, +0.038].
- Bootstrap por cohortes (sensibilidad): 0.508 [0.450, 0.582]. Holdout final (entradas 2024–2025): 0.400 [0.205, 0.593].
- **Criterio de aceptación: NO se acepta.** No supera al baseline de solo P/E (3 de 7 folds).
- **Ojo con la regla de folds del §6.3:** LightGBM "gana" en log-loss 7/7 contra el score Buffett y el aleatorio, pero solo porque está calibrado y predice cerca de 0.5, mientras esos baselines no son probabilidades. El AUC, que mide si ordena ganadoras arriba de perdedoras, no muestra diferencia. Para targets de retorno, la regla debería aplicarse sobre AUC o con todos los baselines calibrados.

**Robustez (AUC del modelo principal):** en ninguna especificación una prueba ordenada en el tiempo (walk-forward u holdout) da un intervalo que excluya 0.5. A 36 y 60 meses, GroupKFold ("empresas nuevas") da 0.73–0.76, pero es casi seguro una fuga temporal: entrena con otras empresas de los **mismos años**, y con ventanas solapadas aprende qué tipo de empresa ganó en cada época. Saber solo la tasa de éxito de cada sector en la muestra ya alcanza 0.70–0.74 en GroupKFold, mientras que el modelo entrenado solo con años anteriores llega a 0.46–0.59 en el holdout. Para targets de retorno, solo cuenta la validación ordenada en el tiempo. A 60 meses no hay folds walk-forward válidos: la purga (60 meses + 365 días) deja la primera prueba posible dentro del holdout.

**Precio de entrada para el P/E:** Yahoo entrega precios ya ajustados por splits posteriores; el EPS del 10-K está en la base de acciones de su fecha. Se des-ajusta el precio al realmente negociado (AAPL nov-2019: $255.82, no $64). Sin esta corrección el P/E habría salido errado por un factor de 4 (AAPL) a 40+ (NVDA).

**Conclusión:** con este universo (59 empresas sobrevivientes) y estas features, el Target B no muestra señal predictiva medible a 12 meses, ni una ventaja robusta a 36 o 60 meses. Esto es más débil que la "señal modesta" que anticipaba el §11, y probablemente **todavía optimista**, por el sesgo de supervivencia del §9. La Capa 1 (el producto) no depende de esto: sigue siendo un filtro de calidad de negocio, no un predictor de retornos.

## 9. Observaciones clave, análisis de error y limitaciones

**Limitaciones esperadas (de diseño):**
- **Etiquetas XBRL inconsistentes:** la misma métrica puede venir con tags distintos según la empresa. Es la principal fuente de errores de la Capa 1.
- **Sesgo de supervivencia — LIMITACIÓN ABIERTA, no resuelta.** Las 60 empresas del universo de la Capa 2 (Target A y B) existen hoy; el modelo nunca ve una empresa que quebró, fue absorbida o salió de bolsa. Para Target B se intentó agregar empresas deslistadas (Monsanto, Whole Foods, Time Warner, RadioShack, Bed Bath & Beyond, Sears): EDGAR sí conserva sus 10-K completos (ej. Monsanto, CIK 1110783), pero `yfinance` devuelve **cero** historia de precios para todas, así que no se puede calcular su retorno ni su etiqueta. Consecuencia: los resultados de Target B probablemente **sobreestiman** qué tan bien cualquier regla distingue ganadoras de perdedoras en el universo histórico real, porque las peores salidas posibles (quiebras, ventas forzadas) no están en la muestra. Resolverlo requiere un proveedor de precios de pago con historia de empresas deslistadas (ver §12).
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
- **Hosting:** aplazado por el usuario.

## 12. Pendientes

- Fuente de precios: `yfinance` para la beta (decidido y en uso); proveedor de pago al lanzar el producto, detrás de la interfaz `PriceProvider` de `src/prices.py`.
- **Sesgo de supervivencia (abierto):** universo de entrenamiento con empresas deslistadas. Bloqueado por precios: `yfinance` no tiene historia de tickers deslistados (probado con 6). Requiere el proveedor de pago.
- **Target relativo al sector:** retorno en exceso frente al sector en vez de frente al S&P 500. Diferido a la fase siguiente; en la Fase 7 los resultados solo se **desglosan** por sector (descriptivo).
- (Opcional) MLP de comparación (§7).

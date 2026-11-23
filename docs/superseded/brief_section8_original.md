> Superseded by Phase 8a; contains incorrect claims.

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


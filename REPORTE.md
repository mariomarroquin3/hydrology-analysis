# Río Lempa: caudal diario de GEOGloWS con ARIMA, GRU, LSTM, LightGBM y MS-GARCH

## 1. Los datos

**CSV analizado:** `Downloads\retrospective_710148392.csv` (descargado el 2026-12-02, copia en `data/raw/`). Es el caudal diario estimado por GEOGloWS v2 (m³/s) del 1940-01-01 al 2026-11-26, 31,742 días.

**¿Es el Lempa?** Sí, con una salvedad. El ID 710148392 cae en ~13.29°N, 88.78°O, en el tramo bajo del Lempa, cerca de la desembocadura. Lo ubiqué con la API `getriverid` de GEOGloWS. La tabla oficial de GEOGloWS da un área aportante de 16,525 km² (el Lempa tiene unos 18,000 km²) y orden de corriente 6.

**Salvedad:** no es un aforo. Es un modelo hidrológico forzado con ERA5 y ruteado por red de ríos. Ninguna fuente de este análisis es una medición en estación (CEL, MARN), porque no hay una API pública sin clave para eso.

| Fuente (API) | Qué es | Periodo |
|---|---|---|
| GEOGloWS v2 `retrospectivedaily` | El mismo ID, pedido por API. | 1940– |
| Open-Meteo Archive (ERA5) | Lluvia, promedio de 5 puntos de la cuenca (11 en la sección 9.8). | 1940– |
| NASA POWER (PRECTOTCORR) | Lluvia, mismos 5 puntos. | 1981– |

## 2. Datos y fuentes (`figures/01`, `02`, `05`)

- **El CSV se reproduce exacto por API.** Diferencia máxima 0.0000 sobre 31,742 días.
- **El caudal tiene un ciclo con dos picos,** uno en junio y el máximo en octubre. Es la lluvia de la estación húmeda más la canícula en julio–agosto.
- **Las lluvias de ERA5 y POWER difieren mucho en volumen.** ERA5 da 1,534 mm/año y POWER 1,051 mm/año. Correlacionan 0.79 en mensual y 0.46 en diario. La lluvia de la cuenca no está bien acotada con estas fuentes.
- **El caudal responde rápido a la lluvia.** La mejor correlación (0.80) es con la lluvia acumulada de 7 días, sin rezago.
- **No hay tendencia clara.** El caudal medio anual cambia +0.08 m³/s por año (media 260 m³/s), diferencia sin relevancia práctica.
- **Crecidas mayores del CSV:** 1969 (9,614 m³/s), 2008, 1950, 2011 y 1998. El récord de 1969 sale de una sola punta de 4 a 5 días. Mitch (1998) queda en el quinto lugar con 4,974 m³/s.

## 3. ARIMA y GRU (`figures/03`, `06`)

**Método.** Modelé log(q) como clima estacional (3 armónicos) más anomalía. Entrené con 1940–2015 y probé con 2016–2026. Los orígenes de evaluación son semanales (568 pronósticos), a 1, 3 y 7 días.

- **ARIMA:** orden elegido por BIC, (3,1,2).
- **GRU:** ventana de 30 días. Una versión usa solo el caudal y otra suma la lluvia ERA5, que es pasada y no incluye lluvia futura.

**RMSE de log(q), menor es mejor (NSE en m³/s entre paréntesis):**

| Modelo | 1 día | 3 días | 7 días |
|---|---|---|---|
| Persistencia | 0.233 (0.88) | 0.484 (0.46) | 0.737 (0.31) |
| ARIMA(3,1,2) | 0.196 (0.92) | 0.441 (0.58) | 0.635 (0.46) |
| GRU solo caudal | 0.200 (0.91) | 0.434 (0.58) | 0.616 (0.48) |
| GRU + lluvia ERA5 | **0.189** (0.90) | **0.332** (0.73) | **0.584** (0.47) |

- **A 1 día no hay diferencia práctica entre modelos.** ARIMA y GRU quedan casi iguales. ARIMA gana en NSE, es decir en las crecidas grandes.
- **A 3 días la lluvia es lo que más aporta.** El GRU con lluvia baja el error de log(q) de 0.44 a 0.33 y sube el NSE de 0.58 a 0.73. Con el GRU solo de caudal no hay ganancia sobre ARIMA, así que la mejora viene de la lluvia y no de la red neuronal.
- **A 7 días todo es débil.** El mejor modelo explica menos de la mitad de la varianza (NSE ≤ 0.48). Sin lluvia futura, que es lo que decide el caudal, la predictibilidad se agota.
- **El CSV tiene saltos día a día** (por ejemplo 107, 110, 94, 55, 46 m³/s al inicio de la serie) y el ARIMA pide una diferenciación, (3,1,2). Esto afecta cualquier uso del CSV para pronóstico de corto plazo.

## 4. MS-GARCH (`figures/04`, `07`, `08`)

**Método.** Apliqué un MS-GARCH de 2 regímenes (Haas, Mittnik y Paolella, 2004) a los residuos del ARIMA. Cada régimen tiene su GARCH(1,1) y errores Student-t. Lo implementé a mano con filtro de Hamilton y numba. Lo comparé con un GARCH(1,1) de un régimen y con varianza constante, entrenando con ≤2015 y evaluando 2016–2026 a un día. El ajuste del MS-GARCH usa los datos desde 1997.

- **Ajuste dentro de muestra.** AIC 13,310 contra 13,724 del GARCH de un régimen. La mejora es grande aunque el MS-GARCH tiene 9 parámetros y el GARCH 4.
- **Los regímenes siguen la estación.** El régimen de alta volatilidad ocupa el 98.7% de los días de mayo a octubre y el 25.6% de los de noviembre a abril. Dura en promedio 160 días, contra 114 el régimen bajo.
- **Los dos regímenes difieren en varianza y en dinámica.** La varianza incondicional del régimen alto es unas 9 veces la del bajo (2.26 contra 0.24 en unidades estandarizadas). El bajo reacciona a los choques (α = 0.52, β = 0.45); el alto es persistente (α = 0.10, β = 0.87). Conviene leerlo como "estación húmeda" más que como "régimen extremo".
- **Fuera de muestra.** El log-score por día es −1.043 con MS-GARCH, −1.075 con GARCH y −1.390 con varianza constante. La cobertura del intervalo de 90% es 88.7%, 86.8% y 87.1% respectivamente. El MS-GARCH es el mejor, pero todos quedan algo por debajo del 90% nominal.
- **Eventos extremos.** En Mitch, 12E 2011, Agatha, Amanda y Eta/Iota la probabilidad del régimen alto es 0.93–0.98. Eso es por la época del año y no porque el modelo detecte el evento.

## 5. Conclusiones

1. **El CSV es el Lempa bajo y reproduce el patrón estacional correcto** (dos picos, junio y octubre). Sin aforos no puedo decir qué tan fiel es en m³/s; antes de usarlo para dimensionar algo hay que contrastarlo con estaciones de CEL o MARN.
2. **Para pronosticar a 1 día basta ARIMA.** A 3 días hace falta lluvia como entrada, y ahí el GRU con ERA5 aporta una mejora real. A 7 días ningún modelo sirve sin lluvia pronosticada.
3. **La volatilidad del caudal es estacional y se modela bien con regímenes.** El MS-GARCH mejora el ajuste y los intervalos del CSV, pero el valor extra sobre un GARCH simple es modesto fuera de muestra.
4. **No hay tendencia ni cambio estructural en 86 años** en el caudal medio anual del CSV.

## 6. Límites

- Todo está basado en modelos, no en mediciones. Las conclusiones valen para el CSV, no necesariamente para el río real.
- El GRU se entrenó con una sola semilla, y las métricas salen de 568 orígenes semanales. Las diferencias pequeñas (por ejemplo a 1 día) no son concluyentes.
- El MS-GARCH es una implementación propia y no el paquete MSGARCH de R. Las tres inicializaciones llegaron al mismo óptimo.
- Los puntos de lluvia (5 puntos fijos) son una aproximación de la cuenca, que también incluye partes de Guatemala y Honduras.

## Descubrimientos y mejor modelo

**Mejor modelo en general: GRU con lluvia ERA5** (menor error de log(q) a 1, 3 y 7 días). Por necesidad:

| Necesidad | Mejor opción |
|---|---|
| 1 día | ARIMA(3,1,2) o GRU, casi empate; ARIMA es más simple y tiene mejor NSE |
| 3 días | GRU + lluvia (error 25% menor que ARIMA; NSE 0.73 contra 0.58) |
| 7 días | GRU + lluvia, pero ningún modelo basta sin lluvia pronosticada |
| Incertidumbre | MS-GARCH de 2 regímenes |

Hallazgos útiles: la lluvia pesa más que la sofisticación del modelo; el río responde en días; la incertidumbre es unas 3 veces mayor en mayo-octubre; los intervalos del 90% cubren solo 88.7%; según el CSV, la crecida de 1969 es ≈1.9 veces la de Mitch.

**Aforos:** no hay fuente pública con API. USGS no tiene sitios en la zona, GRDC exige descarga manual con términos de uso, y SNET/MARN/CEL requieren solicitud. Detalle en la sección 9.3 del PDF.

## 7. Correcciones respecto a la primera versión

- El CSV termina el 2026-11-26 (había escrito el 30).
- El MS-GARCH del CSV se ajustó con los datos desde 1997; las cifras de arriba son de ese ajuste.
- **GloFAS se retiró del análisis:** se había usado como segunda fuente de caudal, pero agregaba ruido (otra escala, 1997+ y sin aforos para decidir cuál es más fiel) y no cambiaba ninguna conclusión. Los archivos y scripts que lo usan siguen en la carpeta, sin documentarse.

Detalle completo en `../Documentacion_Lempa_ML.pdf`.

## 9. Versión 2: eventos, falsos positivos/negativos, LightGBM y stacking

Pipeline nuevo en `scripts/10`–`13` (`run_all_v2.ps1`). Todo va a `results/v2` y `figures/v2`; lo de las secciones 1–8 no se tocó.

**Diseño sin fuga.** Modelos base entrenados hasta 2010 (GRU y LightGBM con validación 2006–2010). Stacking, calibración de probabilidades y umbrales de alarma, solo con 2011–2015. Test 2016+ sin usar para ajustar nada. Se evalúa desde todos los orígenes diarios (≈4,000 en test, antes 568) y el GRU con 10 semillas. Los eventos son q > P90 o P95 de 1940–2015 (665 y 904 m³/s).
Los números de esta sección no son comparables con los de la sección 3: los modelos se entrenan hasta 2010 y no hasta 2015, y el GRU se corrió en GPU con torch 2.11.

**Modelos.** ARIMA, GRU solo caudal, GRU + lluvia, **LightGBM** (regresión directa por horizonte + clasificador de evento), promedio simple, stacking NNLS (global y por época) y stacking logístico para eventos. Para la alarma, cada modelo de regresión se vuelve probabilidad con una calibración Platt ajustada en 2011–2015. La regla de alarma por defecto maximiza F2 en esos años (castiga más perder una crecida que dar una falsa alarma); `events_metrics_*.csv` incluye también las reglas F1 y "recall ≥ 90%".

### 9.1 Regresión (test 2016+, RMSE de log q; NSE en m³/s con corrección de sesgo)

| Modelo | 1 d | 3 d | 7 d |
|---|---|---|---|
| ARIMA | 0.202 (0.92) | 0.455 (0.63) | 0.624 (0.47) |
| GRU + lluvia | 0.184 (0.93) | 0.346 (0.76) | 0.591 (0.51) |
| LightGBM | 0.176 (0.94) | 0.347 (0.75) | 0.594 (0.49) |
| Stack NNLS | **0.172** (0.94) | **0.340** (0.76) | **0.579** (0.50) |

La variación entre semillas del GRU es pequeña (desviación 0.001–0.008 en RMSE log), menor que las diferencias entre modelos a 3 días, pero del mismo orden a 1 y 7 días.

### 9.2 Eventos P95: falsos negativos (FN) y falsos positivos (FP) en test

CSV, 214 días de evento en test (regla F2):

| Modelo | h=1: FN / FP / F2 | h=3: FN / FP / F2 | h=7: FN / FP / F2 |
|---|---|---|---|
| ARIMA | 20 / 97 / 0.85 | 77 / 166 / 0.59 | 79 / 369 / 0.50 |
| GRU + lluvia | 15 / 87 / 0.87 | 36 / 183 / 0.73 | 78 / 302 / 0.53 |
| LightGBM (regresión) | 16 / 88 / 0.87 | **26** / 213 / **0.75** | 89 / 302 / 0.49 |
| Stack logístico | 16 / **75** / **0.88** | 35 / 187 / 0.73 | 91 / 253 / 0.50 |

- **A 1 día** todos son parecidos y el error es bajo. El MS-GARCH no mejora la alarma (F2 0.849 contra 0.846 de ARIMA solo).
- **A 3 días la lluvia reduce los FN de 77 a 26–39**, a costa de más FP. Con bootstrap por bloques (30 días, 300 repeticiones), la mejora de F2 frente a ARIMA es +0.13 a +0.15 con intervalo de 90% de [0.08, 0.21] o más. Es la única diferencia claramente fuera del ruido.
- **A 7 días ningún modelo sirve para alarmar** (F2 ≈ 0.5, más de 250 FP y casi 80 FN de 214). Los intervalos de las diferencias incluyen el cero.
- **El stacking no gana de forma consistente.** Iguala al mejor modelo individual (LightGBM o GRU+lluvia) en AP y en F2. El GRU solo de caudal recibe peso 0 en el NNLS en todos los horizontes.- **Lo que se queda sin detectar**: a 1 día, todos los FN del stack son crecidas en ascenso; a 3 días lo son el 75%. Los picos grandes se subestiman a 3 días (por ejemplo 3,929 m³/s del 2024-07-01 se pronostica en ≈1,100 m³/s a 3 días y ≈3,900 a 1 día).
- **Las probabilidades de ARIMA con sigma por época y las del MS-GARCH salen sin calibración propia**; ver `figures/v2/22_fiabilidad_csv.png`.

### 9.3 Qué usan los modelos (SHAP de LightGBM, permutación en el GRU)

- A 1 día pesa sobre todo el caudal actual (≈37–45% del |SHAP|). A 3 días la lluvia reciente es lo primero (≈30–38%). A 7 días, la lluvia acumulada (≈39% en los clasificadores).
- Barajar la lluvia en el GRU a 3 días sube el RMSE de log q de 0.34 a 0.80; barajar el caudal, a 0.67; barajar la estacionalidad, a 0.49.
- El error absoluto a 1 día es unas 4 veces mayor en el régimen alto del MS-GARCH (0.16–0.19) que en el bajo (≈0.04).
- Mismas cifras, mismo mensaje que en la sección 3: la lluvia pesa más que la arquitectura. Como GEOGloWS se forzó con ERA5, esto mide cuánto se parece cada modelo a su propio forzante, no necesariamente al río real.

### 9.4 Límites de la versión 2

- Solo hay 54 días de evento P95 en 2011–2015 para calibrar probabilidades y elegir umbrales. El stack logístico y los umbrales de alarma son poco estables.
- La alarma se evalúa día a día. La métrica por episodio (`pod_evento`, `far_evento`) agrupa días a ≤3 de separación y es aproximada.
- El ARIMA+MS-GARCH usa un MS-GARCH ajustado hasta 2015 y un ARIMA hasta 2010; la comparación a 1 día es aproximada.
- Solo se compararon con intervalos los modelos contra ARIMA; entre GRU, LightGBM y stack no hay intervalos.
- El análisis de importancia y de FP/FN es descriptivo y se hizo sobre test.
- Sin aforos reales (ver sección 6).

Archivos clave: `results/v2/events_metrics_csv.csv`, `regression_metrics_*.csv`, `events_boot_*.csv`, `shap_importancia_*.csv`, `fpfn_anatomia_*.csv`, `picos_test_*.csv`; figuras `20`–`33`.

### 9.5 Validación cruzada agrupada y estratificada (86 años)

Script `15_kfold_oof.py` + `16_oof_eval.py`. Un StratifiedKFold común mezclaría días vecinos entre entrenamiento y validación y daría métricas infladas, porque el caudal diario está autocorrelacionado. Por eso se usa `StratifiedGroupKFold` (5 folds): **cada año completo es de validación o de entrenamiento**, se estratifica por tener evento P95 a 3 días (quedaron entre 283 y 359 días de evento por fold), y se quitan del entrenamiento los 7 días previos y 30 posteriores a cada año de validación. Cada fold reajusta clima, ARIMA (orden fijo 3,1,2), GRU + lluvia (2 semillas) y LightGBM. El stacking, la calibración y los umbrales de alarma de cada fold se ajustan con los otros cuatro folds, y las métricas salen de juntar los cinco (bootstrap por **años completos**).

Esto **no simula un uso operativo** (los folds usan años futuros para entrenar). Sirve para estimar el desempeño en todo el registro: hay 1,588 días P95 y 318 días P99 (en el hold-out, 214 y 50).

Evento P95 (907 m³/s sobre todo el registro), regla F2, CSV:

| Modelo | h=1: FN / FP / F2 | h=3: FN / FP / F2 | h=7: FN / FP / F2 |
|---|---|---|---|
| ARIMA | 167 / 477 / 0.861 | 320 / 2116 / 0.651 | 321 / 4023 / 0.544 |
| GRU + lluvia | 102 / 509 / 0.890 | 191 / 1160 / 0.784 | 444 / 2396 / 0.578 |
| LightGBM (regr.) | 78 / 465 / 0.907 | 232 / 974 / 0.781 | 433 / 2576 / 0.573 |
| Stack NNLS | 77 / 489 / 0.905 | 198 / 1104 / 0.786 | 441 / 2520 / 0.572 |
| Stack logístico | 67 / 527 / 0.905 | 214 / 965 / 0.790 | 397 / 2856 / 0.573 |

- **La lluvia mejora a ARIMA con claridad a 1 y 3 días.** Mejora de F2 frente a ARIMA (IC 90%): LightGBM +0.045 [0.037, 0.055] a 1 día y +0.129 [0.112, 0.148] a 3 días. A 7 días la mejora es de +0.03 [0.01, 0.05], pequeña.
- **El stacking casi no aporta sobre el mejor modelo individual.** A 3 días, el stack logístico frente a LightGBM da +0.010 [0.001, 0.017] y el NNLS +0.005 [−0.003, 0.013]. A 1 y 7 días las diferencias incluyen 0.
- **P99:** a 3 días, F2 de 0.49 (ARIMA) a 0.64–0.66 con lluvia, y a 7 días entre 0.32 y 0.35 con intervalos anchos (por ejemplo 0.21–0.42). A 7 días ningún modelo se separa de forma robusta.
- **Regresión sobre los 86 años** (RMSE de log q): a 3 días, ARIMA 0.413, GRU + lluvia 0.257, LightGBM 0.259, Stack NNLS 0.253.
- **Patrón por década (stack logístico, 3 días, P95):** el recall ronda 0.9 hasta los 70 y en los 90 (0.89–0.93), baja a 0.76 en los 80 y a 0.80–0.83 desde 2000. Es descriptivo y no probé la causa.
- Límites: el stacking con predicciones fuera de fold tiene el sesgo leve habitual (los modelos base de otros folds vieron años del fold evaluado), el ARIMA usa orden fijo y el GRU solo 2 semillas.

Archivos: `results/v2/oof_events_*.csv`, `oof_boot_*.csv`, `oof_regression_*.csv`, `oof_patrones_*.csv`; figuras `40`–`41`.

### 9.6 Patrones en los 86 años del CSV

Script `17_patterns.py` (`results/v2/patrones_*.csv`, figuras `50`–`51`).

- **Sin tendencia significativa** (Mann-Kendall): máximo anual τ = 0.01 (p = 0.86), días sobre P95 por año τ = 0.03 (p = 0.71), caudal medio anual τ = −0.02 (p = 0.80), caudal medio de estiaje τ = −0.04 (p = 0.54).
- **Por década:** 1990 concentra más días extremos (72 días sobre P99, con Mitch en 1998) y 1980 muy pocos (5). El episodio más alto es el de 1969 (9,614 m³/s).
- **Niveles de retorno del máximo anual (Gumbel):** 10 años ≈ 3,929 m³/s; 50 años ≈ 5,731; 100 años ≈ 6,493 (extrapolación de 86 años de datos de modelo).
- **Caudal anual y lluvia anual de ERA5** correlacionan 0.93. El inicio de la época lluviosa cae en promedio en el día 137 del año, sin tendencia (p = 0.67).
- **Forma de las crecidas P95** (k-means, k = 4; el número de grupos es una elección mía y no se validó): 130 crecidas de septiembre con caudal previo ≈530 m³/s, 60 de octubre con base alta (≈850), 66 de agosto con base baja (≈240) y 15 de junio con base muy baja (≈49), la primera crecida de la temporada. Se distinguen sobre todo por el caudal previo.
- **Años más difíciles de pronosticar a 3 días (LightGBM):** 2026 (incompleto), 1998, 2023, 2024 y 2022. El error anual no correlaciona con los días de crecida del año (0.06).

### 9.7 Curtosis y colas pesadas

Script `18_kurtosis.py`. Curtosis en exceso (0 = normal) con IC 90% por bootstrap de bloques de 30 días; los p-valores clásicos (D'Agostino, Jarque-Bera) suponen independencia, dan 0 en todas las series y solo son orientativos.

| Serie | Asimetría | Curtosis en exceso (IC 90%) |
|---|---|---|
| q (m³/s) | 4.85 | 55.9 (20.8 a 94.1) |
| log q | 0.03 | −1.0 |
| Anomalía de log q | −0.24 | 1.5 (1.2 a 1.7) |
| Cambio diario de log q | 0.44 | 4.1 (3.5 a 4.7) |
| Residuo ARIMA, CSV | 0.23 | 4.3 (3.3 a 5.4) |
| Lluvia ERA5 | 4.03 | 34.5 (23.3 a 46.3) |

- **Las colas pesadas del residuo están en el estiaje:** curtosis 10.8 en noviembre–abril contra 1.9 en mayo–octubre. Por mes: diciembre 21.6, febrero 13.8, enero 12.7; mayo 0.6, julio 0.6.
- **No es solo heterocedasticidad estacional.** Dividir por la sigma mensual sube la curtosis a 6.3, y dividir por la desviación del MS-GARCH la sube a 7.4 (IC 3.9 a 11.6), con asimetría +1.04: los saltos hacia arriba siguen siendo sorpresas para ambos modelos de volatilidad.
- **Índice de cola (Hill, 5% superior):** α ≈ 2.7 para el caudal y 3.7–4.2 para el residuo y el cambio diario. Con α cerca de 4 la curtosis teórica es inestable, por eso los IC son anchos.
- **Implicación:** una normal con varianza constante subestima las colas, sobre todo en el estiaje. Una t con varianza por época es una referencia más razonable, y los FP/FN del estiaje conviene evaluarlos aparte de los de la época lluviosa.

### 9.8 Datos adicionales: lluvia de la cuenca y tramos aguas arriba

- Se descargaron 80 tramos de GEOGloWS en una rejilla de 0.2°. Casi todos son arroyos pequeños (media de 0.2 a 27 m³/s); solo el tramo 710253518, cerca de la presa 5 de Noviembre, es un afluente relevante (≈104 m³/s).
- **Descargado:** lluvia ERA5 en 6 puntos nuevos (11 en total), temperatura y ET0 en 4 puntos, y los 80 tramos de GEOGloWS. **No descargado:** ERA5-Land (humedad del suelo y presión) por el límite diario de Open-Meteo; las cifras de abajo no incluyen suelo ni presión.
- **Modelos con variables extra** (`15_kfold_oof.py --extra`, `16_oof_eval.py --tag csv_x`; 86 años, mismos folds). Variables: lluvia de toda la cuenca (acumulados 1–30 días, norte, este), temperatura/ET0 y el caudal de 8 tramos (los 7 pequeños más el 710253518).

| Modelo | RMSE log q 1 / 3 / 7 d | P95: FN / FP / F2 a 3 d |
|---|---|---|
| LightGBM | 0.138 / 0.259 / 0.518 | 232 / 974 / 0.781 |
| LightGBM + extra | 0.083 / 0.197 / 0.513 | 185 / 769 / 0.823 |
| GRU + extra | 0.091 / 0.202 / 0.509 | 181 / 787 / 0.823 |
| Stack logístico + extra | — | 151 / 876 / 0.829 |

- **Mejora a 1 y 3 días, no a 7.** F2 de P95 de LightGBM + extra frente a LightGBM: +0.034 (IC 90% 0.028 a 0.040) a 1 día y +0.042 (0.030 a 0.053) a 3 días; a 7 días −0.009 (−0.015 a −0.002). P99 a 3 días: +0.045 (0.017 a 0.072). El stacking sigue sin ganar claramente (stack logístico + extra frente a LightGBM + extra, +0.006).
- **Qué variable aporta** (ablación con LightGBM, RMSE de log q a 1 / 3 días; `25_ablacion_extra.py`): base 0.138 / 0.259; + lluvia de la cuenca 0.123 / 0.229; + temperatura y ET0 0.137 / 0.258 (nada); + tramo grande 0.117 / 0.236; + los 8 tramos 0.084 / 0.213; + lluvia y tramos 0.083 / 0.197. A 7 días ninguna variable ayuda (0.512–0.518).
- **Cómo leerlo:** los tramos aguas arriba son salidas del mismo modelo hidrológico (GEOGloWS, forzado con ERA5) que el caudal objetivo, así que parte de la mejora refleja la estructura interna del modelo y no información independiente; los 7 tramos pequeños reaccionan antes a la lluvia y sirven como indicador adelantado de la escorrentía. En una operación real equivaldrían a estaciones aguas arriba, que aquí no existen. El techo de 7 días no cambia.

### 9.9 LSTM como modelo base adicional

Script `19_lstm.py`: mismo diseño que el GRU + lluvia (1 capa de 64 unidades, ventana de 30 días, caudal + lluvia ERA5, misma pérdida), solo cambia la celda recurrente. Se evaluó en el hold-out (10 semillas) y en la validación agrupada (2 semillas, mismos folds que `15_kfold_oof.py`, verificado). No se tocó ninguna salida anterior.

| Modelo | RMSE log hold-out 1 / 3 / 7 d | RMSE log 86 años 1 / 3 / 7 d |
|---|---|---|
| GRU + lluvia | 0.184 / 0.346 / 0.591 | 0.147 / 0.257 / 0.512 |
| LSTM + lluvia | 0.184 / 0.343 / 0.587 | 0.148 / 0.258 / 0.513 |

- **El LSTM rinde igual que el GRU.** Por semilla (10 semillas, hold-out): LSTM 0.187 / 0.349 / 0.594 de RMSE medio contra 0.188 / 0.351 / 0.596 del GRU; la desviación entre semillas es 0.002 a 0.008.
- **En eventos tampoco hay ventaja** (86 años, P95, 3 días): diferencia de F2 del LSTM frente a LightGBM +0.005 (IC 90% −0.002 a +0.011); incluye 0. En P99 a 1 y 3 días queda por debajo de LightGBM (−0.016 y −0.019).
- **Agregarlo al stacking no cambia nada:** F2 del stack NNLS a 3 días, P95, 0.786 sin LSTM y 0.784 con LSTM. En los pesos promedio del NNLS a 3 días el GRU lleva 0.35 y el LSTM 0.25: comparten peso, lo que sugiere que contienen información muy parecida.
- **Hold-out, 3 días:** el LSTM tiene menos FP y más FN que el GRU (126 contra 183 FP y 51 contra 36 FN en P95), pero el F2 baja de 0.731 a 0.712. Es un cambio de punto de operación del umbral, no una mejora.
- **Conclusión:** como modelo base, el LSTM es redundante con el GRU en este problema. Archivos: `results/v2/lstm_holdout_csv.csv`, `lstm_holdout_semillas_csv.csv`, `oof_events_csv_l.csv`, `oof_boot_csv_l.csv`.

### 9.10 Preguntas de investigación

Cuatro preguntas evaluadas con scripts propios (`20`–`24`). Todas usan los folds agrupados de la sección 9.5, salvo las de series de tiempo por temporada. La de QWK se sustituyó por costos asimétricos (ver 9.10.2).

#### 9.10.1 ¿Cambió la varianza del caudal en la época seca en los últimos 20 años, y se relaciona con El Niño/La Niña? (`20_kurtosis_anios.py`, `24_q1_enso.py`)

Varianza y curtosis del cambio diario de log q por temporada (estiaje = nov–abr; la temporada se etiqueta con el año de abril). ENSO: índice ONI de NOAA CPC (`data/external/extra/oni.ascii.txt`, 1950+).

- **Sin cambio significativo de la varianza del estiaje.** Mann-Kendall: p = 0.38 en 1941–2026 y p = 0.50 en las últimas 20 temporadas. Razón de varianzas 2007–2026 contra 1987–2006: 1.11 (IC 90% 0.85 a 1.47; Mann-Whitney entre temporadas p = 0.62).
- **Curtosis del estiaje sin tendencia clara:** de 11.8 (1987–2006) a 16.0 (2007–2026), pero con intervalos que se solapan (ventana móvil de 20 temporadas: 12.8, 9.4 y 16.0 con IC 12.3 a 20.1 en la última).
- **La varianza del estiaje sí se relaciona con ENSO.** Spearman con el ONI de DJF: 0.48 (IC 90% 0.33 a 0.59; p ajustado por Holm < 0.001; n = 76 temporadas); controlando el caudal medio de la temporada, 0.44 (p ajustado = 0.001). Mediana de la varianza por fase: El Niño 0.024, Neutral 0.018, La Niña 0.013 (Kruskal-Wallis p = 0.0008).
- **En las últimas 20 temporadas no hay relación detectable** (ρ = 0.12, IC −0.23 a 0.45; n = 20), pero con 20 puntos no hay poder para verla.
- **La frecuencia de fases ENSO no cambió** entre 1987–2006 y 2007–2026 (χ² p = 0.73), y la tendencia de la varianza no cambia al controlar ENSO y nivel (+0.037 en log(varianza) por década, IC 90% −0.010 a +0.084).
- **Hallazgo no buscado:** en la época de lluvias la varianza sí aumenta (Mann-Kendall τ = 0.22, p = 0.002; +0.05 en log(varianza) por década, IC 90% 0.026 a 0.073, y casi igual al controlar nivel y ONI). ENSO no lo explica (correlación con el ONI ≈ 0); la dependencia con ONI² (p = 0.001) sugiere que las fases fuertes de ambos signos elevan la varianza.
- **Límites:** es un modelo forzado con ERA5, así que un cambio de varianza puede venir de cambios en ERA5 y no del río; la correlación con ENSO no es causal; se hicieron varias decenas de pruebas y la corrección de Holm solo se aplicó a las correlaciones.

Figuras `61` y `73`; archivos `kurt_anios_*.csv`, `q1_*.csv`.

#### 9.10.2 ¿Qué es más crítico, FN o FP? Costos asimétricos en lugar de QWK (`23_q2_costos.py`)

Qué es más crítico no lo decide el modelo: depende de la razón de costos c = costo(FN) / costo(FP). Con probabilidades calibradas, alertar conviene cuando P(evento) ≥ 1/(1+c). Evento P95, 86 años, LightGBM; costo normalizado = (c·FN + FP) / (c·N_eventos), donde 1 es no alertar nunca.

| c | h=3: FN / FP | Recall / precisión | Costo normalizado |
|---|---|---|---|
| 1 | 546 / 234 | 0.66 / 0.82 | 0.49 |
| 5 | 204 / 1,130 | 0.87 / 0.55 | 0.27 |
| 20 | 74 / 2,488 | 0.95 / 0.38 | 0.125 |
| 50 | 38 / 3,560 | 0.98 / 0.30 | 0.07 |

- **Pasar de c = 1 a c = 20 reduce los FN de 546 a 74 y multiplica los FP por diez.** Con c ≥ 5, evacuar «de más» sale más barato que perder una crecida; con c cercano a 1 no.
- **Entrenar con pérdida asimétrica no supera a calibrar y poner un umbral.** Regresión cuantílica con τ = c/(1+c): diferencia de costo normalizado frente a MSE + Platt + umbral teórico entre −0.005 y +0.006 en 8 de 9 combinaciones (IC 90% incluyen 0; a 7 días y c = 5, +0.019 [0.002, 0.038]). El clasificador ponderado por costo es peor: +0.02 a +0.12 a 1 y 3 días, y a 7 días con c ≥ 5 deja de alertar (+0.39 y +0.70).
- **QWK (secundario, 4 niveles: <P90, P90–P95, P95–P99, >P99).** Cortes fijos: QWK 0.928 / 0.831 / 0.510 a 1 / 3 / 7 días; cortes optimizados para QWK: 0.928 / 0.840 / 0.587. La ganancia viene de mover el punto de operación: a 3 días, FN 504 → 456 y FP 278 → 352; a 7 días, FN 1,124 → 881 y FP 299 → 830. QWK es simétrico y elige un compromiso FN/FP implícito que no corresponde a ninguna razón de costos declarada; por eso se sustituyó.

Figura `72`; archivos `q2_*.csv`.

#### 9.10.3 ¿Ventaja significativa de GRU/LSTM sobre los modelos clásicos con lluvia? (`21_q3_clasicos.py`)

Comparación justa: ARIMA no usa lluvia, así que se agregaron clásicos que sí (ridge con 30 rezagos diarios de lluvia, modelo aditivo con splines) y ablaciones. 86 años, mismos folds; diferencias pareadas con bootstrap por años. RMSE de log q a 1 / 3 / 7 días:

| Modelo | 1 d | 3 d | 7 d |
|---|---|---|---|
| ARIMA (sin lluvia) | 0.182 | 0.413 | 0.566 |
| Ridge, rezagos distribuidos (lineal) | 0.147 | 0.295 | 0.525 |
| Aditivo con splines (no lineal) | 0.154 | 0.295 | 0.524 |
| LightGBM sin acumulados de lluvia | 0.139 | 0.260 | 0.518 |
| LightGBM completo | 0.138 | 0.259 | 0.518 |
| GRU solo lluvia diaria | 0.147 | 0.254 | 0.510 |
| GRU + lluvia 7 d | 0.147 | 0.257 | 0.512 |
| LSTM + lluvia 7 d | 0.148 | 0.258 | 0.513 |

- **A 3 días, las redes mejoran claramente a los clásicos lineal y aditivo:** diferencia de RMSE −0.039 para el GRU frente al ridge (IC 90% −0.042 a −0.035) y −0.039 frente al aditivo. El modelo aditivo no mejora al lineal (−0.0001 [−0.002, +0.002]): la ventaja viene de interacciones entre variables (por ejemplo estado previo × lluvia), no de curvaturas aisladas.
- **No hay ventaja frente a LightGBM:** a 3 días el GRU queda en −0.002 (IC −0.004 a 0.000) y el LSTM en −0.001 (−0.004 a +0.001); a 1 día LightGBM es mejor (+0.009). A 7 días el GRU supera a LightGBM por poco (−0.006 [−0.010, −0.002]).
- **A 1 día el ridge con rezagos iguala a la red** (GRU − ridge = −0.0003 [−0.0015, +0.0010]).
- **Las redes aprenden la acumulación solas:** el GRU con solo lluvia diaria rinde igual o mejor que con la media de 7 días (a 3 días −0.003 [−0.005, −0.002]). Los árboles también prescinden de los acumulados (LightGBM sin acumulados +0.001 a 3 días).
- **En el 10% de los días más altos** la ventaja de la red sobre ridge a 3 días es mayor (−0.030) y no hay ventaja sobre LightGBM (+0.003, IC −0.004 a +0.010). Todos subestiman los picos (sesgo de −0.14 en log q a 3 días).
- Conclusión: la ventaja de las redes recurrentes es real frente a los modelos lineales y aditivos, pero no frente a gradient boosting con rezagos.

Figura `70`; archivos `q3_rmse.csv`, `q3_diferencias_pareadas.csv`.

#### 9.10.4 ¿Cómo afecta Mitch a los parámetros y a las métricas, y qué aporta el bootstrap? (`22_q4_mitch.py`)

En el CSV Mitch alcanza 4,974 m³/s el 1998-11-03 (quinto lugar; 1969 llega a 9,614). Ventana excluida: 1998-10-17 a 1998-11-25 (40 días: episodio P95 más 7 días antes y 14 después).

- **Los parámetros del ARIMA no cambian al quitar la ventana de Mitch** (diferencias ≤ 0.0005 en ar1–ar3, ma1–ma2 y σ²; curtosis del residuo 4.2777 contra 4.2775). Con bootstrap por años (misma remuestra con y sin Mitch, 86 remuestras que incluyen 1998) la diferencia es del orden de 0.01 a 0.04 errores estándar en los coeficientes.
- **Donde sí influye es en los umbrales y el nivel de retorno:** quitar la ventana baja el P95 de 907 a 901 m³/s, el P99 de 1,632 a 1,600 y el retorno a 50 años de 5,708 a 5,580. Son 0.2 a 0.5 errores estándar de bootstrap: pequeño frente a la incertidumbre de muestreo (por ejemplo ±716 m³/s en el retorno a 50 años).
- **Quitar el año 1998 completo sí pesa en la curtosis del residuo** (−0.70; z = −8.7, la mayor influencia entre los 86 años), en σ² y en ar2. Pero la ventana de Mitch no es la causa: el mayor residuo del CSV es el del 1998-06-18 (12 desviaciones). La rampa de Mitch dura varios días y el ARIMA la sigue; los saltos de un día son los que inflan la curtosis.
- **Reentrenar sin Mitch** (folds donde 1998 estaba en entrenamiento) cambia el RMSE de log q en menos de 0.0002, del orden del ruido de otra semilla. El F2 de P95 a 3 días baja −0.010 (IC 90% −0.018 a −0.004; ruido de semilla −0.002): Mitch ayuda un poco a aprender las crecidas grandes. Los FN y FP de P99 cambian en 6 días o menos.
- **Efecto en las métricas actuales:** quitar la ventana de Mitch de la evaluación cambia el F2 en 0.004 o menos. Quitar el año 1998 completo desplaza el F2 de P95 a 3 días en −0.003, del orden de la desviación de quitar cualquier año (0.002); está en el puesto 9 de 87 por influencia.
- **Aporte del bootstrap:** el bootstrap por años permite comparar el efecto de Mitch con el error de muestreo y con el ruido de semilla; en este caso es menor que ambos.
- **Límite:** el ν de la t de Student del residuo marginal sale en 1.8, inestable (la mezcla de varianzas del estiaje y de las lluvias deja la cola muy pesada); no se interpreta.

Figura `71`; archivos `q4_*.csv`.

#### 9.10.5 ¿Puede ARIMA usar la lluvia? ARIMAX (`26_arimax.py`)

Sí: regresión con errores ARMA(3,2) (ARIMAX) sobre la anomalía de log q, con lluvia ERA5 como regresores (log(1+lluvia) de los últimos 10 días y acumulados de 7 y 30 días, estandarizados con datos de entrenamiento). Para pronosticar a h días se usa la lluvia observada hasta el origen; la lluvia futura se sustituye por su media de entrenamiento (no se usa lluvia futura). El pronóstico manual coincide con statsmodels (error máximo ~1e-15). Mismos folds de la sección 9.5. Se agregó ARMA(3,2) sin lluvia, con el mismo orden, para separar el efecto de la lluvia del cambio de orden respecto a ARIMA(3,1,2).

RMSE de log q a 1 / 3 / 7 días, 86 años:

| Modelo | 1 d | 3 d | 7 d |
|---|---|---|---|
| ARIMA(3,1,2) sin lluvia | 0.182 | 0.413 | 0.566 |
| ARMA(3,2) sin lluvia | 0.182 | 0.418 | 0.580 |
| ARIMAX, 3 regresores de lluvia | 0.178 | 0.429 | 0.616 |
| ARIMAX, 12 regresores (10 rezagos + 7 y 30 d) | 0.154 | 0.349 | 0.787 |
| *ARIMAX con lluvia futura conocida (cota superior)* | *0.154* | *0.301* | *0.392* |
| Ridge con rezagos distribuidos (directo) | 0.147 | 0.295 | 0.525 |
| LightGBM | 0.138 | 0.259 | 0.518 |
| GRU + lluvia | 0.147 | 0.257 | 0.512 |

- **ARIMAX mejora a ARIMA a 1 y 3 días con suficientes rezagos de lluvia:** −0.027 (IC 90% −0.029 a −0.026) a 1 día y −0.064 (−0.068 a −0.060) a 3 días. Con solo 3 regresores la mejora es mínima a 1 día (−0.004) y empeora a 3 y 7 días.
- **No alcanza a los modelos directos:** a 3 días queda +0.053 por encima del ridge con rezagos distribuidos y +0.090 sobre LightGBM.
- **A 7 días ARIMAX empeora mucho (0.787 contra 0.566 de ARIMA).** La regresión trata la lluvia como un empujón inmediato y el término ARMA no guarda el almacenamiento de la cuenca; sin la lluvia de los días siguientes, el pronóstico vuelve rápido a la climatología. Los modelos directos aprenden la media condicional a cada horizonte y no tienen ese problema.
- **Cota superior:** con la lluvia futura conocida (como si hubiera un pronóstico meteorológico perfecto), el mismo ARIMAX baja a 0.301 a 3 días y 0.392 a 7 días, y el F2 de P95 a 7 días sube de ≈0.33 a 0.70 (FN 457 contra ≈1,120). Es consistente con que el techo de 7 días es información de lluvia futura. Es una cota inflada: la lluvia «futura» sale de ERA5, la misma que forzó el modelo de caudal.
- Conclusión: ARIMA puede usar la lluvia, y gana a 1–3 días, pero para pronosticar sin lluvia futura conviene un modelo directo por horizonte.

Figura `74`; archivos `arimax_*.csv`, `preds_arimax_csv.parquet`.

## 10. Reproducir

`requirements.txt` lista las versiones. Los scripts se ejecutan en orden desde la raíz:
`scripts/01_fetch_apis.py` → `02_compare_sources.py` → `03_arima_gru.py` → `04_msgarch.py` → `05_synthesis_figures.py` → `06_diagram.py` → `07_msgarch_utility.py` → `08_build_pdf.py`.
Aparte: `09_regimen_anual.py` (régimen alto por año) y `04_msgarch.py --compare` (reajuste con cortes 2005/2010/2015). Resultados en la sección 7.4 del PDF.
Se usó Python 3.14. PyTorch falló con rutas largas de Windows, así que el entorno se creó en una ruta corta (`C:\lempa_env`).
La tabla `v2-model-table.parquet` de GEOGloWS (245 MB, solo sirvió para ubicar el ID) se borró de la carpeta. Se baja de `https://geoglows-v2.s3.amazonaws.com/tables/v2-model-table.parquet`.
El entorno se recreó en `C:\lempa_env` (Python 3.13, mismas versiones que `requirements.txt` más `lightgbm`; torch CPU desde el índice de PyTorch).

Validación agrupada, patrones y curtosis (secciones 9.5–9.7): `python scripts/15_kfold_oof.py --source csv`, `16_oof_eval.py --tag csv`, `17_patterns.py`, `18_kurtosis.py`. Preguntas de investigación (9.10): `lempa_cv.py` (folds reutilizables), `20_kurtosis_anios.py`, `21_q3_clasicos.py`, `22_q4_mitch.py` (~20 min por el jackknife), `23_q2_costos.py`, `24_q1_enso.py` (usa `data/external/extra/oni.ascii.txt`, de NOAA CPC), `25_ablacion_extra.py`, `26_arimax.py`. `19_lstm.py` agrega el LSTM (hold-out y k-fold; después `16_oof_eval.py --tag csv_l`). `14_fetch_extra.py` descarga los datos adicionales (lluvia y tramos; con caché); `lempa_extra.py` los arma como variables.
Versión 2 (sección 9): `.\run_all_v2.ps1 -Source csv -Seeds 10`. Usa la GPU si hay CUDA (`LEMPA_DEVICE=cpu` fuerza CPU); en el entorno actual es torch 2.11.0+cu128 y LightGBM 4.7 (`requirements.txt` ya lo refleja). Una copia de la corrida anterior (3 semillas, CPU) está en `results/v2_cpu3`.

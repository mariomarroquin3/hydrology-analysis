# Estudio original: Río Lempa, caudal diario estimado (GEOGloWS) con ARIMA, GRU, LSTM, LightGBM y MS-GARCH

Análisis y pronóstico del caudal diario del bajo Lempa (1940–2026), falsos positivos y negativos con costos asimétricos,
patrones, curtosis, ENSO y preguntas de investigación. Todo es un producto de modelo (no hay aforos).

> Este archivo es el README del estudio original (en español). El resumen del proyecto está en el [README principal](../README.md).

## Qué leer
- `guia/guia_estudio_lempa.pdf`: guía de estudio (qué se usa y dónde, descubrimientos, matemáticas, preguntas).
- `slides/presentacion_lempa.pdf`: presentación.
- `Documentacion_Lempa_ML.pdf` y `REPORTE.md` (en esta carpeta, `docs/`): documentación completa.

## Cómo está organizado
- `scripts/01`–`09`: primera ronda (datos, ARIMA y GRU, MS-GARCH, figuras, PDF).
- `scripts/10`–`13` (`run_all_v2.ps1`, en la raíz): LightGBM, stacking, falsos positivos/negativos, interpretación.
- `scripts/14`–`26`: datos adicionales, k-fold agrupado, patrones, curtosis, LSTM, preguntas de investigación, ARIMAX.
- `results/` y `results/v2/`: tablas y JSON. Los `.parquet` y `results/v2/models/` **no** se versionan (se regeneran).
- Entorno: Python con `requirements.txt` más `lightgbm`; en esta máquina está en `C:\lempa_env`.

## Pendiente (para retomar): humedad del suelo y presión (ERA5-Land)
No se pudo descargar por el límite diario de Open-Meteo (la caché de peticiones no se versiona, así que se parte de cero en esa etapa).
1. `python scripts/14_fetch_extra.py era5land` (guarda caché y reintenta ante un 429; genera `data/external/extra/era5land_suelo_presion_diario.csv`).
2. `lempa_extra.py` ya incorpora ese archivo si existe: `python scripts/15_kfold_oof.py --source csv --extra`, luego `python scripts/16_oof_eval.py --tag csv_x` y `python scripts/25_ablacion_extra.py`.
3. Actualizar la sección 9.8 de `docs/REPORTE.md`, la 11.9 del PDF (`scripts/08_build_pdf.py`) y la diapositiva «Más datos».

## Notas
- GloFAS se retiró de la documentación; sus datos y scripts siguen en el repositorio, sin documentarse.
- Para regenerar los `.parquet`: `run_all_v2.ps1` y luego `scripts/15`, `16`, `19`, `21`, `22`, `23`, `25`, `26` (ver `docs/REPORTE.md`, sección 10).

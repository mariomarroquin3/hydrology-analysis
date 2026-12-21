# Lempa River flow forecast

Forecasting the daily flow of El Salvador's Lempa River 1 to 7 days ahead, with probability, at 7 points along the river.
Built as the final project for Stanford's *Probability for AI* course.

**Live demo:** https://mariomarroquin3.github.io/hydrology-analysis/ (the satellite-map version is at `/mapa/`)

## What it does

- Trains on 86 years of daily flow (1940–2026) from the GEOGloWS v2 model and ERA5 rainfall.
- At 3 days ahead it cuts the error by 47% compared with a naive forecast, and every forecast comes with a 90% range.
- Includes a 3D basin simulator that replays historic floods such as Hurricane Mitch (1998).
- Covers conditional probability and Bayes, random variables, maximum likelihood, regression and a small neural network, each with an interactive page.
- Updates itself every day with a GitHub Action.

**Limits:** all flows are model output (GEOGloWS) and rain reanalysis, not gauge measurements. This is not a flood warning service.

## Repository map

| Folder | What is in it |
|---|---|
| `stanford/` | The course submission: a self-contained React app (`App.jsx` is the entry point) with its data files. Imports only its own files plus `react`, `recharts` and `katex`, and makes no network calls. It has no README of its own because the course upload accepts code and data files only. |
| `stanford-site/` | A thin wrapper that builds `stanford/` as a normal website (used for GitHub Pages). |
| `app/` | A second app with a satellite 3D map (MapLibre). It needs internet for map tiles. See [`app/README.md`](app/README.md). |
| `scripts/` | Python pipeline, numbered in the order it was written. `27`–`29` build the app data and run the daily update. |
| `data/` | Source data: GEOGloWS flow, ERA5 rain, river path, live records. |
| `results/`, `figures/` | Tables, JSON and charts produced by the study scripts. |
| `docs/` | The original study (in Spanish): [`ESTUDIO.md`](docs/ESTUDIO.md), the full report and the documentation PDF. |
| `guia/`, `slides/` | Study guide and slides (LaTeX sources and PDFs). |
| `.github/workflows/` | `daily-update.yml` refreshes the data every day; `pages.yml` publishes the site. |

## Run the web app

```bash
cd stanford-site
npm install
npm run dev
```

Open http://localhost:5173. `npm run build` creates a static site in `stanford-site/dist`.

## Rebuild the data

```bash
pip install -r requirements.txt
python scripts/27_multisite_app_data.py   # trains the models, writes app/public/data
python scripts/28_stanford_bundle.py      # builds the data of the offline app in stanford/ (needs Pillow)
python scripts/29_daily_update.py         # what the daily Action runs
```

The older study scripts (`01`–`26`) and how to rerun them are described in [`docs/ESTUDIO.md`](docs/ESTUDIO.md).

## Data and credits

GEOGloWS v2 (river flow), ERA5 via Open-Meteo (rain), OpenStreetMap contributors (river path, ODbL),
AWS Open Data terrain tiles, Esri World Imagery (map version).

## License

MIT, see [`LICENSE`](LICENSE). The data files keep the licenses of their sources listed above.

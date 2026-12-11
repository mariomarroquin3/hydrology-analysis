# Lempa River Forecast (React app)

Interactive app for the Lempa River study: 3D map of the river, forecasts at 7 locations, results analysis and 86 years of history.

## Run

```bash
cd app
npm install
npm run dev
```

Open http://localhost:5173. `npm run build` creates a static site in `app/dist` that can be hosted anywhere.
The 3D map downloads terrain and satellite tiles, so it needs an internet connection.

## Rebuild the data

From the repository root:

```bash
python scripts/27_multisite_app_data.py
```

It reads `data/external/mainstem/` (daily GEOGloWS v2 flow at 7 reaches, station list, river path) and the ERA5 rainfall
file, trains the models and writes `app/public/data/`. Requires `numpy`, `pandas` and `scikit-learn`.

## Credits

GEOGloWS v2 (river flow), ERA5 via Open-Meteo (rain), OpenStreetMap contributors (river path, ODbL),
AWS Open Data terrain tiles, Esri World Imagery.

All flow values are model simulations, not gauge measurements. This is not a flood warning system.

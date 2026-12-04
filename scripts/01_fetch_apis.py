"""Descarga de fuentes externas por API para comparar con el CSV de GEOGloWS (rio Lempa).

Fuentes (todas sin clave):
  1. GEOGloWS v2 retrospectivo diario (mismo ID)   -> reproducibilidad del CSV
  2. Open-Meteo Flood API (GloFAS v4)              -> caudal, modelo independiente (1984+)
  3. Open-Meteo Archive (ERA5)                     -> precipitacion en la cuenca (1940+)
  4. NASA POWER                                    -> precipitacion corregida (1981+)
"""
import io
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "external"
OUT.mkdir(parents=True, exist_ok=True)

RIVER_ID = 710148392
LAT, LON = 13.29, -88.78          # tramo bajo del Lempa (ubicado con getriverid)
END = "2026-12-01"

# Puntos representativos de la cuenca (alta, media, baja) para precipitacion
BASIN_PTS = [(14.40, -89.20), (14.10, -89.00), (13.90, -88.90), (13.70, -88.80), (13.50, -88.80)]


def get(url, **params):
    for i in range(5):
        try:
            r = requests.get(url, params=params, timeout=180)
            if r.status_code == 429:
                time.sleep(20 * (i + 1))
                continue
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            print("  retry", i, e)
            time.sleep(5 * (i + 1))
    raise RuntimeError(url)


def geoglows():
    r = get(f"https://geoglows.ecmwf.int/api/v2/retrospectivedaily/{RIVER_ID}", format="json")
    j = r.json()
    df = pd.DataFrame({"time": pd.to_datetime(j["datetime"]), "geoglows_api": j[str(RIVER_ID)]})
    df.to_csv(OUT / "geoglows_api_retro.csv", index=False)
    print("geoglows retro", df.shape)
    r = get(f"https://geoglows.ecmwf.int/api/v2/forecaststats/{RIVER_ID}", format="json")
    j = r.json()
    import json
    (OUT / "geoglows_forecast_stats.json").write_text(json.dumps(j))


def glofas():
    best = []
    # celdas GloFAS ~0.05 grados: probamos vecinas y guardamos todas
    for dlat, dlon in [(0, 0), (0.05, 0), (-0.05, 0), (0, 0.05), (0, -0.05), (0.05, 0.05), (-0.05, -0.05)]:
        la, lo = round(LAT + dlat, 3), round(LON + dlon, 3)
        r = get("https://flood-api.open-meteo.com/v1/flood", latitude=la, longitude=lo,
                daily="river_discharge", start_date="1984-01-01", end_date=END)
        j = r.json()
        df = pd.DataFrame({"time": pd.to_datetime(j["daily"]["time"]), "glofas": j["daily"]["river_discharge"]})
        df["lat_cell"], df["lon_cell"] = j["latitude"], j["longitude"]
        df["q_lat"], df["q_lon"] = la, lo
        best.append(df)
        print("glofas", la, lo, "->", j["latitude"], j["longitude"], df.glofas.mean())
        time.sleep(1)
    pd.concat(best).to_csv(OUT / "glofas_candidates.csv", index=False)


def era5():
    frames = []
    spans = [("1940-01-01", "1959-12-31"), ("1960-01-01", "1979-12-31"), ("1980-01-01", "1999-12-31"),
             ("2000-01-01", "2014-12-31"), ("2015-01-01", END)]
    for la, lo in BASIN_PTS:
        parts = []
        for a, b in spans:
            r = get("https://archive-api.open-meteo.com/v1/archive", latitude=la, longitude=lo,
                    start_date=a, end_date=b, daily="precipitation_sum", timezone="UTC")
            parts.append(pd.DataFrame(r.json()["daily"]))
            time.sleep(1)
        df = pd.concat(parts)
        df["time"] = pd.to_datetime(df["time"])
        df["pt"] = f"{la},{lo}"
        frames.append(df)
        print("era5", la, lo, df.shape, flush=True)
    pd.concat(frames).to_csv(OUT / "era5_precip_points.csv", index=False)


def power():
    frames = []
    for la, lo in BASIN_PTS:
        r = get("https://power.larc.nasa.gov/api/temporal/daily/point", parameters="PRECTOTCORR",
                community="AG", latitude=la, longitude=lo, start="19810101", end="20261130", format="JSON")
        d = r.json()["properties"]["parameter"]["PRECTOTCORR"]
        df = pd.DataFrame({"time": pd.to_datetime(list(d.keys()), format="%Y%m%d"), "power_prec": list(d.values())})
        df["pt"] = f"{la},{lo}"
        frames.append(df)
        print("power", la, lo, df.shape)
    out = pd.concat(frames)
    out.loc[out.power_prec < -900, "power_prec"] = float("nan")
    out.to_csv(OUT / "nasa_power_precip_points.csv", index=False)


if __name__ == "__main__":
    import sys
    todo = {"geoglows": geoglows, "glofas": glofas, "era5": era5, "power": power}
    for fn in [todo[a] for a in sys.argv[1:]] or todo.values():
        try:
            fn()
        except Exception as e:
            print("FALLO", fn.__name__, e)

"""Descarga de datos adicionales de la cuenca del Lempa (todo sin clave, solo coordenadas publicas).

Etapas (se pueden pedir por nombre; cada una se salta si su archivo final ya existe):
  rivers   : rejilla de puntos -> river_id de GEOGloWS (getriverid) -> caudal retrospectivo diario de cada tramo unico
  era5x    : ERA5 (Open-Meteo Archive): lluvia en 6 puntos nuevos (Guatemala/Honduras/este) + temperatura media y ET0 en 4 puntos
             (los 5 puntos originales de lluvia ya estan en era5_precip_points.csv)
  era5land : ERA5-Land horario -> promedio diario de humedad del suelo (0-7 y 7-28 cm) y presion a nivel del mar (1950+), 4 puntos
  glofas   : caudal GloFAS (Open-Meteo Flood) en una rejilla gruesa (1997+, celdas ~0.05 grados)
Open-Meteo limita por hora: cada respuesta se guarda en data/external/extra/cache y ante un 429 se espera y se reintenta,
asi que se puede interrumpir y volver a lanzar sin perder lo ya descargado.
Uso: python scripts/14_fetch_extra.py [rivers] [era5x] [era5land] [glofas]
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "external" / "extra"
CACHE = OUT / "cache"
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(exist_ok=True)
END = "2026-12-01"

LATS = np.round(np.arange(13.5, 14.95, 0.2), 2)
LONS = np.round(np.arange(-89.8, -87.95, 0.2), 2)
GLOFAS_LATS = np.round(np.arange(13.5, 14.95, 0.4), 2)
GLOFAS_LONS = np.round(np.arange(-89.8, -87.95, 0.4), 2)
NEW_PTS = [(14.55, -89.35), (14.25, -89.45), (14.30, -88.60), (14.05, -88.30), (13.85, -88.15), (13.95, -89.25)]
CLIMA_PTS = [(14.40, -89.20), (13.90, -88.90), (14.55, -89.35), (14.05, -88.30)]
SOIL_PTS = [(14.55, -89.35), (14.10, -89.00), (13.85, -88.15), (13.50, -88.80)]


def get_json(url, **params):
    """GET con cache en disco; ante 429 espera 10 min y reintenta (hasta ~3 h)."""
    key = hashlib.md5((url + json.dumps(params, sort_keys=True)).encode()).hexdigest()
    f = CACHE / f"{key}.json"
    if f.exists():
        return json.loads(f.read_text())
    for i in range(20):
        try:
            r = requests.get(url, params=params, timeout=300)
            if r.status_code == 429:
                print(f"  429 ({r.text[:60]}), espero 10 min [{i + 1}/20]", flush=True)
                time.sleep(600)
                continue
            r.raise_for_status()
            j = r.json()
            f.write_text(json.dumps(j))
            return j
        except requests.RequestException as e:
            print("  reintento", i, str(e)[:100], flush=True)
            time.sleep(10 * (i + 1))
    raise RuntimeError(url)


def rivers():
    f_map, f_q = OUT / "geoglows_rejilla_ids.csv", OUT / "geoglows_tramos_caudal.csv"
    if f_q.exists():
        print("rivers: ya existe")
        return
    rows = []
    for la in LATS:
        for lo in LONS:
            rows.append(dict(lat=la, lon=lo, river_id=int(get_json("https://geoglows.ecmwf.int/api/v2/getriverid", lat=float(la), lon=float(lo))["river_id"])))
    m = pd.DataFrame(rows)
    m.to_csv(f_map, index=False)
    ids = sorted(m.river_id.unique())
    cols = {}
    for k, rid in enumerate(ids):
        j = get_json(f"https://geoglows.ecmwf.int/api/v2/retrospectivedaily/{rid}", format="json")
        cols[rid] = pd.Series(j[str(rid)], index=pd.to_datetime(j["datetime"]).tz_localize(None).normalize(), name=rid)
        print(f"  {k + 1}/{len(ids)} {rid}", flush=True)
    pd.DataFrame(cols).to_csv(f_q)


SPANS = [("1940-01-01", "1959-12-31"), ("1960-01-01", "1979-12-31"), ("1980-01-01", "1999-12-31"),
         ("2000-01-01", "2014-12-31"), ("2015-01-01", END)]


def era5x():
    f = OUT / "era5_extra_puntos.csv"
    if f.exists():
        print("era5x: ya existe")
        return
    old = pd.read_csv(ROOT / "data" / "external" / "era5_precip_points.csv", parse_dates=["time"])
    frames = [old.rename(columns={"precipitation_sum": "precipitation_sum"})[["time", "precipitation_sum", "pt"]]]
    for la, lo in sorted(set(NEW_PTS + CLIMA_PTS)):
        var = "precipitation_sum,temperature_2m_mean,et0_fao_evapotranspiration" if (la, lo) in CLIMA_PTS and (la, lo) in NEW_PTS else \
              ("precipitation_sum" if (la, lo) in NEW_PTS else "temperature_2m_mean,et0_fao_evapotranspiration")
        parts = []
        for a, b in SPANS:
            j = get_json("https://archive-api.open-meteo.com/v1/archive", latitude=la, longitude=lo, start_date=a, end_date=b, daily=var, timezone="UTC")
            parts.append(pd.DataFrame(j["daily"]))
        d = pd.concat(parts)
        d["time"] = pd.to_datetime(d["time"])
        d["pt"] = f"{la},{lo}"
        frames.append(d)
        print("era5x", la, lo, d.shape, flush=True)
    pd.concat(frames, ignore_index=True).to_csv(f, index=False)


def era5land():
    f = OUT / "era5land_suelo_presion_diario.csv"
    if f.exists():
        print("era5land: ya existe")
        return
    frames = []
    spans = [(f"{y}-01-01", f"{y + 9}-12-31" if y + 9 < 2026 else END) for y in range(1950, 2027, 10)]
    for la, lo in SOIL_PTS:
        parts = []
        for a, b in spans:
            j = get_json("https://archive-api.open-meteo.com/v1/archive", latitude=la, longitude=lo, start_date=a, end_date=b,
                         hourly="soil_moisture_0_to_7cm,soil_moisture_7_to_28cm,pressure_msl", models="era5_land", timezone="UTC")
            h = pd.DataFrame(j["hourly"])
            h["time"] = pd.to_datetime(h["time"])
            parts.append(h.set_index("time").resample("D").mean())
        d = pd.concat(parts)
        d["pt"] = f"{la},{lo}"
        frames.append(d.reset_index())
        print("era5land", la, lo, d.shape, flush=True)
    pd.concat(frames).to_csv(f, index=False)


def glofas():
    f = OUT / "glofas_rejilla.csv"
    if f.exists():
        print("glofas: ya existe")
        return
    frames, seen = [], set()
    for la in GLOFAS_LATS:
        for lo in GLOFAS_LONS:
            j = get_json("https://flood-api.open-meteo.com/v1/flood", latitude=float(la), longitude=float(lo),
                         daily="river_discharge", start_date="1997-01-01", end_date=END)
            cell = (round(j["latitude"], 3), round(j["longitude"], 3))
            if cell in seen:
                continue
            seen.add(cell)
            d = pd.DataFrame({"time": pd.to_datetime(j["daily"]["time"]), "glofas": j["daily"]["river_discharge"]})
            d["cell_lat"], d["cell_lon"] = cell
            frames.append(d)
    out = pd.concat(frames)
    out.to_csv(f, index=False)
    print(f"glofas: {len(seen)} celdas unicas")


if __name__ == "__main__":
    todo = dict(rivers=rivers, era5x=era5x, era5land=era5land, glofas=glofas)
    for name in (sys.argv[1:] or list(todo)):
        t = time.time()
        try:
            todo[name]()
        except Exception as e:
            print("FALLO", name, e, flush=True)
        print(f"-- {name}: {time.time() - t:.0f}s", flush=True)

"""Builds the data files of the offline (Stanford) version of the app in ./stanford.

  terrain.json  : elevation grid of the basin, from AWS Open Data terrain tiles (terrarium encoding)
  prob.json     : counts used by the probability page (conditional probability / Bayes)
  events.json   : daily flow and rain during historic floods, replayed by the simulator
  learn.json    : histograms, yearly counts and a sample of days for the likelihood, regression and neural-network sections
  monthly.json  : monthly mean flow of every year, drawn as the heat calendar of the history page
  *.json        : copies of the data exported by 27_multisite_app_data.py

Run from the repo root after script 27:  python scripts/28_stanford_bundle.py   (needs Pillow)
"""
import io
import json
import math
import shutil
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "app" / "public" / "data"
MS = ROOT / "data" / "external" / "mainstem"
OUT = ROOT / "stanford"
WEST, EAST, SOUTH, NORTH = -89.70, -88.15, 13.10, 14.65
COLS, ROWS = 300, 300
ZOOM = 10


def tile_xy(lon, lat):
    n = 2 ** ZOOM
    x = (lon + 180) / 360 * n
    y = (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n
    return x, y


def terrain():
    x0, y0 = tile_xy(WEST, NORTH)
    x1, y1 = tile_xy(EAST, SOUTH)
    xs, ys = range(int(x0), int(x1) + 1), range(int(y0), int(y1) + 1)
    mosaic = np.zeros((len(ys) * 256, len(xs) * 256))
    for i, tx in enumerate(xs):
        for j, ty in enumerate(ys):
            url = f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{ZOOM}/{tx}/{ty}.png"
            raw = urllib.request.urlopen(url, timeout=60).read()
            rgb = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=float)
            mosaic[j * 256:(j + 1) * 256, i * 256:(i + 1) * 256] = rgb[..., 0] * 256 + rgb[..., 1] + rgb[..., 2] / 256 - 32768
    heights = []
    for lat in np.linspace(NORTH, SOUTH, ROWS):
        for lon in np.linspace(WEST, EAST, COLS):
            x, y = tile_xy(lon, lat)
            px = min(int((x - xs[0]) * 256), mosaic.shape[1] - 1)
            py = min(int((y - ys[0]) * 256), mosaic.shape[0] - 1)
            heights.append(int(round(max(mosaic[py, px], 0))))
    data = dict(west=WEST, east=EAST, south=SOUTH, north=NORTH, cols=COLS, rows=ROWS, h=heights)
    (OUT / "terrain.json").write_text(json.dumps(data, separators=(",", ":")))
    print("terrain", len(xs) * len(ys), "tiles, max elevation", max(heights))


def probability():
    stations = json.loads((SRC / "stations.json").read_text(encoding="utf-8"))
    Q = pd.read_csv(MS / "discharge_daily.csv", index_col=0, parse_dates=True)
    out = {}
    for s in stations:
        q = Q[str(s["riverId"])].dropna()
        p75 = float(q.quantile(0.75))
        entry = dict(p75=round(p75, 1))
        for h in (1, 3, 7):
            high = (q > p75).values[:-h]
            flood = (q > s["p95"]).values[h:]
            entry[str(h)] = dict(n=len(high), flood=int(flood.sum()), high=int(high.sum()), both=int((high & flood).sum()))
        out[s["key"]] = entry
    (OUT / "prob.json").write_text(json.dumps(out, separators=(",", ":")))


def learning():
    """Data for the probability page's deeper sections: daily-flow histogram, yearly flood counts,
    and a fixed random sample of days (year, day of year, ln flow today, ln flow 3 days ago, ln flow 7 days later)."""
    stations = json.loads((SRC / "stations.json").read_text(encoding="utf-8"))
    Q = pd.read_csv(MS / "discharge_daily.csv", index_col=0, parse_dates=True)
    rng = np.random.default_rng(2026)
    out = {}
    for s in stations:
        q = Q[str(s["riverId"])].dropna().clip(lower=0.1)
        ln = np.log(q.values)
        counts, edges = np.histogram(ln, bins=40)
        # flood days and flood events (a new event starts after 5 days below the P95 threshold) in each year
        over = np.flatnonzero(q.values > s["p95"])
        days_by_year, events_by_year, last = {}, {}, -99
        for i in over:
            y = int(q.index[i].year)
            days_by_year[y] = days_by_year.get(y, 0) + 1
            if i - last > 5:
                events_by_year[y] = events_by_year.get(y, 0) + 1
            last = i
        years = list(range(int(q.index.year.min()), int(q.index.year.max()) + 1))
        # sample of days that have the 3 days before and the 7 days after
        ok = np.arange(3, len(q) - 7)
        pick = np.sort(rng.choice(ok, size=1200, replace=False))
        rows = [[int(q.index[i].year), int(q.index[i].dayofyear), round(float(ln[i]), 3), round(float(ln[i - 3]), 3), round(float(ln[i + 7]), 3)] for i in pick]
        out[s["key"]] = dict(
            n=int(len(ln)), lnMean=round(float(ln.mean()), 4), lnSd=round(float(ln.std()), 4),
            qMean=round(float(q.mean()), 2), qSd=round(float(q.std()), 2),
            hist=dict(lo=round(float(edges[0]), 4), width=round(float(edges[1] - edges[0]), 5), counts=[int(c) for c in counts]),
            years=years, floodDays=[days_by_year.get(y, 0) for y in years], floodEvents=[events_by_year.get(y, 0) for y in years],
            rows=rows)
    (OUT / "learn.json").write_text(json.dumps(out, separators=(",", ":")))


def monthly():
    stations = json.loads((SRC / "stations.json").read_text(encoding="utf-8"))
    Q = pd.read_csv(MS / "discharge_daily.csv", index_col=0, parse_dates=True)
    years = list(range(Q.index.year.min(), Q.index.year.max() + 1))
    out = {}
    for s in stations:
        m = Q[str(s["riverId"])].dropna().resample("MS").mean()
        grid = [[None] * 12 for _ in years]
        for t, v in m.items():
            grid[t.year - years[0]][t.month - 1] = round(float(v), 1)
        out[s["key"]] = grid
    (OUT / "monthly.json").write_text(json.dumps(dict(years=years, stations=out), separators=(",", ":")))


def events():
    """Daily flow at every station and daily rain at every ERA5 point for well-known flood episodes."""
    stations = json.loads((SRC / "stations.json").read_text(encoding="utf-8"))
    Q = pd.read_csv(MS / "discharge_daily.csv", index_col=0, parse_dates=True)
    e = pd.read_csv(ROOT / "data" / "external" / "extra" / "era5_extra_puntos.csv", parse_dates=["time"])
    rain = e.pivot_table(index="time", columns="pt", values="precipitation_sum")
    episodes = [
        ("1969", "September 1969 record flood", "1969-08-20", "1969-09-25"),
        ("mitch", "Hurricane Mitch, 1998", "1998-10-15", "1998-11-20"),
        ("12e", "Tropical Depression 12-E, 2011", "2011-10-01", "2011-11-05"),
        ("amanda", "Storms Amanda and Cristobal, 2020", "2020-05-20", "2020-06-25"),
        ("etaiota", "Hurricanes Eta and Iota, 2020", "2020-10-28", "2020-12-02"),
        ("2024", "Rainy season 2024", "2024-05-15", "2024-07-20"),
    ]
    out = []
    for key, name, a, b in episodes:
        days = pd.date_range(a, b)
        out.append(dict(
            key=key, name=name, start=a,
            q={s["key"]: [round(float(v), 1) for v in Q[str(s["riverId"])].reindex(days)] for s in stations},
            rain=[[round(float(v), 1) for v in rain[c].reindex(days).fillna(0)] for c in rain.columns]))
    points = [[float(v) for v in c.split(",")] for c in rain.columns]
    (OUT / "events.json").write_text(json.dumps(dict(rainPoints=points, events=out), separators=(",", ":")))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for f in SRC.glob("*.json"):
        shutil.copy(f, OUT / f.name)
    probability()
    learning()
    monthly()
    events()
    terrain()

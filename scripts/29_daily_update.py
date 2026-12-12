"""Daily update of the river data. Safe to run every day (cron / GitHub Actions).

  1. Final flow   : GEOGloWS retrospective simulation (published with some days of delay)
  2. Recent flow  : GEOGloWS forecast records, preliminary values up to yesterday, accumulated in data/external/live
  3. Outlook      : GEOGloWS official 15-day ensemble forecast
  4. Rain         : ERA5 (Open-Meteo archive) up to the last final day
If the final series gained new days, the models are re-run (script 27). The app data is always refreshed.

Run from the repo root:  python scripts/29_daily_update.py
"""
import importlib.util
import json
import shutil
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
MS = ROOT / "data" / "external" / "mainstem"
LIVE = ROOT / "data" / "external" / "live"
RAIN = ROOT / "data" / "external" / "extra" / "era5_extra_puntos.csv"
APP = ROOT / "app" / "public" / "data"
STANFORD = ROOT / "stanford"
GEOGLOWS = "https://geoglows.ecmwf.int/api/v2"


def get(url, **params):
    for attempt in range(5):
        try:
            r = requests.get(url, params=params, timeout=240)
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError) as e:
            print("  retry", attempt + 1, str(e)[:120], flush=True)
            time.sleep(20 * (attempt + 1))
    raise RuntimeError(f"could not download {url}")


def daily(times, values):
    """3-hourly API values -> daily mean."""
    s = pd.Series(pd.to_numeric(pd.Series(values), errors="coerce").values,
                  index=pd.to_datetime(times).tz_localize(None))
    return s.dropna().resample("D").mean().dropna()


def final_flow(stations):
    cols = {}
    for s in stations:
        rid = str(s["river_id"])
        j = get(f"{GEOGLOWS}/retrospectivedaily/{rid}", format="json")
        cols[rid] = pd.Series(j[rid], index=pd.to_datetime(j["datetime"]).tz_localize(None).normalize())
        print("  final", s["key"], cols[rid].index[-1].date(), flush=True)
    return pd.DataFrame(cols).dropna()


def recent_and_outlook(stations, today):
    records, outlook = {}, {}
    for s in stations:
        rid = s["river_id"]
        j = get(f"{GEOGLOWS}/forecastrecords/{rid}", format="json")
        d = daily(j["datetime"], j["average_flow"])
        records[str(rid)] = d[d.index < today]  # only complete days
        j = get(f"{GEOGLOWS}/forecaststats/{rid}", format="json")
        parts = {k: daily(j["datetime"], j[f"flow_{k}"]) for k in ("med", "25p", "75p")}
        o = pd.DataFrame(parts).dropna()
        outlook[s["key"]] = [dict(date=str(t.date()), med=round(r["med"], 1), lo=round(r["25p"], 1), hi=round(r["75p"], 1))
                             for t, r in o.iterrows()]
        print("  recent", s["key"], records[str(rid)].index[-1].date(), flush=True)
    return pd.DataFrame(records), outlook


def update_rain(end):
    old = pd.read_csv(RAIN, parse_dates=["time"])
    points = sorted(old.pt.unique())
    start = old.time.max() - pd.Timedelta(days=14)  # re-download the last two weeks: recent ERA5 gets revised
    if end <= old.time.max():
        return
    lat, lon = zip(*(p.split(",") for p in points))
    j = get("https://archive-api.open-meteo.com/v1/archive", latitude=",".join(lat), longitude=",".join(lon),
            start_date=str(start.date()), end_date=str(end.date()), daily="precipitation_sum", timezone="UTC")
    new = []
    for pt, block in zip(points, j):
        df = pd.DataFrame(block["daily"])
        df["time"], df["pt"] = pd.to_datetime(df["time"]), pt
        new.append(df.dropna(subset=["precipitation_sum"]))
    new = pd.concat(new)
    merged = pd.concat([old, new]).drop_duplicates(["time", "pt"], keep="last").sort_values(["pt", "time"])
    merged.to_csv(RAIN, index=False, date_format="%Y-%m-%d")
    print("  rain up to", merged.time.max().date())


def main():
    today = pd.Timestamp(datetime.now(timezone.utc).date())
    stations = json.loads((MS / "stations.json").read_text(encoding="utf-8", errors="replace"))
    old = pd.read_csv(MS / "discharge_daily.csv", index_col=0, parse_dates=True)

    final = final_flow(stations)
    new_records, outlook = recent_and_outlook(stations, today)
    new_days = final.index[-1] > old.index[-1]

    # keep every preliminary day we have ever seen; the API only keeps about two weeks
    LIVE.mkdir(parents=True, exist_ok=True)
    store = LIVE / "recent_daily.csv"
    if store.exists():
        past = pd.read_csv(store, index_col=0, parse_dates=True)
        new_records = new_records.combine_first(past)
    new_records.round(2).to_csv(store, index_label="date")

    if new_days:
        print(f"New final days: {old.index[-1].date()} -> {final.index[-1].date()}. Re-running the models...")
        update_rain(final.index[-1])
        final.to_csv(MS / "discharge_daily.csv", index_label="date")
        subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "scripts" / "27_multisite_app_data.py")], check=True)
    else:
        print("No new final days; keeping the current models.")

    live = dict(updated=str(today.date()), finalEnd=str(final.index[-1].date()), stations={})
    for s in stations:
        rid = str(s["river_id"])
        f = final[rid].iloc[-45:]
        p = new_records[rid].dropna()
        days = pd.date_range(f.index[0], max(f.index[-1], p.index[-1]))
        recent = [dict(date=str(t.date()),
                       final=round(float(f[t]), 1) if t in f.index else None,
                       recent=round(float(p[t]), 1) if t in p.index else None) for t in days]
        live["stations"][s["key"]] = dict(recent=recent, outlook=outlook[s["key"]])
    text = json.dumps(live, separators=(",", ":"))
    (APP / "live.json").write_text(text)
    refresh_stanford(text)
    print("Done. Data updated", live["updated"])


def refresh_stanford(live_text):
    spec = importlib.util.spec_from_file_location("bundle", ROOT / "scripts" / "28_stanford_bundle.py")
    bundle = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bundle)
    for f in APP.glob("*.json"):
        shutil.copy(f, STANFORD / f.name)
    (STANFORD / "live.json").write_text(live_text)
    bundle.probability()
    bundle.monthly()
    bundle.learning()
    bundle.events()
    # ready-to-upload zip next to the repo files
    local = ROOT.parent / "lempa-stanford.zip"
    with zipfile.ZipFile(local if local.exists() else ROOT / "lempa-stanford.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(STANFORD.iterdir()):
            if f.is_file():
                z.write(f, f.name)


if __name__ == "__main__":
    main()

"""Multi-site forecasts along the Lempa mainstem and data export for the React app.

For 7 reaches (GEOGloWS v2 daily simulated discharge) it forecasts log q at h = 1..7 days with:
  persistence : q(t+h) = q(t)
  ridge       : linear model on the local flow + rain features
  gbm_local   : gradient boosting on the local flow + rain features
  gbm_up      : gbm_local + flow at every station upstream (the spatial extension)
Time split (no leakage): train origins <= 2010-12-24, calibrate intervals on 2011-2015, test on 2016+.
All models only use information available on the origin day (no future rain).

Run from the repo root:  python scripts/27_multisite_app_data.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
MS = ROOT / "data" / "external" / "mainstem"
OUT = ROOT / "app" / "public" / "data"
H = range(1, 8)
TRAIN_END = pd.Timestamp("2010-12-24")
CAL_START, CAL_END = pd.Timestamp("2011-01-01"), pd.Timestamp("2015-12-24")
TEST_START = pd.Timestamp("2016-01-01")
MODELS = ["persistence", "ridge", "gbm_local", "gbm_up"]
NAMES = {
    "citala": ("Citalá reach", "Headwaters, near the Honduras border"),
    "metapan": ("Metapán reach", "Upper basin, north-west"),
    "santaana": ("Santa Ana reach", "Below the Lake Güija outflow"),
    "nuevaconcepcion": ("Upper Cerrón Grande", "Where the river approaches the reservoir"),
    "cerrongrande": ("Cerrón Grande reach", "Central basin, reservoir area"),
    "oriente": ("Eastern reach", "After the eastern tributaries join"),
    "bajolempa": ("Lower Lempa", "Original study point, near the Pacific"),
}


def rain_points():
    e = pd.read_csv(ROOT / "data" / "external" / "extra" / "era5_extra_puntos.csv", parse_dates=["time"])
    return e.pivot_table(index="time", columns="pt", values="precipitation_sum")


def local_features(q, rain, st):
    ly = np.log(q.clip(lower=0.05))
    f = {"lq": ly}
    for k in (1, 2, 3, 5, 7, 14):
        f[f"lq_lag{k}"] = ly.shift(k)
    for k in (1, 3, 7):
        f[f"dq{k}"] = ly - ly.shift(k)
    # basin rain, and rain at the 3 points closest to the station
    dist = {c: np.hypot(*(np.array(c.split(","), float) - (st["lat"], st["lon"]))) for c in rain.columns}
    near = sorted(dist, key=dist.get)[:3]
    for name, r in (("basin", rain.mean(axis=1)), ("near", rain[near].mean(axis=1))):
        r = r.reindex(q.index).fillna(0)
        for k in (1, 3, 7, 14, 30):
            f[f"rain_{name}_{k}d"] = np.log1p(r.rolling(k, min_periods=1).sum())
    doy = q.index.dayofyear.values / 365.25 * 2 * np.pi
    f["doy_sin"] = pd.Series(np.sin(doy), q.index)
    f["doy_cos"] = pd.Series(np.cos(doy), q.index)
    return pd.DataFrame(f)


def upstream_features(Q, upstream_ids):
    f = {}
    for rid in upstream_ids:
        ly = np.log(Q[rid].clip(lower=0.05))
        f[f"up{rid}"] = ly
        f[f"up{rid}_d1"] = ly.diff(1)
        f[f"up{rid}_d3"] = ly.diff(3)
    return pd.DataFrame(f, index=Q.index)


def nse(o, p):
    return float(1 - np.sum((o - p) ** 2) / np.sum((o - o.mean()) ** 2))


def wet(idx):
    return np.asarray((idx.month >= 5) & (idx.month <= 10))


def rnd(a, n=1):
    return [None if not np.isfinite(v) else round(float(v), n) for v in a]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    stations = json.loads((MS / "stations.json").read_text(encoding="utf-8", errors="replace"))
    stations.sort(key=lambda s: s["km"])
    Q = pd.read_csv(MS / "discharge_daily.csv", index_col=0, parse_dates=True).asfreq("D").interpolate(limit=7)
    rain = rain_points()
    meta, results = [], {}

    for i, st in enumerate(stations):
        key, rid = st["key"], str(st["river_id"])
        q = Q[rid]
        ly = np.log(q.clip(lower=0.05))
        Xl = local_features(q, rain, st)
        up_ids = [str(s["river_id"]) for s in stations[:i]]
        Xu = pd.concat([Xl, upstream_features(Q, up_ids)], axis=1) if up_ids else Xl
        idx = q.index
        p95 = float(q[:"2015-12-31"].quantile(0.95))
        res = {m: {} for m in MODELS}
        series, latest = {}, []
        month_err, flood, coverage = {}, {}, {}
        last = idx[-1]

        for h in H:
            target = ly.shift(-h)
            delta = target - ly
            ok = delta.notna()
            tr = ok & (idx <= TRAIN_END)
            cal = ok & (idx >= CAL_START) & (idx <= CAL_END)
            te = ok & (idx >= TEST_START)

            pred = {"persistence": ly.copy()}
            ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
            ridge.fit(Xl[tr].fillna(0), delta[tr])
            pred["ridge"] = ly + ridge.predict(Xl.fillna(0))
            for name, X in (("gbm_local", Xl), ("gbm_up", Xu)):
                if name == "gbm_up" and not up_ids:
                    pred[name] = pred["gbm_local"]
                    continue
                gbm = HistGradientBoostingRegressor(
                    max_iter=250, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=80,
                    l2_regularization=1.0, early_stopping=False, random_state=7)
                gbm.fit(X[tr], delta[tr])
                pred[name] = ly + gbm.predict(X)

            obs = target[te].values
            o = np.exp(obs)
            tdates = idx[te] + pd.Timedelta(days=h)
            for m in MODELS:
                p = pred[m][te].values
                res[m][h] = dict(rmse_log=round(float(np.sqrt(np.mean((obs - p) ** 2))), 4),
                                 nse=round(nse(o, np.exp(p)), 4),
                                 mape=round(float(np.median(np.abs(np.exp(p) - o) / o) * 100), 2))

            # 90 % split-conformal interval for the best model, separate for wet and dry season
            best = pred["gbm_up"]
            err = (target - best)[cal]
            season = wet(idx[cal] + pd.Timedelta(days=h))
            qs = {w: np.quantile(err[season == w], [0.05, 0.95]) for w in (True, False)}
            w_all = wet(idx + pd.Timedelta(days=h))
            lo = best + np.where(w_all, qs[True][0], qs[False][0])
            hi = best + np.where(w_all, qs[True][1], qs[False][1])
            inside = (obs >= lo[te].values) & (obs <= hi[te].values)
            coverage[h] = round(float(inside.mean()), 3)

            # flood days: flow above the station's historical 95th percentile
            truth = o > p95
            flood[h] = {}
            for m in MODELS:
                alarm = np.exp(pred[m][te].values) > p95
                tp = int((truth & alarm).sum())
                fp = int((~truth & alarm).sum())
                fn = int((truth & ~alarm).sum())
                flood[h][m] = dict(tp=tp, fp=fp, fn=fn,
                                   precision=round(tp / (tp + fp), 3) if tp + fp else None,
                                   recall=round(tp / (tp + fn), 3) if tp + fn else None)

            e2 = pd.Series((obs - best[te].values) ** 2, index=tdates)
            month_err[h] = rnd(np.sqrt(e2.groupby(e2.index.month).mean()).values, 4)

            if h in (1, 3, 7):
                full = pd.date_range(TEST_START, last)
                for tag, s in (("p", best), ("lo", lo), ("hi", hi)):
                    shifted = pd.Series(np.exp(s[te].values), index=tdates).reindex(full)
                    series[f"{tag}{h}"] = rnd(shifted.values)
            latest.append(dict(date=str((last + pd.Timedelta(days=h)).date()),
                               q=round(float(np.exp(best.iloc[-1])), 1),
                               lo=round(float(np.exp(lo.iloc[-1])), 1),
                               hi=round(float(np.exp(hi.iloc[-1])), 1)))

        full = pd.date_range(TEST_START, last)
        series.update(start=str(TEST_START.date()), q=rnd(q.reindex(full).values))
        (OUT / f"series_{key}.json").write_text(json.dumps(series, separators=(",", ":")))

        monthly = q.groupby(q.index.month)
        annual = q[:"2025-12-31"].groupby(q[:"2025-12-31"].index.year)
        name, desc = NAMES[key]
        # DEM slopes are unreliable near dams and at sea level, so they are kept in a plausible range
        slope = float(np.clip(st["slope_raw"], 0.0003, 0.003))
        meta.append(dict(
            key=key, name=name, desc=desc, riverId=st["river_id"], km=st["km"], lat=st["lat"], lon=st["lon"],
            elevation=st["elevation_m"], slope=round(slope, 5), width=round(float(7.2 * q.mean() ** 0.5), 1),
            mean=round(float(q.mean()), 1), median=round(float(q.median()), 1), p95=round(p95, 1),
            max=round(float(q.max()), 1), maxDate=str(q.idxmax().date()),
            climatology=dict(median=rnd(monthly.median().values), p10=rnd(monthly.quantile(0.1).values),
                             p90=rnd(monthly.quantile(0.9).values)),
            annual=dict(year=[int(v) for v in annual.mean().index], mean=rnd(annual.mean().values),
                        max=rnd(annual.max().values)),
            latest=latest, lastDate=str(last.date()), lastQ=round(float(q.iloc[-1]), 1)))
        results[key] = dict(metrics=res, flood=flood, coverage=coverage, monthError=month_err,
                            nUpstream=len(up_ids), testDays=int((idx >= TEST_START).sum()))
        print(f"{key:16s} h=3 rmse_log " + "  ".join(f"{m}={res[m][3]['rmse_log']:.3f}" for m in MODELS)
              + f"  coverage={coverage[3]:.2f}", flush=True)

    line = json.loads((MS / "river_line.json").read_text())
    (OUT / "stations.json").write_text(json.dumps(meta, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    (OUT / "results.json").write_text(json.dumps(results, separators=(",", ":")))
    (OUT / "river.json").write_text(json.dumps(line, separators=(",", ":")))
    export_study()


def export_study():
    """Headline tables of the original single-site study (results/v2), reused by the app."""
    v2 = ROOT / "results" / "v2"
    read = lambda f: json.loads(pd.read_csv(v2 / f).to_json(orient="records"))
    study = dict(
        modelComparison=read("q3_rmse.csv"),
        returnLevels=read("patrones_A_niveles_retorno.csv"),
        floodMonths=read("patrones_A_por_mes.csv"),
    )
    (OUT / "study.json").write_text(json.dumps(study, separators=(",", ":")))


if __name__ == "__main__":
    main()

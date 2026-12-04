"""Etapa 10: modelos base a h=1..7 desde TODOS los origenes diarios.

Modelos: climatologia, persistencia de anomalia, ARIMA, GRU solo caudal, GRU + lluvia ERA5 (varias semillas),
LightGBM (regresion directa por horizonte) y clasificadores LightGBM de eventos (P90/P95).
Salida: results/v2/preds_base_<fuente>.parquet y results/v2/base_info_<fuente>.json

Uso:  python scripts/10_base_forecasts.py [--source csv|glofas] [--seeds 3]
"""
import argparse
import json
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

import lempa_common as C

warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="csv", choices=list(C.SOURCES))
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()
    t0 = time.time()
    d = C.load_source(args.source)
    thr = C.event_thresholds(d)
    n = len(d)
    dates = d.index
    split = C.split_labels(dates)
    Y, CF = C.targets(d), C.clim_future(d)
    a = d["a"]
    info = dict(source=args.source, n=n, inicio=str(dates[0].date()), fin=str(dates[-1].date()), umbrales_m3s=thr,
                n_origenes={s: int((split == s).sum()) for s in ("base", "meta", "test")})
    print(f"[{args.source}] {info['inicio']} .. {info['fin']}  umbrales={ {k: round(v, 1) for k, v in thr.items()} }", flush=True)

    cols = {"split": split, "a_t": a.values, "y_t": d["y"].values}
    for h in C.HS:
        cols[f"y_h{h}"] = Y[:, h - 1]
        cols[f"clim_h{h}"] = CF[:, h - 1]
    pred = {}

    # ---------------- referencias
    for h in C.HS:
        pred[f"clim_h{h}"] = CF[:, h - 1]
        pred[f"pers_h{h}"] = CF[:, h - 1] + a.values

    # ---------------- ARIMA
    print("ARIMA...", flush=True)
    order, res, tab = C.fit_arima(a[:"2010-12-31"])
    tab.to_csv(C.RES / f"arima_order_search_{args.source}.csv", index=False)
    fa = C.arima_forecast_all(a, order, res)
    info["arima_order"] = list(order)
    info["arima_params"] = {k: float(v) for k, v in zip(res.param_names, res.params)}
    for h in C.HS:
        pred[f"arima_h{h}"] = CF[:, h - 1] + fa[:, h - 1]
    print(f"  orden {order}", flush=True)

    # ---------------- GRU
    print("GRU...", flush=True)
    sd = float(a[:"2010-12-31"].std())
    az = a.values / sd
    lp = np.log1p(d["rain"])
    lp7 = lp.rolling(7, min_periods=1).mean()
    ref = slice(None, "2010-12-31")
    doy = dates.dayofyear.values / 365.25 * 2 * np.pi
    base = pd.DataFrame({"a": az, "sin": np.sin(doy), "cos": np.cos(doy)}, index=dates)
    withp = base.assign(p=(lp - lp[ref].mean()) / lp[ref].std(), p7=(lp7 - lp7[ref].mean()) / lp7[ref].std())
    import torch
    gru_info = {}
    for name, feats in (("gru_q", base), ("gru_qp", withp)):
        outs = []
        for s in range(args.seeds):
            o, m = C.gru_fit_predict(feats, az, dates, seed=100 + s, label=name)
            outs.append(o)
            if s == 0:
                torch.save(m.state_dict(), C.MOD / f"{name}_{args.source}_seed0.pt")
            for h in C.HS:
                pred[f"{name}_s{s}_h{h}"] = CF[:, h - 1] + a.values + sd * o[:, h - 1]
        mean = np.nanmean(np.stack(outs), axis=0)
        for h in C.HS:
            pred[f"{name}_h{h}"] = CF[:, h - 1] + a.values + sd * mean[:, h - 1]
        gru_info[name] = dict(seeds=args.seeds)
    info["gru"] = dict(sd_anomalia=sd, **gru_info)
    withp.to_csv(C.RES / f"gru_features_{args.source}.csv.gz")      # para permutacion en etapa 13

    # ---------------- LightGBM regresion directa + clasificadores de evento
    print("LightGBM...", flush=True)
    f = C.lgb_features(d)
    tr_mask = (dates <= C.GRU_TRAIN_END) & (np.arange(n) >= 60)
    va_mask = (dates > C.GRU_TRAIN_END) & (dates <= C.BASE_END)
    imp = {}
    for h in C.HS:
        X = f.copy()
        X["clim_dh"] = CF[:, h - 1] - d["clim"].values
        ydelta = Y[:, h - 1] - CF[:, h - 1] - a.values            # a_{t+h} - a_t
        ok = ~np.isnan(ydelta)
        ti, vi = np.where(tr_mask & ok)[0], np.where(va_mask & ok)[0]
        m = lgb.LGBMRegressor(n_estimators=1500, learning_rate=0.03, num_leaves=31, min_child_samples=50,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                              objective="regression", random_state=7, verbose=-1, n_jobs=8)
        m.fit(X.iloc[ti], ydelta[ti], eval_set=[(X.iloc[vi], ydelta[vi])],
              callbacks=[lgb.early_stopping(60, verbose=False)])
        pred[f"lgbm_h{h}"] = CF[:, h - 1] + a.values + m.predict(X)
        m.booster_.save_model(str(C.MOD / f"lgbm_reg_{args.source}_h{h}.txt"))
        imp[f"reg_h{h}"] = dict(n_arboles=int(m.best_iteration_ or m.n_estimators))
        for qn, thv in thr.items():
            lab = (Y[:, h - 1] > np.log(thv)).astype(float)
            lab[~ok] = np.nan
            c = lgb.LGBMClassifier(n_estimators=1500, learning_rate=0.03, num_leaves=15, min_child_samples=40,
                                   subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=2.0,
                                   random_state=7, verbose=-1, n_jobs=8)
            c.fit(X.iloc[ti], lab[ti], eval_set=[(X.iloc[vi], lab[vi])], eval_metric="binary_logloss",
                  callbacks=[lgb.early_stopping(60, verbose=False)])
            cols[f"clf_{qn}_h{h}"] = c.predict_proba(X)[:, 1]
            c.booster_.save_model(str(C.MOD / f"lgbm_clf_{qn}_{args.source}_h{h}.txt"))
            imp[f"clf_{qn}_h{h}"] = dict(n_arboles=int(c.best_iteration_ or c.n_estimators),
                                        positivos_train=int(lab[ti].sum()), positivos_val=int(lab[vi].sum()))
        print(f"  h={h} listo", flush=True)
    info["lgbm"] = imp

    out = pd.DataFrame({**cols, **pred}, index=dates)
    out.index.name = "origen"
    out = out[out["split"] != "gap"]
    out.to_parquet(C.RES / f"preds_base_{args.source}.parquet")
    (C.RES / f"base_info_{args.source}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"OK {len(out)} filas, {out.shape[1]} columnas, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

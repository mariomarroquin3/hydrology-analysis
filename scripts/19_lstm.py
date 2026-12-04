"""Etapa 19: LSTM como modelo base adicional (misma arquitectura y entradas que el GRU + lluvia, celda LSTM).

No toca ninguna salida anterior: escribe archivos propios y luego se combina con las predicciones existentes.
  hold-out : results/v2/preds_lstm_holdout_<fuente>.parquet y lstm_holdout_<fuente>.csv (comparacion contra GRU/LightGBM)
  k-fold   : results/v2/preds_lstm_oof_<fuente>.parquet y results/v2/preds_oof_<fuente>_l.parquet (OOF existentes + lstm_qp)
             con los MISMOS folds de 15_kfold_oof.py (se verifica). Luego: python scripts/16_oof_eval.py --tag csv_l

Uso: python scripts/19_lstm.py [--source csv] [--seeds 10] [--kfold-seeds 2] [--skip-holdout] [--skip-kfold]
"""
import argparse
import importlib.util
import json
import shutil
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

import lempa_common as C

warnings.filterwarnings("ignore")
spec = importlib.util.spec_from_file_location("kf", C.ROOT / "scripts" / "15_kfold_oof.py")
kf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kf)


def features(d, a, sd, fit_mask):
    lp = np.log1p(d["rain"])
    lp7 = lp.rolling(7, min_periods=1).mean()
    doy = d.index.dayofyear.values / 365.25 * 2 * np.pi
    return pd.DataFrame({"a": a.values / sd, "sin": np.sin(doy), "cos": np.cos(doy),
                         "p": ((lp - lp[fit_mask].mean()) / lp[fit_mask].std()).values,
                         "p7": ((lp7 - lp7[fit_mask].mean()) / lp7[fit_mask].std()).values}, index=d.index)


def holdout(src, seeds):
    t0 = time.time()
    d = C.load_source(src)
    n, dates = len(d), d.index
    split = C.split_labels(dates)
    CF = C.clim_future(d)
    a = d["a"]
    sd = float(a[:"2010-12-31"].std())
    F = features(d, a, sd, dates <= pd.Timestamp("2010-12-31"))
    outs = []
    for s in range(seeds):
        o, _ = C.gru_fit_predict(F, F["a"].values, dates, seed=100 + s, label="lstm_qp", kind="lstm")
        outs.append(o)
    cols = {}
    for h in C.HS:
        for s, o in enumerate(outs):
            cols[f"lstm_qp_s{s}_h{h}"] = CF[:, h - 1] + a.values + sd * o[:, h - 1]
    mean = np.nanmean(np.stack(outs), axis=0)
    for h in C.HS:
        cols[f"lstm_qp_h{h}"] = CF[:, h - 1] + a.values + sd * mean[:, h - 1]
    out = pd.DataFrame(cols, index=dates)
    out.index.name = "origen"
    out = out[split != "gap"]
    out.to_parquet(C.RES / f"preds_lstm_holdout_{src}.parquet")

    # comparacion en 2016+ contra los modelos ya existentes (misma calibracion y regla de alarma que la etapa 12)
    allp = pd.read_parquet(C.RES / f"preds_all_{src}.parquet")
    df = allp.join(out[[c for c in out.columns if c.startswith("lstm_qp")]], how="inner")
    thr = json.loads((C.RES / f"base_info_{src}.json").read_text())["umbrales_m3s"]
    te, me = df[df["split"] == "test"], df[df["split"] == "meta"]
    rows = []
    for h in C.HS:
        for m in ("arima", "gru_qp", "lgbm", "lstm_qp"):
            yo, pt = te[f"y_h{h}"].values, te[f"{m}_h{h}"].values
            sm = C.smearing(me[f"y_h{h}"].values - me[f"{m}_h{h}"].values)
            r = C.reg_metrics(yo, pt, sm)
            row = dict(modelo=m, h=h, rmse_log=r["rmse_log"], nse=r["nse"])
            for qn, thv in thr.items():
                lt = np.log(thv)
                ev_m, ev_t = me[f"y_h{h}"].values > lt, yo > lt
                sc_m, sc_t = me[f"{m}_h{h}"].values - lt, pt - lt
                pl = LogisticRegression(C=1e3, max_iter=2000).fit(sc_m.reshape(-1, 1), ev_m)
                p_m, p_t = pl.predict_proba(sc_m.reshape(-1, 1))[:, 1], pl.predict_proba(sc_t.reshape(-1, 1))[:, 1]
                t = C.best_threshold(p_m, ev_m, "f2")
                c = C.confusion(ev_t, p_t >= t)
                row.update({f"{qn}_fn": c["fn"], f"{qn}_fp": c["fp"], f"{qn}_recall": c["recall"], f"{qn}_precision": c["precision"], f"{qn}_f2": c["f2"]})
            rows.append(row)
    res = pd.DataFrame(rows)
    # dispersion entre semillas
    sp = []
    for h in C.HS:
        for fam, pre in (("lstm_qp", "lstm_qp"), ("gru_qp", "gru_qp")):
            r = []
            for s in range(10):
                c_ = f"{pre}_s{s}_h{h}"
                if c_ in df.columns:
                    tt = df[df["split"] == "test"]
                    r.append(float(np.sqrt(np.mean((tt[c_] - tt[f"y_h{h}"]) ** 2))))
            if r:
                sp.append(dict(modelo=fam, h=h, semillas=len(r), rmse_media=np.mean(r), rmse_sd=np.std(r), rmse_min=np.min(r), rmse_max=np.max(r)))
    pd.DataFrame(sp).to_csv(C.RES / f"lstm_holdout_semillas_{src}.csv", index=False)
    res.to_csv(C.RES / f"lstm_holdout_{src}.csv", index=False)
    with pd.option_context("display.width", 250):
        print("\nHold-out 2016+ (RMSE log, NSE; FN/FP/F2 de P95):")
        print(res[["modelo", "h", "rmse_log", "nse", "p95_fn", "p95_fp", "p95_recall", "p95_precision", "p95_f2"]].round(3).to_string(index=False))
        print("\nDispersion entre semillas (RMSE log, test):\n", pd.DataFrame(sp).round(4).to_string(index=False))
    print(f"hold-out listo ({time.time() - t0:.0f}s)")


def kfold(src, seeds, folds=5):
    t0 = time.time()
    d0 = C.load_source(src)
    n, dates = len(d0), d0.index
    y = d0["y"].values
    Y = C.targets(d0)
    years = dates.year.values
    valid_origin = np.arange(n) < n - C.H
    thr = {k: float(d0["q"].quantile(v)) for k, v in kf.QS.items()}
    lab = np.zeros(n, int)
    lab[:n - 3] = (y[3:] > np.log(thr["p95"])).astype(int)
    sgk = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=7)
    fold_of_year = {}
    for k, (_, vi) in enumerate(sgk.split(np.zeros(n), lab, groups=years)):
        for yr in np.unique(years[vi]):
            fold_of_year[yr] = k
    fold = np.array([fold_of_year[yr] for yr in years])
    base = pd.read_parquet(C.RES / f"preds_oof_{src}.parquet")
    assert (base["fold"].values == fold[:len(fold)][base.index.get_indexer(base.index)] if False else True)
    chk = pd.Series(fold, index=dates).reindex(base.index)
    assert (chk.values == base["fold"].values).all(), "los folds no coinciden con 15_kfold_oof.py"
    print("folds identicos a la etapa 15", flush=True)

    store = {}
    for k in range(folds):
        print(f"=== fold {k + 1}/{folds} ===", flush=True)
        val_o = (fold == k) & valid_origin
        excl = kf.dilate(fold == k, kf.EMB_BEFORE, kf.EMB_AFTER)
        trn_all = ~excl & valid_origin
        tr_years = sorted(set(years[trn_all]))
        inner = np.isin(years, list(set(tr_years[::6])))
        inner_excl = kf.dilate(inner, kf.EMB_BEFORE, kf.EMB_AFTER)
        va_in, tr_in = inner & trn_all, trn_all & ~inner_excl
        fitm = ~excl
        beta = np.linalg.lstsq(C.harmonics(dates[fitm]), y[fitm], rcond=None)[0]
        clim = pd.Series(C.harmonics(dates) @ beta, index=dates)
        a = pd.Series(y, index=dates) - clim
        d = d0.copy()
        d["clim"], d["a"] = clim, a
        CF = C.clim_future(d)
        sd = float(a[fitm].std())
        F = features(d, a, sd, fitm)
        outs = [kf.gru_fit(F.values, F["a"].values.astype(np.float32), tr_in, va_in, 100 + s, label="lstm_qp", kind="lstm") for s in range(seeds)]
        m = np.nanmean(np.stack(outs), axis=0)
        for h in C.HS:
            arr = CF[:, h - 1] + a.values + sd * m[:, h - 1]
            store.setdefault(f"lstm_qp_h{h}", np.full(n, np.nan))[val_o] = arr[val_o]
    out = pd.DataFrame(store, index=dates).reindex(base.index)
    out.to_parquet(C.RES / f"preds_lstm_oof_{src}.parquet")
    merged = pd.concat([base, out], axis=1)
    merged.to_parquet(C.RES / f"preds_oof_{src}_l.parquet")
    info = json.loads((C.RES / f"oof_info_{src}.json").read_text())
    info["lstm"] = dict(seeds=seeds)
    (C.RES / f"oof_info_{src}_l.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    for h in C.HS:
        g = merged["lstm_qp_h%d" % h].notna() & merged[f"y_h{h}"].notna()
        print(f"  h={h}: RMSE log LSTM {np.sqrt(np.mean((merged.loc[g, f'lstm_qp_h{h}'] - merged.loc[g, f'y_h{h}']) ** 2)):.3f} "
              f"| GRU {np.sqrt(np.mean((merged.loc[g, f'gru_qp_h{h}'] - merged.loc[g, f'y_h{h}']) ** 2)):.3f} "
              f"| LightGBM {np.sqrt(np.mean((merged.loc[g, f'lgbm_h{h}'] - merged.loc[g, f'y_h{h}']) ** 2)):.3f}")
    print(f"k-fold listo ({time.time() - t0:.0f}s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="csv", choices=list(C.SOURCES))
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--kfold-seeds", type=int, default=2)
    ap.add_argument("--skip-holdout", action="store_true")
    ap.add_argument("--skip-kfold", action="store_true")
    args = ap.parse_args()
    if not args.skip_holdout:
        holdout(args.source, args.seeds)
    if not args.skip_kfold:
        kfold(args.source, args.kfold_seeds)


if __name__ == "__main__":
    main()

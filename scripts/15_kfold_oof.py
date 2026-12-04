"""Etapa 15: validacion cruzada AGRUPADA y ESTRATIFICADA (StratifiedGroupKFold) con predicciones fuera de fold (OOF).

Por que no un StratifiedKFold normal: en una serie diaria el dia t+1 caeria en entrenamiento y el t en validacion, lo que
infla las metricas. Aqui los grupos son ANIOS COMPLETOS (un anio entero es validacion o entrenamiento), se estratifica por
la presencia de evento P95 a 3 dias, y se aplica un embargo: se quitan del entrenamiento los 7 dias anteriores a un anio de
validacion (el target cruzaria la frontera) y los 30 dias posteriores (la ventana de entrada del GRU los tocaria).

Que NO es: una simulacion operativa. Los folds incluyen anios futuros en el entrenamiento; sirve para estimar el
desempenio sobre TODOS los anios (86) y para obtener predicciones honestas en todo el registro (stacking, umbrales, patrones).

Cada fold reajusta: clima estacional, ARIMA (orden fijo 3,1,2 del v2), GRU (semillas), LightGBM regresion y clasificadores
(P90/P95/P99). Con --extra se agregan variables nuevas (lluvia de toda la cuenca, humedad del suelo, caudal de tramos aguas arriba).

Uso: python scripts/15_kfold_oof.py [--source csv] [--folds 5] [--seeds 2] [--extra]
Salida: results/v2/preds_oof_<fuente>[_x].parquet y results/v2/oof_info_<fuente>[_x].json
"""
import argparse
import json
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

import lempa_common as C

warnings.filterwarnings("ignore")
QS = {"p90": 0.90, "p95": 0.95, "p99": 0.99}
EMB_BEFORE, EMB_AFTER = C.H, 30


def dilate(mask, before, after):
    """True en los dias de 'mask' y en 'before' dias previos / 'after' dias posteriores."""
    m = mask.astype(int)
    c = np.cumsum(np.r_[0, m])
    n = len(m)
    lo = np.clip(np.arange(n) - after, 0, n)       # ventana [i-after, i+before]
    hi = np.clip(np.arange(n) + before + 1, 0, n)
    return (c[hi] - c[lo]) > 0


def gru_fit(F, A, tr_org, va_org, seed, win=30, epochs=60, patience=7, label="", kind="gru"):
    import torch
    import torch.nn as nn
    dev = C.get_device()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(A)
    org = np.arange(win - 1, n)
    Y = np.full((len(org), C.H), np.nan, dtype=np.float32)
    for h in range(1, C.H + 1):
        ok = org + h < n
        Y[ok, h - 1] = A[org[ok] + h] - A[org[ok]]
    good = ~np.isnan(Y).any(axis=1)
    tr = np.where(good & tr_org[org])[0]
    va = np.where(good & va_org[org])[0]
    Ft = torch.from_numpy(F.astype(np.float32)).to(dev)
    Wt = Ft.unfold(0, win, 1).permute(0, 2, 1)
    Yt = torch.from_numpy(Y).to(dev)
    vat = torch.from_numpy(va).to(dev)
    Xv, Yv = Wt[vat], Yt[vat]
    model = C.make_gru(F.shape[1], kind=kind).to(dev)
    opt = torch.optim.Adam(model.parameters(), 2e-3)
    best, bad, state = 1e9, 0, None
    for ep in range(epochs):
        model.train()
        rng.shuffle(tr)
        for b in range(0, len(tr), 256):
            ii = torch.from_numpy(tr[b:b + 256]).to(dev)
            opt.zero_grad()
            loss = nn.functional.smooth_l1_loss(model(Wt[ii]), Yt[ii], beta=0.5)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = nn.functional.smooth_l1_loss(model(Xv), Yv, beta=0.5).item()
        if vl < best - 1e-5:
            best, bad, state = vl, 0, {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(state)
    model.eval()
    out = np.full((n, C.H), np.nan)
    with torch.no_grad():
        for b in range(0, len(org), 4096):
            out[org[b:b + 4096]] = model(Wt[b:b + 4096]).cpu().numpy()
    print(f"      {label} semilla {seed}: epocas={ep + 1} val_loss={best:.4f}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="csv", choices=list(C.SOURCES))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--extra", action="store_true", help="agrega variables de lempa_extra.build_extra")
    args = ap.parse_args()
    tag = args.source + ("_x" if args.extra else "")
    t0 = time.time()
    d0 = C.load_source(args.source)
    n = len(d0)
    dates = d0.index
    y = d0["y"].values
    Y = C.targets(d0)
    years = dates.year.values
    valid_origin = np.arange(n) < n - C.H
    thr = {k: float(d0["q"].quantile(v)) for k, v in QS.items()}       # definicion fija con todo el registro
    extra = None
    if args.extra:
        import lempa_extra
        extra = lempa_extra.build_extra(d0)
        print(f"variables extra: {extra.shape[1]}", flush=True)

    # --- folds: grupos = anios, estratificacion por evento P95 a 3 dias
    lab = np.zeros(n, int)
    lab[:n - 3] = (y[3:] > np.log(thr["p95"])).astype(int)
    sgk = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=7)
    fold_of_year = {}
    for k, (_, vi) in enumerate(sgk.split(np.zeros(n), lab, groups=years)):
        for yr in np.unique(years[vi]):
            fold_of_year[yr] = k
    fold = np.array([fold_of_year[yr] for yr in years])
    fold_info = {k: dict(anios=[int(a) for a in sorted(set(years[fold == k]))],
                         dias_p95_h3=int(lab[fold == k].sum()), dias=int((fold == k).sum())) for k in range(args.folds)}
    print("folds:", {k: (v["dias"], v["dias_p95_h3"]) for k, v in fold_info.items()}, flush=True)

    out_cols = {f: np.full(n, np.nan) for f in []}
    store = {}

    def put(name, arr, idx):
        if name not in store:
            store[name] = np.full(n, np.nan)
        store[name][idx] = arr[idx]

    for k in range(args.folds):
        print(f"\n=== fold {k + 1}/{args.folds}: {len(fold_info[k]['anios'])} anios de validacion ===", flush=True)
        val_o = (fold == k) & valid_origin
        excl = dilate(fold == k, EMB_BEFORE, EMB_AFTER)
        trn_all = ~excl & valid_origin
        # sub-validacion interna (early stopping): cada 6o anio de entrenamiento + su embargo
        tr_years = sorted(set(years[trn_all]))
        inner_years = set(tr_years[::6])
        inner = np.isin(years, list(inner_years))
        inner_excl = dilate(inner, EMB_BEFORE, EMB_AFTER)
        va_in = inner & trn_all
        tr_in = trn_all & ~inner_excl

        # clima y anomalia con SOLO datos de entrenamiento del fold
        fitm = ~excl
        beta = np.linalg.lstsq(C.harmonics(dates[fitm]), y[fitm], rcond=None)[0]
        clim = pd.Series(C.harmonics(dates) @ beta, index=dates)
        a = pd.Series(y, index=dates) - clim
        d = d0.copy()
        d["clim"], d["a"] = clim, a
        CF = C.clim_future(d)
        sd = float(a[fitm].std())
        az = a.values / sd

        for h in C.HS:
            put(f"clim_h{h}", CF[:, h - 1], val_o)
            put(f"pers_h{h}", CF[:, h - 1] + a.values, val_o)
        put("a_t", a.values, val_o)

        # ARIMA (orden fijo 3,1,2) ajustado sobre los segmentos de entrenamiento concatenados
        from statsmodels.tsa.arima.model import ARIMA
        res = ARIMA(a.values[fitm], order=(3, 1, 2), trend="n").fit()
        fa = C.arima_forecast_all(a, (3, 1, 2), res)
        for h in C.HS:
            put(f"arima_h{h}", CF[:, h - 1] + fa[:, h - 1], val_o)
        print("    ARIMA ok", flush=True)

        # GRU
        lp = np.log1p(d["rain"])
        lp7 = lp.rolling(7, min_periods=1).mean()
        doy = dates.dayofyear.values / 365.25 * 2 * np.pi
        feats = pd.DataFrame({"a": az, "sin": np.sin(doy), "cos": np.cos(doy),
                              "p": ((lp - lp[fitm].mean()) / lp[fitm].std()).values,
                              "p7": ((lp7 - lp7[fitm].mean()) / lp7[fitm].std()).values}, index=dates)
        variants = {"gru_qp": feats}
        if extra is not None:
            ex = extra.reindex(dates)
            exz = (ex - ex[fitm].mean()) / ex[fitm].std().replace(0, 1)
            variants["gru_x"] = pd.concat([feats, exz.fillna(0.0)], axis=1)
        for name, F in variants.items():
            outs = [gru_fit(F.values, az.astype(np.float32), tr_in, va_in, 100 + s, label=name) for s in range(args.seeds)]
            m = np.nanmean(np.stack(outs), axis=0)
            for h in C.HS:
                put(f"{name}_h{h}", CF[:, h - 1] + a.values + sd * m[:, h - 1], val_o)

        # LightGBM
        f0 = C.lgb_features(d)
        fsets = {"lgbm": f0}
        if extra is not None:
            fsets["lgbm_x"] = pd.concat([f0, extra.reindex(dates)], axis=1)
        for name, Fm in fsets.items():
            for h in C.HS:
                X = Fm.copy()
                X["clim_dh"] = CF[:, h - 1] - clim.values
                dy = Y[:, h - 1] - CF[:, h - 1] - a.values
                ok = ~np.isnan(dy)
                ti, vi = np.where(tr_in & ok & (np.arange(n) >= 60))[0], np.where(va_in & ok)[0]
                m = lgb.LGBMRegressor(n_estimators=1500, learning_rate=0.03, num_leaves=31, min_child_samples=50, subsample=0.8,
                                      subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=7, verbose=-1, n_jobs=8)
                m.fit(X.iloc[ti], dy[ti], eval_set=[(X.iloc[vi], dy[vi])], callbacks=[lgb.early_stopping(60, verbose=False)])
                put(f"{name}_h{h}", CF[:, h - 1] + a.values + m.predict(X), val_o)
                for qn, thv in thr.items():
                    lbl = (Y[:, h - 1] > np.log(thv)).astype(float)
                    lbl[~ok] = np.nan
                    if lbl[ti].sum() < 20 or lbl[vi].sum() < 3:
                        continue
                    c = lgb.LGBMClassifier(n_estimators=1500, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8,
                                           subsample_freq=1, colsample_bytree=0.8, reg_lambda=2.0, random_state=7, verbose=-1, n_jobs=8)
                    c.fit(X.iloc[ti], lbl[ti], eval_set=[(X.iloc[vi], lbl[vi])], eval_metric="binary_logloss",
                          callbacks=[lgb.early_stopping(60, verbose=False)])
                    put(f"clf_{name}_{qn}_h{h}", c.predict_proba(X)[:, 1], val_o)
            print(f"    {name} listo", flush=True)
        print(f"  fold {k + 1} listo ({time.time() - t0:.0f}s)", flush=True)

    out = pd.DataFrame(store, index=dates)
    for h in C.HS:
        out[f"y_h{h}"] = Y[:, h - 1]
    out["y_t"], out["fold"], out["anio"] = y, fold, years
    out = out[valid_origin & ~out["a_t"].isna()]
    out.index.name = "origen"
    suffix = "_x" if args.extra else ""
    out.to_parquet(C.RES / f"preds_oof_{args.source}{suffix}.parquet")
    info = dict(source=args.source, extra=args.extra, folds=args.folds, seeds=args.seeds, umbrales_m3s=thr, fold_info=fold_info,
                n_filas=int(len(out)), segundos=round(time.time() - t0))
    (C.RES / f"oof_info_{args.source}{suffix}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"OK {len(out)} filas OOF, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

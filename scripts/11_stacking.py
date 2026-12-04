"""Etapa 11: stacking (regresion y probabilidad de evento) + calibracion de probabilidades.

Todo se ajusta SOLO con el periodo 'meta' (2011-2015); el test (2016+) no se toca.

Regresion (log q a h dias), por horizonte:
  mean_ens   : promedio simple de ARIMA, GRU_q, GRU_qp, LightGBM
  stack_nnls : minimos cuadrados no negativos sobre (pred - clima)           [pesos en results/v2/stack_pesos_*.json]
  stack_seas : igual, pesos distintos para mayo-octubre y noviembre-abril
Eventos (P90, P95), por horizonte:
  prob_<modelo> : Platt (regresion logistica 1D) sobre pred - log(umbral) para cada modelo de regresion;
                  lgbclf = clasificador LightGBM recalibrado; stack_lr = logistica sobre todos los scores.
  arima_gauss   : P(q>umbral) con ARIMA + sigma empirica del residuo (por epoca) en meta
  arima_msg     : (h=1, solo csv) ARIMA + desviacion condicional del MS-GARCH ya ajustado (04_msgarch.py)
"""
import argparse
import json
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.stats import norm, t as student
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import lempa_common as C

warnings.filterwarnings("ignore")
BASE_MODELS = ["arima", "gru_q", "gru_qp", "lgbm"]
EVENT_MODELS = ["pers", "arima", "gru_q", "gru_qp", "lgbm", "mean_ens", "stack_nnls", "stack_seas"]


def logit(p):
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def platt(score_meta, y_meta):
    m = LogisticRegression(C=1e3, max_iter=1000)
    m.fit(score_meta.reshape(-1, 1), y_meta)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="csv", choices=list(C.SOURCES))
    args = ap.parse_args()
    df = pd.read_parquet(C.RES / f"preds_base_{args.source}.parquet")
    info = json.loads((C.RES / f"base_info_{args.source}.json").read_text())
    thr = info["umbrales_m3s"]
    meta = (df["split"] == "meta").values
    wet = df.index.month.isin([5, 6, 7, 8, 9, 10])
    new = {}
    weights = {}

    # ------------------------------------------------ regresion
    for h in C.HS:
        cl = df[f"clim_h{h}"].values
        yy = df[f"y_h{h}"].values
        X = np.column_stack([df[f"{m}_h{h}"].values - cl for m in BASE_MODELS])
        ok = meta & np.isfinite(X).all(axis=1) & np.isfinite(yy)
        w, _ = nnls(X[ok], (yy - cl)[ok])
        weights[f"h{h}"] = dict(zip(BASE_MODELS, map(float, w)))
        new[f"stack_nnls_h{h}"] = cl + X @ w
        new[f"mean_ens_h{h}"] = cl + X.mean(axis=1)
        ws = {}
        pred = np.full(len(df), np.nan)
        for lab, msk in (("humeda", wet), ("seca", ~wet)):
            oks = ok & msk
            wk, _ = nnls(X[oks], (yy - cl)[oks])
            ws[lab] = dict(zip(BASE_MODELS, map(float, wk)))
            pred[msk] = cl[msk] + X[msk] @ wk
        weights[f"h{h}_estacional"] = ws
        new[f"stack_seas_h{h}"] = pred
    (C.RES / f"stack_pesos_{args.source}.json").write_text(json.dumps(weights, indent=2), encoding="utf-8")
    all_ = pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)

    # ------------------------------------------------ eventos
    probs = {}
    diag = {}
    for qn, thv in thr.items():
        lt = np.log(thv)
        for h in C.HS:
            yy = all_[f"y_h{h}"].values
            ev = (yy > lt).astype(int)
            okm = meta & np.isfinite(yy)
            npos = int(ev[okm].sum())
            diag[f"{qn}_h{h}"] = dict(positivos_meta=npos, n_meta=int(okm.sum()))
            scores = {}
            for m in EVENT_MODELS:
                s = all_[f"{m}_h{h}"].values - lt
                scores[m] = s
                ok = okm & np.isfinite(s)
                pm = platt(s[ok], ev[ok])
                p = np.full(len(all_), np.nan)
                g = np.isfinite(s)
                p[g] = pm.predict_proba(s[g].reshape(-1, 1))[:, 1]
                probs[f"prob_{m}_{qn}_h{h}"] = p
            # clasificador LightGBM (probabilidad cruda -> recalibrada)
            craw = all_[f"clf_{qn}_h{h}"].values
            sc = logit(craw)
            ok = okm & np.isfinite(sc)
            pm = platt(sc[ok], ev[ok])
            probs[f"prob_lgbclf_{qn}_h{h}"] = pm.predict_proba(sc.reshape(-1, 1))[:, 1]
            scores["lgbclf"] = sc
            # stacking logistico sobre todos los scores (estandarizados con meta)
            keys = ["arima", "gru_q", "gru_qp", "lgbm", "lgbclf"]
            S = np.column_stack([scores[k] for k in keys])
            ok = okm & np.isfinite(S).all(axis=1)
            sc_ = StandardScaler().fit(S[ok])
            lr = LogisticRegression(C=0.3, max_iter=2000).fit(sc_.transform(S[ok]), ev[ok])
            p = np.full(len(all_), np.nan)
            g = np.isfinite(S).all(axis=1)
            p[g] = lr.predict_proba(sc_.transform(S[g]))[:, 1]
            probs[f"prob_stack_lr_{qn}_h{h}"] = p
            diag[f"{qn}_h{h}"]["stack_lr_coef"] = dict(zip(keys, map(float, lr.coef_[0])))
            # ARIMA + sigma empirica por epoca (referencia probabilistica clasica)
            mu = all_[f"arima_h{h}"].values
            res_m = (yy - mu)
            sig = {w_: float(np.nanstd(res_m[okm & (wet == w_)])) for w_ in (True, False)}
            sg = np.where(wet, sig[True], sig[False])
            probs[f"prob_arima_gauss_{qn}_h{h}"] = 1 - norm.cdf((lt - mu) / sg)
            diag[f"{qn}_h{h}"]["sigma_meta"] = dict(humeda=sig[True], seca=sig[False])
    # ARIMA + MS-GARCH a 1 dia (solo csv: usa la desviacion condicional ya estimada)
    if args.source == "csv":
        msg = pd.read_csv(C.ROOT / "results" / "msgarch_series_CSV_GEOGloWS.csv", index_col=0, parse_dates=True)
        nu = json.loads((C.ROOT / "results" / "msgarch_results.json").read_text())["CSV_GEOGloWS"]["msgarch"]["nu"]
        sd_t = msg["sd_msgarch"].reindex(all_.index + pd.Timedelta(days=1)).values      # sd predictiva del dia t+1
        sc = sd_t * np.sqrt((nu - 2) / nu)
        mu = all_["arima_h1"].values
        for qn, thv in thr.items():
            probs[f"prob_arima_msg_{qn}_h1"] = 1 - student.cdf((np.log(thv) - mu) / sc, nu)
    all_ = pd.concat([all_, pd.DataFrame(probs, index=all_.index)], axis=1)
    all_.to_parquet(C.RES / f"preds_all_{args.source}.parquet")
    (C.RES / f"stack_diag_{args.source}.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")
    print(json.dumps(weights, indent=1))
    print("positivos en meta:", {k: v["positivos_meta"] for k, v in diag.items()})
    print("OK", all_.shape)


if __name__ == "__main__":
    main()

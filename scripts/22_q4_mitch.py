"""Etapa 22 (pregunta 4): ¿como afecta un evento de cola extrema (Huracan Mitch, 1998) a los parametros del modelo predictivo
y como usar el bootstrap para aislar su impacto en las metricas actuales?

Ventana de Mitch: el episodio P95 que contiene el maximo de 1998 (+7 dias antes, +14 despues).
A  Parametros (ARIMA(3,1,2) sobre la anomalia, nu de la t de Student del residuo, curtosis, umbrales P95/P99, nivel de retorno 50 anios):
   - con y sin la ventana de Mitch
   - jackknife por anio (86 reajustes): ¿cuanto se desvian los parametros al quitar 1998 comparado con quitar cualquier otro anio?
   - bootstrap por anios (con y sin Mitch en la MISMA remuestra) para el IC de la diferencia
B  Desempenio: se reentrena SIN la ventana de Mitch (ARIMA y LightGBM, mismos folds de la etapa 15) y se compara contra el entrenamiento
   con Mitch, con un control de ruido (misma configuracion con otra semilla). Regla de alarma simple: pronostico >= umbral (sin calibrar).
C  Metricas actuales (OOF existentes): efecto de quitar la ventana de Mitch (y de cualquier otro anio) en RMSE, AP y F2.
Salida: results/v2/q4_*.csv, figures/v2/71_q4_mitch.png
"""
import json
import time
import warnings

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score
from statsmodels.tsa.arima.model import ARIMA

import lempa_common as C
import lempa_cv as CV

warnings.filterwarnings("ignore")
PNAMES = ["ar1", "ar2", "ar3", "ma1", "ma2", "sigma2"]
NBOOT_A, NBOOT_C = 120, 500


def fit_arr(av, start=None):
    m = ARIMA(av, order=(3, 1, 2), trend="n")
    return m.fit(start_params=start) if start is not None else m.fit()


def stats_of(av, q, start=None):
    r = fit_arr(av, start)
    z = np.asarray(r.resid)[5:]
    z = (z - z.mean()) / z.std()
    nu = stats.t.fit(z, floc=0)[0]
    ann = q.groupby(q.index.year).max()
    gl = ann.mean() - 0.5772 * ann.std() * np.sqrt(6) / np.pi
    gs = ann.std() * np.sqrt(6) / np.pi
    out = dict(zip(PNAMES, map(float, r.params)))
    out.update(nu_t=float(nu), curtosis_resid=float(stats.kurtosis(z)), p95=float(q.quantile(.95)), p99=float(q.quantile(.99)),
               retorno50=float(gl - gs * np.log(-np.log(1 - 1 / 50))))
    return out, r.params


def main():
    t0 = time.time()
    d = C.load_source("csv")
    q, a, y = d["q"], d["a"], d["y"]
    n = len(d)
    dates = d.index
    years = dates.year.values
    # ------------------------------------------------ ventana de Mitch
    q98 = q["1998-10-01":"1998-12-15"]
    pk = q98.idxmax()
    ev = (q > q.quantile(.95)).values
    i = dates.get_loc(pk)
    s = i
    while s > 0 and ev[s - 1]:
        s -= 1
    e = i
    while e < n - 1 and ev[e + 1]:
        e += 1
    w0, w1 = dates[max(0, s - 7)], dates[min(n - 1, e + 14)]
    mitch = np.asarray((dates >= w0) & (dates <= w1))
    print(f"Pico de Mitch en el CSV: {pk.date()} ({q[pk]:.0f} m3/s); episodio P95 {dates[s].date()}..{dates[e].date()}; ventana excluida {w0.date()}..{w1.date()} ({mitch.sum()} dias)", flush=True)
    info = dict(pico=str(pk.date()), pico_m3s=float(q[pk]), ventana=[str(w0.date()), str(w1.date())], dias_ventana=int(mitch.sum()))

    # ------------------------------------------------ A: parametros
    st_all, p_all = stats_of(a.values, q)
    st_no, _ = stats_of(a.values[~mitch], q[~mitch], p_all)
    pa = pd.DataFrame({"con_Mitch": st_all, "sin_Mitch": st_no})
    pa["dif"] = pa.sin_Mitch - pa.con_Mitch
    print("\nA1. Parametros con y sin Mitch:\n", pa.round(4).to_string(), flush=True)

    jk = []
    for yr in np.unique(years):
        keep = years != yr
        s_, _ = stats_of(a.values[keep], q[keep], p_all)
        jk.append(dict(anio=int(yr), **s_))
    jk = pd.DataFrame(jk).set_index("anio")
    infl = jk.sub(pd.Series(st_all), axis=1)
    z = infl.div(infl.std(), axis=1)
    rank = infl.abs().rank(ascending=False)
    jtab = pd.DataFrame({"influencia_quitar_1998": infl.loc[1998], "z_1998": z.loc[1998], "rank_abs_1998_de_86": rank.loc[1998],
                         "anio_mas_influyente": infl.abs().idxmax(), "sd_jackknife": infl.std()})
    jk.to_csv(C.RES / "q4_jackknife_anios.csv")
    jtab.to_csv(C.RES / "q4_jackknife_resumen.csv")
    print("\nA2. Jackknife por anio (influencia de quitar 1998 y rango entre 86 anios):\n", jtab.round(4).to_string(), flush=True)

    rng = np.random.default_rng(41)
    uy = np.unique(years)
    idx_by = {yr: np.where(years == yr)[0] for yr in uy}
    boot_with, boot_diff = [], []
    for b in range(NBOOT_A):
        draw = rng.choice(uy, len(uy))
        if 1998 not in draw:
            continue
        ix = np.concatenate([idx_by[yr] for yr in draw])
        mk = mitch[ix]
        try:
            s1, _ = stats_of(a.values[ix], q.iloc[ix].reset_index(drop=True).set_axis(pd.date_range("2000-01-01", periods=len(ix))), p_all)
            s2, _ = stats_of(a.values[ix][~mk], q.iloc[ix][~mk].reset_index(drop=True).set_axis(pd.date_range("2000-01-01", periods=int((~mk).sum()))), p_all)
        except Exception:
            continue
        boot_with.append(s1)
        boot_diff.append({k: s2[k] - s1[k] for k in s1})
    bw, bd = pd.DataFrame(boot_with), pd.DataFrame(boot_diff)
    btab = pd.DataFrame({"estimacion_con_Mitch": pd.Series(st_all), "se_bootstrap_anios": bw.std(), "dif_sin_menos_con_media": bd.mean(),
                         "dif_ic90_lo": bd.quantile(.05), "dif_ic90_hi": bd.quantile(.95)})
    btab["dif_sobre_se"] = btab.dif_sin_menos_con_media / btab.se_bootstrap_anios
    btab["n_remuestras"] = len(bd)
    btab.to_csv(C.RES / "q4_bootstrap_parametros.csv")
    print("\nA3. Bootstrap por anios (misma remuestra con y sin Mitch):\n", btab.round(4).to_string(), flush=True)

    # ------------------------------------------------ B: desempenio reentrenando sin Mitch
    thr = {k: float(q.quantile(v)) for k, v in CV.QS.items()}
    base = pd.read_parquet(C.RES / "preds_oof_csv.parquet")
    store = {}

    def put(name, arr, idx):
        store.setdefault(name, np.full(n, np.nan))[idx] = arr[idx]

    def lgb_fit(X, dy, ti, vi, seed):
        m = lgb.LGBMRegressor(n_estimators=1500, learning_rate=0.03, num_leaves=31, min_child_samples=50, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, reg_lambda=1.0, random_state=seed, verbose=-1, n_jobs=8)
        m.fit(X.iloc[ti], dy[ti], eval_set=[(X.iloc[vi], dy[vi])], callbacks=[lgb.early_stopping(60, verbose=False)])
        return m

    configs = (("sinMitch", mitch, 7), ("conMitch_s8", None, 8))          # efecto de Mitch y control de ruido (otra semilla)
    for cname, dm, seed in configs:
        for F in CV.iter_folds("csv", drop_mask=dm):
            dd, aa, CF = F["d"], F["a"], F["CF"]
            val_o = F["val_o"]
            res = fit_arr(aa.values[F["fitm"]])
            fa = C.arima_forecast_all(aa, (3, 1, 2), res)
            for h in C.HS:
                put(f"arima_{cname}_h{h}", CF[:, h - 1] + fa[:, h - 1], val_o)
            Xf = C.lgb_features(dd)
            for h in C.HS:
                X = Xf.assign(clim_dh=CF[:, h - 1] - dd["clim"].values)
                dy = F["Y"][:, h - 1] - CF[:, h - 1] - aa.values
                ok = ~np.isnan(dy)
                ti = np.where(F["tr_in"] & ok & (np.arange(n) >= 60))[0]
                vi = np.where(F["va_in"] & ok)[0]
                m = lgb_fit(X, dy, ti, vi, seed)
                put(f"lgbm_{cname}_h{h}", CF[:, h - 1] + aa.values + m.predict(X), val_o)
            print(f"  {cname} fold {F['k'] + 1}/5 ({time.time() - t0:.0f}s)", flush=True)
    pb = pd.DataFrame(store, index=dates).reindex(base.index)
    pb.to_parquet(C.RES / "q4_preds_sin_mitch.parquet")
    df = pd.concat([base, pb], axis=1)
    fold98 = int(base.loc["1998-11-01":"1998-11-30", "fold"].iloc[0])
    use = (df["fold"].values != fold98)               # folds en los que Mitch SI estaba en el entrenamiento
    yrs = df["anio"].values
    uy2 = np.unique(yrs[use])
    ib = {u: np.where((yrs == u) & use)[0] for u in uy2}
    rng = np.random.default_rng(43)
    reps = [np.concatenate([ib[u] for u in rng.choice(uy2, len(uy2))]) for _ in range(NBOOT_C)]

    def metr(pred, yo, ix, h):
        p, o = pred[ix], yo[ix]
        ok = np.isfinite(p) & np.isfinite(o)
        p, o = p[ok], o[ok]
        r = dict(rmse=np.sqrt(np.mean((p - o) ** 2)), rmse_top10=np.sqrt(np.mean((p[o > np.log(thr["p90"])] - o[o > np.log(thr["p90"])]) ** 2)))
        for qn in ("p95", "p99"):
            lt = np.log(thr[qn])
            c = C.confusion(o > lt, p >= lt)
            r.update({f"{qn}_fn": c["fn"], f"{qn}_fp": c["fp"], f"{qn}_f2": c["f2"]})
        return r

    rows = []
    for mdl in ("arima", "lgbm"):
        for h in C.HS:
            yo = df[f"y_h{h}"].values
            A = df[f"{mdl}_h{h}"].values
            B = df[f"{mdl}_sinMitch_h{h}"].values
            Cn = df[f"{mdl}_conMitch_s8_h{h}"].values if f"{mdl}_conMitch_s8_h{h}" in df else None
            allix = np.where(use)[0]
            mA, mB = metr(A, yo, allix, h), metr(B, yo, allix, h)
            row = dict(modelo=mdl, h=h)
            for k in mA:
                bd = []
                for ix in reps:
                    bd.append(metr(B, yo, ix, h)[k] - metr(A, yo, ix, h)[k])
                row[f"{k}_con"] = float(mA[k]); row[f"{k}_dif_sin_menos_con"] = float(mB[k] - mA[k])
                row[f"{k}_ic90_lo"], row[f"{k}_ic90_hi"] = float(np.quantile(bd, .05)), float(np.quantile(bd, .95))
                if Cn is not None:
                    row[f"{k}_ruido_semilla"] = float(metr(Cn, yo, allix, h)[k] - mA[k])
            rows.append(row)
    bt = pd.DataFrame(rows)
    bt.to_csv(C.RES / "q4_reentrenar_sin_mitch.csv", index=False)
    with pd.option_context("display.width", 260, "display.max_columns", 40):
        print("\nB. Reentrenar sin Mitch (folds donde Mitch estaba en el entrenamiento). Dif = sin - con; ruido = otra semilla - con:")
        cols = ["modelo", "h", "rmse_con", "rmse_dif_sin_menos_con", "rmse_ic90_lo", "rmse_ic90_hi", "rmse_ruido_semilla", "p95_f2_con", "p95_f2_dif_sin_menos_con",
                "p95_f2_ic90_lo", "p95_f2_ic90_hi", "p95_f2_ruido_semilla", "p99_fn_dif_sin_menos_con", "p99_fp_dif_sin_menos_con"]
        print(bt[[c for c in cols if c in bt]].round(4).to_string(index=False), flush=True)

    # ------------------------------------------------ C: efecto en las metricas actuales (OOF)
    rowsC = []
    mit_rows = mitch[df.index.get_indexer(df.index)] if False else pd.Series(mitch, index=dates).reindex(df.index).fillna(False).values
    for h in C.HS:
        yo = df[f"y_h{h}"].values
        for mdl in ("lgbm", "gru_qp"):
            P = df[f"{mdl}_h{h}"].values
            ok = np.isfinite(P) & np.isfinite(yo)
            allm = metr(P, yo, np.where(ok)[0], h)
            nom = metr(P, yo, np.where(ok & ~mit_rows)[0], h)
            ap_all = average_precision_score(yo[ok] > np.log(thr["p95"]), P[ok])
            ap_no = average_precision_score(yo[ok & ~mit_rows] > np.log(thr["p95"]), P[ok & ~mit_rows])
            # efecto de quitar cada anio (distribucion) en el F2 P95
            yf = {}
            for u in np.unique(yrs):
                k_ = ok & (yrs != u)
                yf[u] = metr(P, yo, np.where(k_)[0], h)["p95_f2"] - allm["p95_f2"]
            yf = pd.Series(yf)
            rowsC.append(dict(modelo=mdl, h=h, rmse_todo=allm["rmse"], rmse_sin_ventana_mitch=nom["rmse"], ap_p95_todo=ap_all, ap_p95_sin_ventana=ap_no,
                              f2_p95_todo=allm["p95_f2"], f2_p95_sin_ventana=nom["p95_f2"], fn_p95_todo=allm["p95_fn"], fn_p95_sin_ventana=nom["p95_fn"],
                              dif_f2_quitar_1998=float(yf[1998]), sd_dif_f2_quitar_un_anio=float(yf.std()), rank_abs_1998_de_87=int(yf.abs().rank(ascending=False)[1998])))
    ct = pd.DataFrame(rowsC)
    ct.to_csv(C.RES / "q4_metricas_con_sin_mitch.csv", index=False)
    print("\nC. Metricas actuales con/sin la ventana de Mitch:\n", ct.round(4).to_string(index=False), flush=True)

    # figura
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    sel = ["ar1", "ar2", "ar3", "ma1", "ma2"]
    ax[0].bar(range(len(sel)), jtab.loc[sel, "z_1998"].abs(), color="#c0392b"); ax[0].axhline(2, color="grey", ls=":")
    ax[0].set_xticks(range(len(sel))); ax[0].set_xticklabels(sel); ax[0].set_title("Influencia de quitar 1998 (|z| frente a quitar otros anios)", fontsize=10)
    for k_, nm in enumerate(["nu_t", "curtosis_resid", "p99", "retorno50"]):
        ax[1].bar(k_, jtab.loc[nm, "z_1998"], color="#4c78a8")
    ax[1].set_xticks(range(4)); ax[1].set_xticklabels(["nu t", "curtosis\nresiduo", "P99", "retorno\n50 años"]); ax[1].axhline(0, color="k", lw=.6)
    ax[1].set_title("Influencia de 1998 (z con signo)", fontsize=10)
    for k_, nm in enumerate(["ar1", "ma1", "ma2", "nu_t", "retorno50"]):
        lo, hi, mu_ = btab.loc[nm, "dif_ic90_lo"], btab.loc[nm, "dif_ic90_hi"], btab.loc[nm, "dif_sin_menos_con_media"]
        se_ = btab.loc[nm, "se_bootstrap_anios"]
        ax[2].errorbar(k_, mu_ / se_, yerr=[[(mu_ - lo) / se_], [(hi - mu_) / se_]], fmt="o", color="k", capsize=3)
    ax[2].axhline(0, color="grey", lw=.7); ax[2].set_xticks(range(5)); ax[2].set_xticklabels(["ar1", "ma1", "ma2", "nu t", "retorno50"])
    ax[2].set_title("Efecto de Mitch (sin - con) / error estándar bootstrap", fontsize=10)
    for a_ in ax:
        a_.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); C.safe_savefig(fig, C.FIG / "71_q4_mitch.png", dpi=125); plt.close(fig)
    (C.RES / "q4_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"OK {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

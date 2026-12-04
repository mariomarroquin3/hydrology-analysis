"""Etapa 26: ARIMA con lluvia (ARIMAX = regresion con errores ARMA) y comparacion justa con los demas modelos.

Modelo: a_t = c + b1*x1_t + b2*x2_t + b3*x3_t + u_t,  u ~ ARMA(3,2)   (anomalia estandar de log q)
  x1_t = log(1 + lluvia_{t-1})                 lluvia del dia anterior
  x2_t = log(1 + suma de lluvia t-7..t-1)      acumulado 7 dias
  x3_t = log(1 + suma de lluvia t-30..t-1)     acumulado 30 dias
(estandarizadas con datos de entrenamiento del fold). Pronostico desde el origen t a h = 1..7:
  - x_{t+1} usa la lluvia observada hasta t (ya conocida);
  - para dias posteriores la lluvia desconocida se sustituye por su media de entrenamiento (no se usa lluvia futura);
  - el termino ARMA se propaga con los errores de un paso ya observados.
Tambien se ajusta ARMA(3,2) SIN lluvia (mismo orden, d = 0) para aislar el efecto de la lluvia del cambio de orden respecto a ARIMA(3,1,2).
Mismos folds que la etapa 15; diferencias pareadas con bootstrap por anios.
Salida: results/v2/arimax_*.csv, results/v2/preds_arimax_csv.parquet, figures/v2/74_arimax.png
"""
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

import lempa_common as C
import lempa_cv as CV

warnings.filterwarnings("ignore")
ORDER = (3, 0, 2)
NBOOT = 500


def exog_actual(rain, nl):
    """nl rezagos diarios de log(1+lluvia) (t-1..t-nl) + acumulados de 7 y 30 dias (hasta t-1)."""
    lp = np.log1p(rain)
    cols = [lp.shift(j) for j in range(1, nl + 1)]
    cols += [np.log1p(rain.rolling(7).sum().shift(1)), np.log1p(rain.rolling(30).sum().shift(1))]
    return pd.concat(cols, axis=1).values


def exog_future(rain, m, mlp, k, nl):
    """Exogenas del dia t+k vista desde el origen t: lo ya observado se usa; la lluvia futura se sustituye por su media
    (m = media de la lluvia; mlp = media de log(1+lluvia), que NO es log(1+m): la desigualdad de Jensen sesgaria el pronostico)."""
    lp = np.log1p(rain)
    cols = []
    for j in range(1, nl + 1):
        cols.append(lp.shift(j - k).values if j >= k else np.full(len(rain), mlp))
    s7 = rain.rolling(8 - k, min_periods=8 - k).sum().values + (k - 1) * m
    s30 = rain.rolling(31 - k, min_periods=31 - k).sum().values + (k - 1) * m
    cols += [np.log1p(s7), np.log1p(s30)]
    return np.column_stack(cols)


def arma_forecast(u, eps, phi, th):
    n, H = len(u), C.H
    p, q = len(phi), len(th)
    L = max(p, q, 1)
    Up = np.r_[np.zeros(L), u]
    Ep = np.r_[np.zeros(L), eps]
    Uh = np.zeros((n, L + H))
    Eh = np.zeros((n, L + H))
    ar_ = np.arange(n)
    for m_ in range(L):
        Uh[:, m_] = Up[ar_ + 1 + m_]
        Eh[:, m_] = Ep[ar_ + 1 + m_]
    for k in range(1, H + 1):
        col = L - 1 + k
        v = np.zeros(n)
        for j in range(1, p + 1):
            v += phi[j - 1] * Uh[:, col - j]
        for j in range(1, q + 1):
            v += th[j - 1] * Eh[:, col - j]
        Uh[:, col] = v
    return Uh[:, L:L + H]


def forecast_all(av, Xs, Xfut, res, use_exog):
    par = dict(zip(res.param_names, res.params))
    c = par["const"]
    phi = np.array([par[f"ar.L{i}"] for i in range(1, ORDER[0] + 1)])
    th = np.array([par[f"ma.L{i}"] for i in range(1, ORDER[2] + 1)])
    nx = Xs.shape[1]
    beta = np.array([par[f"x{i}"] for i in range(1, nx + 1)]) if use_exog else np.zeros(nx)
    u = av - c - (Xs @ beta if use_exog else 0.0)
    eps = np.asarray(res.apply(av, exog=Xs if use_exog else None, refit=False).resid, dtype=float)
    uh = arma_forecast(u, eps, phi, th)
    out = np.zeros_like(uh)
    for k in range(1, C.H + 1):
        out[:, k - 1] = c + (Xfut[k - 1] @ beta if use_exog else 0.0) + uh[:, k - 1]
    return out, par


def main():
    t0 = time.time()
    d0, thr, fold = CV.make_folds("csv")
    n = len(d0)
    dates = d0.index
    store, betas = {}, []

    def put(name, arr, idx):
        store.setdefault(name, np.full(n, np.nan))[idx] = arr[idx]

    for F in CV.iter_folds("csv"):
        d, a, CF, fitm, val_o = F["d"], F["a"], F["CF"], F["fitm"], F["val_o"]
        rain = d["rain"]
        m = float(rain[fitm].mean())
        mlp = float(np.log1p(rain)[fitm].mean())
        av = a.values
        for name, nl in (("arimax", 1), ("arimax_dl", 10)):
            Xa = exog_actual(rain, nl)
            mu, sg = np.nanmean(Xa[fitm], axis=0), np.nanstd(Xa[fitm], axis=0)
            Xs = np.nan_to_num((Xa - mu) / sg)
            Xfut = [np.nan_to_num((exog_future(rain, m, mlp, k, nl) - mu) / sg) for k in range(1, C.H + 1)]
            res_x = ARIMA(av[fitm], exog=Xs[fitm], order=ORDER, trend="c").fit()
            # validacion del pronostico manual contra statsmodels en un origen de validacion
            i = int(np.where(val_o)[0][len(np.where(val_o)[0]) // 2])
            fx, par = forecast_all(av, Xs, Xfut, res_x, True)
            ref = res_x.apply(av[:i + 1], exog=Xs[:i + 1], refit=False).forecast(C.H, exog=np.vstack([Xfut[k][i] for k in range(C.H)]))
            err = float(np.max(np.abs(np.asarray(ref) - fx[i])))
            assert err < 1e-6, f"ARIMAX manual != statsmodels ({err})"
            for h in C.HS:
                put(f"{name}_h{h}", CF[:, h - 1] + fx[:, h - 1], val_o)
            betas.append(dict(fold=F["k"], modelo=name, **{k: float(v) for k, v in par.items() if k in ("const", "ar.L1", "ar.L2", "ar.L3", "ma.L1", "ma.L2") or k.startswith("x")}))
            if name == "arimax_dl":
                # COTA SUPERIOR (no es un pronostico real): lluvia futura conocida, como si hubiera un pronostico meteorologico perfecto
                Xor = [np.vstack([Xs[k:], np.zeros((k, Xs.shape[1]))]) for k in range(1, C.H + 1)]
                fo, _ = forecast_all(av, Xs, Xor, res_x, True)
                for h in C.HS:
                    put(f"arimax_oraculo_h{h}", CF[:, h - 1] + fo[:, h - 1], val_o)
            if name == "arimax":
                res_0 = ARIMA(av[fitm], order=ORDER, trend="c").fit()
                f0, _ = forecast_all(av, Xs, Xfut, res_0, False)
                for h in C.HS:
                    put(f"arma302_h{h}", CF[:, h - 1] + f0[:, h - 1], val_o)
        print(f"  fold {F['k'] + 1}/5 ({time.time() - t0:.0f}s) maxerr vs statsmodels {err:.1e}", flush=True)
    pd.DataFrame(betas).to_csv(C.RES / "arimax_coeficientes.csv", index=False)
    new = pd.DataFrame(store, index=dates)
    base = pd.read_parquet(C.RES / "preds_oof_csv_l.parquet")
    q3 = pd.read_parquet(C.RES / "preds_q3_csv.parquet")
    new = new.reindex(base.index)
    new.to_parquet(C.RES / "preds_arimax_csv.parquet")
    df = pd.concat([base, q3.reindex(base.index)[[c for c in q3.columns if c not in base.columns]], new], axis=1)

    models = ["arima", "arma302", "arimax", "arimax_dl", "arimax_oraculo", "arx_lin", "gam", "lgbm", "gru_qp", "lstm_qp"]
    names = {"arima": "ARIMA(3,1,2) sin lluvia", "arma302": "ARMA(3,2) sin lluvia", "arimax": "ARIMAX (3 regresores de lluvia)", "arimax_dl": "ARIMAX (12 regresores: 10 rezagos + 7 y 30 d)",
             "arimax_oraculo": "ARIMAX con lluvia futura conocida (cota)", "arx_lin": "Ridge rezagos distribuidos",
             "gam": "Aditivo con splines", "lgbm": "LightGBM", "gru_qp": "GRU + lluvia", "lstm_qp": "LSTM + lluvia"}
    yrs = df["anio"].values
    uy = np.unique(yrs)
    ib = {u: np.where(yrs == u)[0] for u in uy}
    rng = np.random.default_rng(71)
    reps = [np.concatenate([ib[u] for u in rng.choice(uy, len(uy))]) for _ in range(NBOOT)]
    rows, diffs = [], []
    for h in C.HS:
        yo = df[f"y_h{h}"].values
        top = yo > np.log(thr["p90"])
        se = {m_: (df[f"{m_}_h{h}"].values - yo) ** 2 for m_ in models}
        okm = np.isfinite(yo)
        for m_ in models:
            ok = okm & np.isfinite(se[m_])
            r = dict(modelo=m_, h=h, rmse_log=float(np.sqrt(se[m_][ok].mean())), rmse_log_top10=float(np.sqrt(se[m_][ok & top].mean())))
            for qn in ("p95", "p99"):
                lt = np.log(thr[qn])
                c = C.confusion(yo[ok] > lt, df[f"{m_}_h{h}"].values[ok] >= lt)
                r.update({f"{qn}_fn": c["fn"], f"{qn}_fp": c["fp"], f"{qn}_f2": c["f2"]})
            rows.append(r)
        for a_, b_ in (("arimax", "arima"), ("arimax_dl", "arima"), ("arimax_dl", "arma302"), ("arma302", "arima"), ("arimax_dl", "arx_lin"), ("arimax_dl", "gam"), ("arimax_dl", "lgbm"), ("arimax_dl", "gru_qp"), ("gru_qp", "arx_lin")):
            ok = okm & np.isfinite(se[a_]) & np.isfinite(se[b_])
            for lab, msk in (("todos", ok), ("top10", ok & top)):
                dd = [np.sqrt(se[a_][ix][msk[ix]].mean()) - np.sqrt(se[b_][ix][msk[ix]].mean()) for ix in reps if msk[ix].sum() > 20]
                diffs.append(dict(h=h, A=a_, B=b_, subconjunto=lab, dif_rmse_A_menos_B=float(np.sqrt(se[a_][msk].mean()) - np.sqrt(se[b_][msk].mean())),
                                  ic90_lo=float(np.quantile(dd, .05)), ic90_hi=float(np.quantile(dd, .95))))
    res, dif = pd.DataFrame(rows), pd.DataFrame(diffs)
    res.to_csv(C.RES / "arimax_rmse.csv", index=False)
    dif.to_csv(C.RES / "arimax_diferencias.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        bm = pd.DataFrame(betas)
        print("\nCoeficientes (media de 5 folds):\n", bm.groupby("modelo").mean(numeric_only=True).round(3).T.to_string())
        print("\nRMSE log:\n", res.pivot(index="modelo", columns="h", values="rmse_log").loc[models].round(3).to_string())
        print("\nRMSE log (10% dias mas altos):\n", res.pivot(index="modelo", columns="h", values="rmse_log_top10").loc[models].round(3).to_string())
        print("\nP95 regla simple (pronostico >= umbral): FN / FP / F2")
        s = res[res.modelo.isin(models)]
        print(s.assign(v=s.p95_fn.astype(str) + " / " + s.p95_fp.astype(str) + " / " + s.p95_f2.round(3).astype(str)).pivot(index="modelo", columns="h", values="v").loc[models].to_string())
        print("\nDiferencias pareadas (todos):\n", dif[dif.subconjunto == "todos"][["h", "A", "B", "dif_rmse_A_menos_B", "ic90_lo", "ic90_hi"]].round(4).to_string(index=False))

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    for j, h in enumerate(C.HS):
        v = res[res.h == h].set_index("modelo").loc[models]
        ax[j].barh([names[m_] for m_ in models], v.rmse_log, color=["#999", "#bbb", "#e57373", "#c0392b", "#7b2d26", "#4c78a8", "#4c78a8", "#e8a33d", "#1f6f8b", "#1f6f8b"])
        ax[j].set_title(f"RMSE de log q, h={h} d (86 años)", fontsize=10); ax[j].invert_yaxis(); ax[j].spines[["top", "right"]].set_visible(False)
        ax[j].set_xlim(v.rmse_log.min() * 0.9, v.rmse_log.max() * 1.03)
        if j:
            ax[j].set_yticklabels([])
    plt.tight_layout(); C.safe_savefig(fig, C.FIG / "74_arimax.png", dpi=125); plt.close(fig)
    print(f"OK {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

"""Etapa 21 (pregunta 3): ¿tienen las redes recurrentes (GRU/LSTM) una ventaja significativa sobre los modelos de regresion
clasicos para capturar el efecto acumulativo y no lineal de la lluvia en el caudal?

Diseno justo: los clasicos TAMBIEN usan lluvia (ARIMA no la usa y no es comparable):
  arx_lin     regresion ridge con rezagos distribuidos: 8 rezagos de caudal + 30 rezagos diarios de lluvia + estacionalidad (lineal)
  gam         modelo aditivo no lineal: splines cubicos sobre caudal, lluvia acumulada 3/7/30/60 d, tendencia y estacion + ridge
  lgbm        LightGBM con todas las variables (ya en la etapa 15)
  lgbm_noacc  LightGBM SIN acumulados de lluvia (solo lluvia diaria de los ultimos 4 dias): ablacion
Redes: gru_qp / lstm_qp (con lluvia diaria y media de 7 d) y gru_p / lstm_p (SOLO lluvia diaria: ¿aprenden la acumulacion solas?).
Mismos folds que la etapa 15. Comparacion pareada con bootstrap por ANIOS completos (RMSE de log q, global y en el 10% de dias mas altos).
Salida: results/v2/q3_*.csv, figures/v2/70_q3_clasicos_vs_redes.png
"""
import importlib.util
import json
import time
import warnings

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.compose import ColumnTransformer

import lempa_common as C
import lempa_cv as CV

warnings.filterwarnings("ignore")
spec = importlib.util.spec_from_file_location("kf", C.ROOT / "scripts" / "15_kfold_oof.py")
kf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kf)
NBOOT = 500


def arx_features(d):
    a, lp = d["a"], np.log1p(d["rain"])
    f = pd.DataFrame(index=d.index)
    for k in (0, 1, 2, 3, 5, 7, 14, 30):
        f[f"a_l{k}"] = a.shift(k)
    for k in range(30):
        f[f"p_l{k}"] = lp.shift(k)
    doy = d.index.dayofyear.values / 365.25 * 2 * np.pi
    f["sin"], f["cos"] = np.sin(doy), np.cos(doy)
    return f


def gam_features(d):
    f0 = C.lgb_features(d)
    return f0[["a0", "da1", "da3", "rain_s3", "rain_s7", "rain_s14", "rain_s30", "rain_s60", "rain_l0", "doy_sin", "doy_cos"]].copy()


def main():
    t0 = time.time()
    d0, thr, fold = CV.make_folds("csv")
    n = len(d0)
    dates = d0.index
    store = {}

    def put(name, arr, idx):
        store.setdefault(name, np.full(n, np.nan))[idx] = arr[idx]

    for F in CV.iter_folds("csv"):
        k, d, a, CF, sd = F["k"], F["d"], F["a"], F["CF"], F["sd"]
        val_o, tr = F["val_o"], F["trn_all"] & (np.arange(n) >= 60)
        print(f"=== fold {k + 1}/5 ===", flush=True)
        Xa, Xg, Xl = arx_features(d), gam_features(d), C.lgb_features(d)
        Xl_na = Xl[[c for c in Xl.columns if not (c.startswith("rain_s") or c == "rain_max7")]]
        for h in C.HS:
            dy = F["Y"][:, h - 1] - CF[:, h - 1] - a.values
            ok = ~np.isnan(dy)
            ti = np.where(tr & ok)[0]
            cl_dh = (CF[:, h - 1] - d["clim"].values)
            base = CF[:, h - 1] + a.values
            # ridge distribuido
            Xh = Xa.assign(clim_dh=cl_dh).values
            good = np.isfinite(Xh).all(axis=1)
            tig = ti[good[ti]]
            m = make_pipeline(StandardScaler(), RidgeCV(alphas=(1, 10, 100, 1000))).fit(Xh[tig], dy[tig])
            p = np.full(n, np.nan); p[good] = m.predict(Xh[good])
            put(f"arx_lin_h{h}", base + p, val_o)
            # modelo aditivo con splines
            Xgh = Xg.assign(clim_dh=cl_dh)
            good = np.isfinite(Xgh.values).all(axis=1)
            tig = ti[good[ti]]
            ct = ColumnTransformer([("s", SplineTransformer(n_knots=6, degree=3, extrapolation="constant"), list(Xgh.columns))])
            m = make_pipeline(ct, StandardScaler(), RidgeCV(alphas=(1, 10, 100, 1000))).fit(Xgh.iloc[tig], dy[tig])
            p = np.full(n, np.nan); p[good] = m.predict(Xgh[good])
            put(f"gam_h{h}", base + p, val_o)
            # LightGBM sin acumulados de lluvia
            Xn = Xl_na.assign(clim_dh=cl_dh)
            vi = np.where(F["va_in"] & ok)[0]
            ti2 = np.where(F["tr_in"] & ok & (np.arange(n) >= 60))[0]
            mm = lgb.LGBMRegressor(n_estimators=1500, learning_rate=0.03, num_leaves=31, min_child_samples=50, subsample=0.8, subsample_freq=1,
                                   colsample_bytree=0.8, reg_lambda=1.0, random_state=7, verbose=-1, n_jobs=8)
            mm.fit(Xn.iloc[ti2], dy[ti2], eval_set=[(Xn.iloc[vi], dy[vi])], callbacks=[lgb.early_stopping(60, verbose=False)])
            put(f"lgbm_noacc_h{h}", base + mm.predict(Xn), val_o)
        # redes con solo lluvia diaria (sin la media de 7 dias)
        lp = np.log1p(d["rain"])
        fitm = F["fitm"]
        doy = dates.dayofyear.values / 365.25 * 2 * np.pi
        feats = pd.DataFrame({"a": a.values / sd, "sin": np.sin(doy), "cos": np.cos(doy),
                              "p": ((lp - lp[fitm].mean()) / lp[fitm].std()).values}, index=dates)
        for kind, nm in (("gru", "gru_p"), ("lstm", "lstm_p")):
            outs = [kf.gru_fit(feats.values, (a.values / sd).astype(np.float32), F["tr_in"], F["va_in"], 100 + s, label=nm, kind=kind) for s in range(2)]
            mean = np.nanmean(np.stack(outs), axis=0)
            for h in C.HS:
                put(f"{nm}_h{h}", CF[:, h - 1] + a.values + sd * mean[:, h - 1], val_o)
        print(f"  fold listo ({time.time() - t0:.0f}s)", flush=True)

    new = pd.DataFrame(store, index=dates)
    base = pd.read_parquet(C.RES / "preds_oof_csv_l.parquet")
    new = new.reindex(base.index)
    new.to_parquet(C.RES / "preds_q3_csv.parquet")
    df = pd.concat([base, new], axis=1)

    # ------------------------------------------------ evaluacion
    models = ["arima", "arx_lin", "gam", "lgbm_noacc", "lgbm", "gru_p", "lstm_p", "gru_qp", "lstm_qp"]
    names = {"arima": "ARIMA (sin lluvia)", "arx_lin": "Ridge rezagos distribuidos (lineal)", "gam": "Aditivo con splines (no lineal)",
             "lgbm_noacc": "LightGBM sin acumulados", "lgbm": "LightGBM completo", "gru_p": "GRU solo lluvia diaria",
             "lstm_p": "LSTM solo lluvia diaria", "gru_qp": "GRU + lluvia 7 d", "lstm_qp": "LSTM + lluvia 7 d"}
    yrs = df["anio"].values
    uy = np.unique(yrs)
    idx_by = {y_: np.where(yrs == y_)[0] for y_ in uy}
    rng = np.random.default_rng(31)
    reps = [np.concatenate([idx_by[y_] for y_ in rng.choice(uy, len(uy))]) for _ in range(NBOOT)]
    rows, diffs = [], []
    for h in C.HS:
        yo = df[f"y_h{h}"].values
        top = yo > np.log(thr["p90"])
        se = {m: (df[f"{m}_h{h}"].values - yo) ** 2 for m in models}
        okm = np.isfinite(yo)
        for m in models:
            ok = okm & np.isfinite(se[m])
            rows.append(dict(modelo=m, h=h, rmse_log=float(np.sqrt(se[m][ok].mean())), rmse_log_top10=float(np.sqrt(se[m][ok & top].mean())),
                             sesgo_top10=float(np.mean(df[f"{m}_h{h}"].values[ok & top] - yo[ok & top]))))
        pairs = [("gru_qp", c) for c in ("arx_lin", "gam", "lgbm_noacc", "lgbm", "arima")] + [("lstm_qp", c) for c in ("arx_lin", "gam", "lgbm", "arima")] + \
                [("gru_p", "gru_qp"), ("lstm_p", "lstm_qp"), ("gru_p", "gam"), ("lgbm_noacc", "lgbm"), ("gam", "arx_lin")]
        for a_, b_ in pairs:
            ok = okm & np.isfinite(se[a_]) & np.isfinite(se[b_])
            for lab, msk in (("todos", ok), ("top10", ok & top)):
                dd = []
                for ix in reps:
                    mm = msk[ix]
                    if mm.sum() < 20:
                        continue
                    dd.append(np.sqrt(se[a_][ix][mm].mean()) - np.sqrt(se[b_][ix][mm].mean()))
                diffs.append(dict(h=h, A=a_, B=b_, subconjunto=lab, dif_rmse_A_menos_B=float(np.sqrt(se[a_][msk].mean()) - np.sqrt(se[b_][msk].mean())),
                                  ic90_lo=float(np.quantile(dd, .05)), ic90_hi=float(np.quantile(dd, .95))))
    res = pd.DataFrame(rows)
    dif = pd.DataFrame(diffs)
    res.to_csv(C.RES / "q3_rmse.csv", index=False)
    dif.to_csv(C.RES / "q3_diferencias_pareadas.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        piv = res.pivot(index="modelo", columns="h", values="rmse_log").loc[models]
        pt = res.pivot(index="modelo", columns="h", values="rmse_log_top10").loc[models]
        print("\nRMSE log (86 anios):\n", piv.round(3).to_string())
        print("\nRMSE log en el 10% de dias mas altos:\n", pt.round(3).to_string())
        print("\nDiferencias pareadas (A - B; negativo = A mejor), IC 90% bootstrap por anios:")
        print(dif[dif.subconjunto == "todos"][["h", "A", "B", "dif_rmse_A_menos_B", "ic90_lo", "ic90_hi"]].round(4).to_string(index=False))
        print("\nTop 10%:\n", dif[dif.subconjunto == "top10"][["h", "A", "B", "dif_rmse_A_menos_B", "ic90_lo", "ic90_hi"]].round(4).to_string(index=False))

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.8), sharey=False)
    for j, h in enumerate(C.HS):
        v = res[res.h == h].set_index("modelo").loc[models]
        ax[j].barh([names[m] for m in models], v.rmse_log, color=["#999", "#4c78a8", "#4c78a8", "#e8a33d", "#e8a33d", "#c0392b", "#c0392b", "#c0392b", "#c0392b"])
        ax[j].set_title(f"RMSE de log q, h={h} d (86 años)", fontsize=10); ax[j].invert_yaxis(); ax[j].spines[["top", "right"]].set_visible(False)
        ax[j].set_xlim(v.rmse_log.min() * 0.9, v.rmse_log.max() * 1.03)
        if j > 0:
            ax[j].set_yticklabels([])
    plt.tight_layout(); C.safe_savefig(fig, C.FIG / "70_q3_clasicos_vs_redes.png", dpi=125); plt.close(fig)
    print(f"OK {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

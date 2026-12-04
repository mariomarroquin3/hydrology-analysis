"""Etapa 25: ¿que variable adicional aporta? Ablacion de los grupos de variables extra con LightGBM (mismos folds de la etapa 15).

Grupos: lluvia de toda la cuenca (11 puntos), temperatura/ET0, tramos aguas arriba (8, de los cuales solo 1 es grande), el tramo grande solo (710253518).
Ojo con la lectura: los tramos aguas arriba son salidas del MISMO modelo hidrologico (GEOGloWS, forzado con ERA5) que el caudal objetivo; en
una operacion real equivalen a estaciones aguas arriba, aqui son simuladas.
Salida: results/v2/ablacion_extra_csv.csv
"""
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

import lempa_common as C
import lempa_cv as CV
import lempa_extra

warnings.filterwarnings("ignore")


def main():
    t0 = time.time()
    d0, thr, fold = CV.make_folds("csv")
    n = len(d0)
    X = lempa_extra.build_extra(d0)
    grp = {"lluvia": [c for c in X.columns if c.startswith("x_rain")], "temp_et0": [c for c in X.columns if c.startswith(("x_temp", "x_et0"))],
           "aguas_arriba": [c for c in X.columns if c.startswith("x_up")], "tramo_grande": [c for c in X.columns if c.startswith("x_up710253518")]}
    variants = {"base": [], "+lluvia cuenca": grp["lluvia"], "+temperatura/ET0": grp["temp_et0"], "+tramo grande (710253518)": grp["tramo_grande"],
                "+todos los tramos": grp["aguas_arriba"], "+lluvia +tramos": grp["lluvia"] + grp["aguas_arriba"], "+todo": list(X.columns)}
    store = {v: {h: np.full(n, np.nan) for h in C.HS} for v in variants}
    for F in CV.iter_folds("csv"):
        d, a, CF = F["d"], F["a"], F["CF"]
        f0 = C.lgb_features(d)
        for h in C.HS:
            dy = F["Y"][:, h - 1] - CF[:, h - 1] - a.values
            ok = ~np.isnan(dy)
            ti = np.where(F["tr_in"] & ok & (np.arange(n) >= 60))[0]
            vi = np.where(F["va_in"] & ok)[0]
            for vn, cols in variants.items():
                Xv = pd.concat([f0, X[cols]], axis=1) if cols else f0
                Xv = Xv.assign(clim_dh=CF[:, h - 1] - d["clim"].values)
                m = lgb.LGBMRegressor(n_estimators=1500, learning_rate=0.03, num_leaves=31, min_child_samples=50, subsample=0.8, subsample_freq=1,
                                      colsample_bytree=0.8, reg_lambda=1.0, random_state=7, verbose=-1, n_jobs=8)
                m.fit(Xv.iloc[ti], dy[ti], eval_set=[(Xv.iloc[vi], dy[vi])], callbacks=[lgb.early_stopping(60, verbose=False)])
                p = CF[:, h - 1] + a.values + m.predict(Xv)
                store[vn][h][F["val_o"]] = p[F["val_o"]]
        print(f"  fold {F['k'] + 1}/5 ({time.time() - t0:.0f}s)", flush=True)
    rows = []
    for vn in variants:
        for h in C.HS:
            yo = C.targets(d0)[:, h - 1]
            ok = np.isfinite(store[vn][h]) & np.isfinite(yo)
            top = ok & (yo > np.log(thr["p90"]))
            r = dict(variante=vn, h=h, rmse_log=float(np.sqrt(np.mean((store[vn][h][ok] - yo[ok]) ** 2))),
                     rmse_log_top10=float(np.sqrt(np.mean((store[vn][h][top] - yo[top]) ** 2))))
            for qn in ("p95", "p99"):
                lt = np.log(thr[qn])
                c = C.confusion(yo[ok] > lt, store[vn][h][ok] >= lt)
                r.update({f"{qn}_fn": c["fn"], f"{qn}_fp": c["fp"], f"{qn}_f2": c["f2"]})
            rows.append(r)
    res = pd.DataFrame(rows)
    res.to_csv(C.RES / "ablacion_extra_csv.csv", index=False)
    with pd.option_context("display.width", 250):
        for h in C.HS:
            print(f"\nh={h}:\n", res[res.h == h][["variante", "rmse_log", "rmse_log_top10", "p95_fn", "p95_fp", "p95_f2", "p99_f2"]].round(3).to_string(index=False))
    print(f"OK {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

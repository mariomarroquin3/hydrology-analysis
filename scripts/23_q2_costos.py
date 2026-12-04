"""Etapa 23 (pregunta 2): ¿es mas critico minimizar falsos negativos o falsos positivos? Costos asimetricos en lugar de QWK.

Que es mas critico NO lo decide el modelo: depende de la razon de costos c = costo(FN) / costo(FP). Aqui se mide el costo esperado de la
alarma de evento P95 en funcion de c (1 a 50) y se comparan tres formas de tomar la decision (mismos folds de la etapa 15, 86 anios):
  a) MSE + decision: el modelo entrenado con MSE (LightGBM) -> probabilidad (Platt, ajustada en los otros folds) -> alarma si p >= 1/(1+c)
     (a_emp: umbral que minimiza el costo en los otros folds)
  b) clasificador LightGBM ponderado por costo (scale_pos_weight = c) -> alarma si p >= 0.5  (equivale a p_real >= 1/(1+c))
  c) regresion CUANTILICA LightGBM con tau = c/(1+c) (perdida asimetrica) -> alarma si el cuantil pronosticado >= umbral
Costo normalizado = (c*FN + FP) / (c*N_eventos): 1 es no alertar nunca. Tambien se reportan FN, FP, y comparaciones pareadas con
bootstrap por anios completos.
QWK (secundario): 4 niveles de alerta (<P90, P90-P95, P95-P99, >P99); QWK con cortes fijos (los umbrales) frente a cortes optimizados
para QWK en los otros folds, y que le hace eso a los FN/FP del nivel >=P95.
Salida: results/v2/q2_*.csv, figures/v2/72_q2_costos.png
"""
import time
import warnings

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score

import lempa_common as C
import lempa_cv as CV

warnings.filterwarnings("ignore")
CS = (1, 5, 20)
CGRID = (1, 2, 5, 10, 20, 50)
NBOOT = 500


def logit(p):
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def cost_thr(p, y, c):
    """Umbral que minimiza c*FN + FP en (p, y). Devuelve inf si lo mejor es no alertar nunca."""
    o = np.argsort(-p, kind="stable")
    ps, ys = p[o], y[o].astype(float)
    tp = np.cumsum(ys)
    k = np.arange(1, len(p) + 1)
    cost = c * (ys.sum() - tp) + (k - tp)
    last = np.r_[ps[1:] != ps[:-1], True]
    cost = np.where(last, cost, np.inf)
    i = int(np.argmin(cost))
    return float(ps[i]) if cost[i] < c * ys.sum() else np.inf


def main():
    t0 = time.time()
    d0, thr, fold = CV.make_folds("csv")
    n = len(d0)
    dates = d0.index
    lt = np.log(thr["p95"])
    store = {}

    def put(name, arr, idx):
        store.setdefault(name, np.full(n, np.nan))[idx] = arr[idx]

    for F in CV.iter_folds("csv"):
        d, a, CF = F["d"], F["a"], F["CF"]
        val_o = F["val_o"]
        Xf = C.lgb_features(d)
        for h in C.HS:
            X = Xf.assign(clim_dh=CF[:, h - 1] - d["clim"].values)
            yq = F["Y"][:, h - 1]
            ok = ~np.isnan(yq)
            ti = np.where(F["tr_in"] & ok & (np.arange(n) >= 60))[0]
            vi = np.where(F["va_in"] & ok)[0]
            lab = (yq > lt).astype(float)
            dy = yq - CF[:, h - 1] - a.values
            for c in CS:
                cl = lgb.LGBMClassifier(n_estimators=1500, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8, subsample_freq=1,
                                        colsample_bytree=0.8, reg_lambda=2.0, scale_pos_weight=float(c), random_state=7, verbose=-1, n_jobs=8)
                cl.fit(X.iloc[ti], lab[ti], eval_set=[(X.iloc[vi], lab[vi])], eval_metric="binary_logloss", callbacks=[lgb.early_stopping(60, verbose=False)])
                put(f"clfw_c{c}_h{h}", cl.predict_proba(X)[:, 1], val_o)
                qr = lgb.LGBMRegressor(objective="quantile", alpha=c / (1 + c), n_estimators=1500, learning_rate=0.03, num_leaves=31, min_child_samples=50,
                                       subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=7, verbose=-1, n_jobs=8)
                qr.fit(X.iloc[ti], dy[ti], eval_set=[(X.iloc[vi], dy[vi])], callbacks=[lgb.early_stopping(60, verbose=False)])
                put(f"qr_c{c}_h{h}", CF[:, h - 1] + a.values + qr.predict(X), val_o)
        print(f"  fold {F['k'] + 1}/5 ({time.time() - t0:.0f}s)", flush=True)
    new = pd.DataFrame(store, index=dates)
    base = pd.read_parquet(C.RES / "preds_oof_csv_l.parquet")
    new = new.reindex(base.index)
    new.to_parquet(C.RES / "preds_q2_csv.parquet")
    df = pd.concat([base, new], axis=1)
    fo, yrs = df["fold"].values, df["anio"].values
    uy = np.unique(yrs)
    ib = {u: np.where(yrs == u)[0] for u in uy}
    rng = np.random.default_rng(51)
    reps = [np.concatenate([ib[u] for u in rng.choice(uy, len(uy))]) for _ in range(NBOOT)]

    rows, alarms = [], {}
    for h in C.HS:
        yv = df[f"y_h{h}"].values
        ev = yv > lt
        okr = np.isfinite(yv)
        score = df[f"lgbm_h{h}"].values - lt
        # (a) MSE -> Platt por fold externo -> decision
        pa = np.full(len(df), np.nan)
        for k in range(5):
            tr, te = (fo != k) & okr, (fo == k) & okr
            pm = LogisticRegression(C=1e3, max_iter=2000).fit(score[tr].reshape(-1, 1), ev[tr])
            pa[te] = pm.predict_proba(score[te].reshape(-1, 1))[:, 1]
            pa_tr = pm.predict_proba(score[tr].reshape(-1, 1))[:, 1]
            for c in CGRID:
                alarms.setdefault(("a_teorico", c, h), np.zeros(len(df), bool))[te] = pa[te] >= 1 / (1 + c)
                alarms.setdefault(("a_emp", c, h), np.zeros(len(df), bool))[te] = pa[te] >= cost_thr(pa_tr, ev[tr], c)
        for c in CS:
            alarms[("b_clasif_ponderado", c, h)] = (df[f"clfw_c{c}_h{h}"].values >= 0.5) & okr
            alarms[("c_cuantilica", c, h)] = (df[f"qr_c{c}_h{h}"].values >= lt) & okr
        npos = int(ev[okr].sum())
        for (nm, c, hh), al in alarms.items():
            if hh != h:
                continue
            cf = C.confusion(ev[okr], al[okr])
            rows.append(dict(enfoque=nm, c=c, h=h, positivos=npos, fn=cf["fn"], fp=cf["fp"], recall=cf["recall"], precision=cf["precision"],
                             costo_norm=(c * cf["fn"] + cf["fp"]) / (c * npos)))
    res = pd.DataFrame(rows)
    # referencias triviales y bootstrap pareado contra (a_teorico)
    diffs = []
    for h in C.HS:
        yv = df[f"y_h{h}"].values
        ev = yv > lt
        for c in CS:
            ref = alarms[("a_teorico", c, h)]
            for nm in ("a_emp", "b_clasif_ponderado", "c_cuantilica"):
                al = alarms[(nm, c, h)]
                dd = []
                for ix in reps:
                    e_, r_, a_ = ev[ix], ref[ix], al[ix]
                    npb = max(e_.sum(), 1)
                    dd.append(((c * (e_ & ~a_).sum() + (~e_ & a_).sum()) - (c * (e_ & ~r_).sum() + (~e_ & r_).sum())) / (c * npb))
                cr = res[(res.enfoque == nm) & (res.c == c) & (res.h == h)].costo_norm.iloc[0]
                cr0 = res[(res.enfoque == "a_teorico") & (res.c == c) & (res.h == h)].costo_norm.iloc[0]
                diffs.append(dict(enfoque=nm, contra="a_teorico", c=c, h=h, dif_costo_norm=float(cr - cr0), ic90_lo=float(np.quantile(dd, .05)), ic90_hi=float(np.quantile(dd, .95))))
    dif = pd.DataFrame(diffs)
    res.to_csv(C.RES / "q2_costos.csv", index=False)
    dif.to_csv(C.RES / "q2_costos_diferencias.csv", index=False)

    # ---------------- QWK secundario
    q_rows = []
    cuts0 = np.log([thr["p90"], thr["p95"], thr["p99"]])
    for h in C.HS:
        yv = df[f"y_h{h}"].values
        okr = np.isfinite(yv)
        P = df[f"lgbm_h{h}"].values
        ytrue = np.digitize(yv, cuts0)
        pred_fix = np.digitize(P, cuts0)
        pred_opt = np.zeros(len(df), int)
        for k in range(5):
            tr, te = (fo != k) & okr, (fo == k) & okr
            cuts = cuts0.copy()
            for _ in range(3):                                # ascenso por coordenadas sobre los cortes
                for j in range(3):
                    grid = np.linspace(cuts0[j] - 0.6, cuts0[j] + 0.6, 49)
                    best, bv = -2, cuts[j]
                    for g in grid:
                        cc = cuts.copy(); cc[j] = g
                        if not np.all(np.diff(cc) > 0):
                            continue
                        qk = cohen_kappa_score(ytrue[tr], np.digitize(P[tr], cc), weights="quadratic")
                        if qk > best:
                            best, bv = qk, g
                    cuts[j] = bv
            pred_opt[te] = np.digitize(P[te], cuts)
            if k == 0:
                cuts_ej = cuts.copy()
        for nm, pr in (("cortes fijos (umbrales)", pred_fix), ("cortes optimizados para QWK", pred_opt)):
            e_, a_ = ytrue[okr] >= 2, pr[okr] >= 2
            cf = C.confusion(e_, a_)
            q_rows.append(dict(h=h, esquema=nm, qwk=float(cohen_kappa_score(ytrue[okr], pr[okr], weights="quadratic")), fn_p95=cf["fn"], fp_p95=cf["fp"],
                               recall_p95=cf["recall"], precision_p95=cf["precision"],
                               fn_emergencia_p99=int(((ytrue[okr] == 3) & (pr[okr] < 3)).sum()), fp_emergencia_p99=int(((ytrue[okr] < 3) & (pr[okr] == 3)).sum())))
    qw = pd.DataFrame(q_rows)
    qw.to_csv(C.RES / "q2_qwk.csv", index=False)

    with pd.option_context("display.width", 250, "display.max_columns", 30):
        for h in C.HS:
            print(f"\n=== h={h}: costo normalizado (menor es mejor; 1 = no alertar nunca) ===")
            print(res[(res.h == h) & res.c.isin(CS)].pivot(index="enfoque", columns="c", values="costo_norm").round(3).to_string())
            print("FN / FP:")
            s = res[(res.h == h) & res.c.isin(CS)]
            print(s.assign(fnfp=s.fn.astype(str) + " / " + s.fp.astype(str)).pivot(index="enfoque", columns="c", values="fnfp").to_string())
        print("\nDiferencias de costo normalizado contra a_teorico (IC 90% bootstrap por anios):\n", dif.round(4).to_string(index=False))
        print("\nTrayectoria de a_teorico segun c (h=3): FN / FP")
        s = res[(res.enfoque == "a_teorico") & (res.h == 3)]
        print(s[["c", "fn", "fp", "recall", "precision", "costo_norm"]].round(3).to_string(index=False))
        print("\nQWK:\n", qw.round(3).to_string(index=False))

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    for j, h in enumerate(C.HS):
        s = res[(res.enfoque == "a_teorico") & (res.h == h)].sort_values("c")
        ax[j].plot(s.fp, s.fn, "o-", color="k", label="MSE + decision (c = 1..50)")
        for c_, r_ in zip(s.c, s.itertuples()):
            ax[j].annotate(f"c={c_}", (r_.fp, r_.fn), fontsize=7, xytext=(3, 3), textcoords="offset points")
        for nm, mk, col in (("b_clasif_ponderado", "s", "#c0392b"), ("c_cuantilica", "^", "#1f6f8b")):
            s2 = res[(res.enfoque == nm) & (res.h == h)]
            ax[j].scatter(s2.fp, s2.fn, marker=mk, color=col, s=45, label=nm.replace("_", " "), zorder=3)
        ax[j].set_xlabel("falsos positivos (dias)"); ax[j].set_ylabel("falsos negativos (dias)"); ax[j].set_title(f"FN vs FP, P95, h={h} d (86 anios)", fontsize=10)
        ax[j].set_xscale("log"); ax[j].spines[["top", "right"]].set_visible(False)
    ax[0].legend(fontsize=7)
    plt.tight_layout(); C.safe_savefig(fig, C.FIG / "72_q2_costos.png", dpi=125); plt.close(fig)
    print(f"OK {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

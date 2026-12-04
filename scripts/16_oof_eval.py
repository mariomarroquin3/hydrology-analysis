"""Etapa 16: stacking, calibracion, umbrales de alarma y evaluacion sobre las predicciones OOF de TODOS los anios.

Validacion externa por fold: para evaluar el fold k, el stacking (NNLS, logistica), la calibracion y los umbrales de alarma se
ajustan con las OOF de los otros folds y se aplican al fold k. Luego se juntan los 5 folds (86 anios) y se calculan las metricas.
Nota: las OOF de los otros folds vienen de modelos base entrenados con datos que incluyen los anios del fold k; es el sesgo
habitual (leve) del stacking con OOF y no se corrige aqui.

Incertidumbre: bootstrap por ANIOS completos (remuestreo de anios con reemplazo), no por dias.
Uso: python scripts/16_oof_eval.py [--tag csv|csv_x|glofas]
"""
import argparse
import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.preprocessing import StandardScaler

import lempa_common as C

warnings.filterwarnings("ignore")
NBOOT = 200
MODES = ("f2", "f1", "recall90")
LABEL = {"pers": "Persistencia", "arima": "ARIMA", "arima_gauss": "ARIMA+sigma", "gru_qp": "GRU+lluvia", "lgbm": "LightGBM reg",
         "lgbclf": "LightGBM clasif", "mean_ens": "Promedio", "stack_nnls": "Stack NNLS", "stack_lr": "Stack logistico",
         "gru_x": "GRU+extra", "lgbm_x": "LightGBM+extra", "lgbclf_x": "LightGBM clasif+extra", "mean_ens_x": "Promedio+extra",
         "stack_nnls_x": "Stack NNLS+extra", "stack_lr_x": "Stack logistico+extra",
         "lstm_qp": "LSTM+lluvia", "stack_nnls_l": "Stack NNLS+LSTM", "stack_lr_l": "Stack logistico+LSTM", "mean_ens_l": "Promedio+LSTM"}


def logit(p):
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def fast_thr(p, y, mode):
    """Umbral de probabilidad (alarma = p >= t) que optimiza la regla, calculado con sumas acumuladas."""
    o = np.argsort(-p, kind="stable")
    ps, ys = p[o], y[o].astype(float)
    tp = np.cumsum(ys)
    k = np.arange(1, len(p) + 1)
    P = ys.sum()
    prec, rec = tp / k, tp / P
    last = np.r_[ps[1:] != ps[:-1], True]               # cortes validos (sin empates a medias)
    if mode == "recall90":
        ok = last & (rec >= 0.9)
        if not ok.any():
            return float(ps[-1])
        i = np.where(ok)[0][np.argmax(prec[ok])]
        return float(ps[i])
    b2 = 4.0 if mode == "f2" else 1.0
    f = (1 + b2) * prec * rec / np.maximum(b2 * prec + rec, 1e-12)
    f = np.where(last, f, -1)
    return float(ps[int(np.argmax(f))])


def platt(s, ev):
    return LogisticRegression(C=1e3, max_iter=2000).fit(s.reshape(-1, 1), ev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="csv")
    args = ap.parse_args()
    tag = args.tag
    df = pd.read_parquet(C.RES / f"preds_oof_{tag}.parquet")
    info = json.loads((C.RES / f"oof_info_{tag}.json").read_text())
    thr = info["umbrales_m3s"]
    K = info["folds"]
    fold = df["fold"].values
    anio = df["anio"].values
    n = len(df)
    has_x = "gru_x_h1" in df.columns
    sets = {"": ["arima", "gru_qp", "lgbm"]}
    if has_x:
        sets["_x"] = ["arima", "gru_qp", "lgbm", "gru_x", "lgbm_x"]
    has_l = "lstm_qp_h1" in df.columns            # etapa 19: LSTM como modelo base adicional
    if has_l:
        sets["_l"] = ["arima", "gru_qp", "lgbm", "lstm_qp"]
    wet = df.index.month.isin([5, 6, 7, 8, 9, 10])

    reg_pred = {}          # (modelo, h) -> pred log q pooled
    prob = {}              # (modelo, qn, h) -> prob pooled
    alarm = {}             # (modelo, qn, h, modo) -> bool pooled
    weights = {}

    def put(store, key, idx, vals):
        if key not in store:
            store[key] = np.full(n, np.nan) if store is not alarm else np.zeros(n, bool)
        store[key][idx] = vals

    for k in range(K):
        tr, te = fold != k, fold == k
        print(f"fold externo {k + 1}/{K}", flush=True)
        for h in C.HS:
            cl, yy = df[f"clim_h{h}"].values, df[f"y_h{h}"].values
            for m in ("clim", "pers", "arima", "gru_qp", "lgbm") + (("gru_x", "lgbm_x") if has_x else ()) + (("lstm_qp",) if has_l else ()):
                put(reg_pred, (m, h), te, df[f"{m}_h{h}"].values[te])
            for suf, mods in sets.items():
                X = np.column_stack([df[f"{m}_h{h}"].values - cl for m in mods])
                ok = tr & np.isfinite(X).all(axis=1) & np.isfinite(yy)
                w, _ = nnls(X[ok], (yy - cl)[ok])
                weights[f"fold{k}_h{h}{suf}"] = dict(zip(mods, map(float, w)))
                put(reg_pred, (f"stack_nnls{suf}", h), te, (cl + X @ w)[te])
                put(reg_pred, (f"mean_ens{suf}", h), te, (cl + X.mean(axis=1))[te])
        # eventos
        for qn, thv in thr.items():
            lt = np.log(thv)
            for h in C.HS:
                yy = df[f"y_h{h}"].values
                ev = (yy > lt).astype(int)
                okr = np.isfinite(yy)
                tr_ok = tr & okr
                cand = {}
                names = ["pers", "arima", "gru_qp", "lgbm"] + (["gru_x", "lgbm_x"] if has_x else []) + (["lstm_qp"] if has_l else []) + \
                        [f"{b}{s}" for s in sets for b in ("stack_nnls", "mean_ens")]
                for m in names:
                    cand[m] = df[f"{m}_h{h}"].values - lt if m in df.columns or f"{m}_h{h}" in df.columns else None
                for m in list(cand):
                    if cand[m] is None:
                        cand[m] = np.full(n, np.nan)
                for (m, hh), v in reg_pred.items():            # stacks ya calculados para este fold
                    if hh == h and m.startswith(("stack_nnls", "mean_ens")):
                        cand[m] = np.where(te, v - lt, cand.get(m, np.full(n, np.nan)))
                # los stacks de folds de entrenamiento se necesitan 'in-sample' para calibrar: usar OOF de base como proxy
                for m in [x for x in cand if x.startswith(("stack_nnls", "mean_ens"))]:
                    suf = "_x" if m.endswith("_x") else ("_l" if m.endswith("_l") else "")
                    mods = sets[suf]
                    w = weights[f"fold{k}_h{h}{suf}"]
                    cl = df[f"clim_h{h}"].values
                    X = np.column_stack([df[f"{b}_h{h}"].values - cl for b in mods])
                    pred = cl + (X @ np.array([w[b] for b in mods]) if m.startswith("stack_nnls") else X.mean(axis=1))
                    cand[m] = pred - lt
                feats_lr = {}
                for suf, mods in sets.items():
                    cols = [cand[b] for b in mods]
                    csuf = "_x" if suf == "_x" else ""          # el clasificador LightGBM es el mismo en las variantes base y _l
                    cl_c = f"clf_lgbm{csuf}_{qn}_h{h}"
                    clfc = df[cl_c].values if cl_c in df.columns else None
                    if clfc is not None and np.isfinite(clfc[tr_ok]).all() and np.isfinite(clfc[te & okr]).all():
                        sc = logit(clfc)
                        cand[f"lgbclf{csuf}"] = sc
                        cols = cols + [sc]
                    feats_lr[suf] = np.column_stack(cols)
                # Platt por modelo + stack logistico
                for m, s in cand.items():
                    g_tr = tr_ok & np.isfinite(s)
                    g_te = te & np.isfinite(s)
                    if g_tr.sum() < 50 or ev[g_tr].sum() < 5:
                        continue
                    pm = platt(s[g_tr], ev[g_tr])
                    p_tr = pm.predict_proba(s[g_tr].reshape(-1, 1))[:, 1]
                    p_te = pm.predict_proba(s[g_te].reshape(-1, 1))[:, 1]
                    put(prob, (m, qn, h), g_te, p_te)
                    for mode in MODES:
                        t = fast_thr(p_tr, ev[g_tr], mode)
                        put(alarm, (m, qn, h, mode), g_te, p_te >= t)
                for suf, S in feats_lr.items():
                    g_tr = tr_ok & np.isfinite(S).all(axis=1)
                    g_te = te & np.isfinite(S).all(axis=1)
                    if g_tr.sum() < 50 or ev[g_tr].sum() < 5:
                        continue
                    sc_ = StandardScaler().fit(S[g_tr])
                    lr = LogisticRegression(C=0.3, max_iter=3000).fit(sc_.transform(S[g_tr]), ev[g_tr])
                    p_tr = lr.predict_proba(sc_.transform(S[g_tr]))[:, 1]
                    p_te = lr.predict_proba(sc_.transform(S[g_te]))[:, 1]
                    m = f"stack_lr{suf}"
                    put(prob, (m, qn, h), g_te, p_te)
                    for mode in MODES:
                        put(alarm, (m, qn, h, mode), g_te, p_te >= fast_thr(p_tr, ev[g_tr], mode))
                # referencia gaussiana: ARIMA + sigma empirica por epoca
                mu = df[f"arima_h{h}"].values
                rs = yy - mu
                sig = {w_: np.nanstd(rs[tr_ok & (wet == w_)]) for w_ in (True, False)}
                sg = np.where(wet, sig[True], sig[False])
                pg = 1 - norm.cdf((lt - mu) / sg)
                put(prob, ("arima_gauss", qn, h), te & okr, pg[te & okr])
                for mode in MODES:
                    t = fast_thr(pg[tr_ok], ev[tr_ok], mode)
                    put(alarm, ("arima_gauss", qn, h, mode), te & okr, pg[te & okr] >= t)

    # ---------------- metricas pooled
    ys = {h: df[f"y_h{h}"].values for h in C.HS}
    rows = []
    for (m, qn, h), p in prob.items():
        yv = ys[h] > np.log(thr[qn])
        g = np.isfinite(p) & np.isfinite(ys[h])
        if g.sum() < 0.9 * n or yv[g].sum() < 5:
            continue
        base = dict(modelo=m, umbral=qn, h=h, n=int(g.sum()), positivos=int(yv[g].sum()), tasa_base=float(yv[g].mean()),
                    ap=float(average_precision_score(yv[g], p[g])), roc_auc=float(roc_auc_score(yv[g], p[g])),
                    brier=float(np.mean((p[g] - yv[g]) ** 2)))
        for mode in MODES:
            al = alarm[(m, qn, h, mode)]
            c = C.confusion(yv[g], al[g])
            e = C.event_level(yv[g], al[g])
            rows.append({**base, "regla": mode, **c, **e})
    ev_df = pd.DataFrame(rows)
    ev_df.to_csv(C.RES / f"oof_events_{tag}.csv", index=False)

    rg = []
    for (m, h), p in reg_pred.items():
        g = np.isfinite(p) & np.isfinite(ys[h])
        sm = C.smearing((ys[h] - p)[g & (fold != -1)])
        r = C.reg_metrics(ys[h][g], p[g], sm)
        rg.append(dict(modelo=m, h=h, **r))
        for qn, thv in thr.items():
            msk = g & (ys[h] > np.log(thv))
            rg[-1][f"sesgo_log_en_{qn}"] = float(np.mean(p[msk] - ys[h][msk]))
            rg[-1][f"cociente_mediano_en_{qn}"] = float(np.median(np.exp(p[msk] - ys[h][msk])))
    reg_df = pd.DataFrame(rg)
    reg_df.to_csv(C.RES / f"oof_regression_{tag}.csv", index=False)

    # ---------------- bootstrap por anios (AP y F2 con regla f2)
    yrs = np.unique(anio)
    idx_by_year = {y_: np.where(anio == y_)[0] for y_ in yrs}
    rng = np.random.default_rng(5)
    reps = [np.concatenate([idx_by_year[y_] for y_ in rng.choice(yrs, len(yrs))]) for _ in range(NBOOT)]
    key_models = [m for m in ("pers", "arima", "gru_qp", "lgbm", "lgbclf", "stack_nnls", "stack_lr", "gru_x", "lgbm_x",
                              "lgbclf_x", "stack_nnls_x", "stack_lr_x", "lstm_qp", "stack_nnls_l", "stack_lr_l") if any(k[0] == m for k in prob)]
    boots = []
    for qn in thr:
        for h in C.HS:
            yv = ys[h] > np.log(thr[qn])
            for r_i, ix in enumerate(reps):
                yb = yv[ix]
                if yb.sum() < 5:
                    continue
                for m in key_models:
                    if (m, qn, h) not in prob:
                        continue
                    p = prob[(m, qn, h)][ix]
                    g = np.isfinite(p)
                    f2 = C.confusion(yb[g], alarm[(m, qn, h, "f2")][ix][g])["f2"]
                    boots.append(dict(modelo=m, umbral=qn, h=h, rep=r_i, ap=average_precision_score(yb[g], p[g]), f2=f2))
    bt = pd.DataFrame(boots)
    summ = []
    for (qn, h), g in bt.groupby(["umbral", "h"]):
        pv = {k: gg.set_index("rep") for k, gg in g.groupby("modelo")}
        for m, gm in pv.items():
            r = dict(modelo=m, umbral=qn, h=h, ap_lo=gm.ap.quantile(.05), ap_hi=gm.ap.quantile(.95), f2_lo=gm.f2.quantile(.05), f2_hi=gm.f2.quantile(.95))
            for ref in ("arima", "lgbm"):
                if ref in pv and m != ref:
                    j = gm.join(pv[ref], rsuffix="_r", how="inner")
                    for met in ("ap", "f2"):
                        dd = j[met] - j[met + "_r"]
                        r.update({f"d_{met}_vs_{ref}": float(dd.mean()), f"d_{met}_vs_{ref}_lo": float(dd.quantile(.05)), f"d_{met}_vs_{ref}_hi": float(dd.quantile(.95))})
            summ.append(r)
    pd.DataFrame(summ).to_csv(C.RES / f"oof_boot_{tag}.csv", index=False)

    # ---------------- patrones: por decada y por mes (regla f2)
    dec = (df.index.year // 10 * 10).values
    prow = []
    for m in key_models:
        for qn in thr:
            for h in C.HS:
                if (m, qn, h, "f2") not in alarm or (m, qn, h) not in prob:
                    continue
                yv = ys[h] > np.log(thr[qn])
                al = alarm[(m, qn, h, "f2")]
                for lab, grp in (("decada", dec), ("mes", df.index.month.values)):
                    for v in np.unique(grp):
                        s = (grp == v) & np.isfinite(ys[h])
                        if yv[s].sum() == 0:
                            continue
                        c = C.confusion(yv[s], al[s])
                        prow.append(dict(modelo=m, umbral=qn, h=h, agrupacion=lab, valor=int(v), positivos=int(yv[s].sum()),
                                         recall=c["recall"], precision=c["precision"], f2=c["f2"], fn=c["fn"], fp=c["fp"]))
    pd.DataFrame(prow).to_csv(C.RES / f"oof_patrones_{tag}.csv", index=False)
    (C.RES / f"oof_pesos_stack_{tag}.json").write_text(json.dumps(weights, indent=1), encoding="utf-8")

    # ---------------- figuras
    cm = plt.get_cmap("tab20")
    fig, ax = plt.subplots(3, 3, figsize=(15, 12))
    for i, qn in enumerate(thr):
        for j, h in enumerate(C.HS):
            yv = ys[h] > np.log(thr[qn])
            for c_i, m in enumerate(key_models):
                if (m, qn, h) in prob:
                    p = prob[(m, qn, h)]
                    g = np.isfinite(p) & np.isfinite(ys[h])
                    pr, rc, _ = precision_recall_curve(yv[g], p[g])
                    ax[i, j].plot(rc, pr, lw=1.6 if m.startswith("stack") else 1, color=cm(c_i), label=LABEL.get(m, m))
            ax[i, j].set_title(f"{qn.upper()} ({thr[qn]:.0f} m3/s) h={h} d, OOF 86 anios", fontsize=10)
            ax[i, j].set_xlabel("recall"); ax[i, j].set_ylabel("precision"); ax[i, j].set_ylim(0, 1.02)
            ax[i, j].spines[["top", "right"]].set_visible(False)
    ax[0, 0].legend(fontsize=6.5)
    plt.tight_layout(); C.safe_savefig(fig, C.FIG / f"40_oof_curvas_PR_{tag}.png", dpi=125); plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    pt = pd.DataFrame(prow)
    for j, h in enumerate(C.HS):
        for m in ("arima", "gru_qp", "lgbm", "stack_lr") + (("lgbm_x", "stack_lr_x") if has_x else ()):
            s = pt[(pt.modelo == m) & (pt.umbral == "p95") & (pt.h == h) & (pt.agrupacion == "decada")]
            if len(s):
                ax[j].plot(s.valor, s.recall, "o-", label=LABEL.get(m, m))
        ax[j].set_title(f"Recall P95 por decada, h={h} d (regla F2)", fontsize=10); ax[j].set_ylim(0, 1.02)
        ax[j].spines[["top", "right"]].set_visible(False)
    ax[0].legend(fontsize=7)
    plt.tight_layout(); C.safe_savefig(fig, C.FIG / f"41_oof_recall_por_decada_{tag}.png", dpi=125); plt.close(fig)

    with pd.option_context("display.width", 250, "display.max_columns", 30):
        for qn in thr:
            for h in C.HS:
                s = ev_df[(ev_df.umbral == qn) & (ev_df.h == h) & (ev_df.regla == "f2")]
                print(f"\n=== OOF {qn.upper()} h={h} (positivos={int(s.positivos.iloc[0])}) regla F2 ===")
                print(s[["modelo", "ap", "roc_auc", "tp", "fp", "fn", "precision", "recall", "f2", "csi", "pod_evento", "far_evento"]].round(3).to_string(index=False))
        print("\nRegresion OOF:\n", reg_df[["modelo", "h", "rmse_log", "nse", "cociente_mediano_en_p95"]].round(3).to_string(index=False))
    print("OK")


if __name__ == "__main__":
    main()

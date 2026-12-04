"""Etapa 12: falsos positivos / falsos negativos en eventos (P90, P95) y metricas de regresion en test 2016+.

Los umbrales de decision se eligen SOLO en 'meta' (2011-2015) segun tres reglas:
  f2      : maximiza F2 (penaliza mas los falsos negativos)
  f1      : maximiza F1 (balance)
  recall90: la mayor precision con recall >= 0.90 en meta (alarma "no perder crecidas")
Salidas: results/v2/events_metrics_<fuente>.csv, regression_metrics_<fuente>.csv, events_boot_<fuente>.csv, figuras 20-24.
"""
import argparse
import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score

import lempa_common as C

warnings.filterwarnings("ignore")
MODELS = ["pers", "arima", "arima_gauss", "arima_msg", "gru_q", "gru_qp", "lgbm", "lgbclf", "mean_ens", "stack_nnls",
          "stack_seas", "stack_lr"]
LABEL = {"pers": "Persistencia", "arima": "ARIMA", "arima_gauss": "ARIMA+sigma", "arima_msg": "ARIMA+MS-GARCH",
         "gru_q": "GRU caudal", "gru_qp": "GRU+lluvia", "lgbm": "LightGBM reg", "lgbclf": "LightGBM clasif",
         "mean_ens": "Promedio", "stack_nnls": "Stack NNLS", "stack_seas": "Stack estacional", "stack_lr": "Stack logistico"}
MODES = ("f2", "f1", "recall90")
REG_MODELS = ["clim", "pers", "arima", "gru_q", "gru_qp", "lgbm", "mean_ens", "stack_nnls", "stack_seas"]
NBOOT, BLOCK = 300, 30


def pick_thr(p, y, mode):
    return C.best_threshold(p, y, "recall" if mode == "recall90" else mode, 0.9)


def boot_idx(n, rng):
    nb = int(np.ceil(n / BLOCK))
    st = rng.integers(0, max(1, n - BLOCK), nb)
    return np.concatenate([np.arange(s, s + BLOCK) for s in st])[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="csv", choices=list(C.SOURCES))
    args = ap.parse_args()
    df = pd.read_parquet(C.RES / f"preds_all_{args.source}.parquet")
    thr = json.loads((C.RES / f"base_info_{args.source}.json").read_text())["umbrales_m3s"]
    te = df[df["split"] == "test"]
    me = df[df["split"] == "meta"]
    rng = np.random.default_rng(11)
    rows, boots, curves = [], [], {}

    for qn, thv in thr.items():
        lt = np.log(thv)
        for h in C.HS:
            yte = (te[f"y_h{h}"].values > lt)
            yme = (me[f"y_h{h}"].values > lt)
            n = len(yte)
            idxs = [boot_idx(n, rng) for _ in range(NBOOT)]
            store = {}
            for m in MODELS:
                col = f"prob_{m}_{qn}_h{h}"
                if col not in df.columns:
                    continue
                pte, pme = te[col].values, me[col].values
                if not np.isfinite(pte).all() or not np.isfinite(pme).all():
                    continue
                ap_ = average_precision_score(yte, pte)
                base = dict(modelo=m, umbral=qn, h=h, n_test=n, pos_test=int(yte.sum()), tasa_base=float(yte.mean()),
                            ap=float(ap_), roc_auc=float(roc_auc_score(yte, pte)), brier=float(brier_score_loss(yte, np.clip(pte, 0, 1))))
                pr, rc, _ = precision_recall_curve(yte, pte)
                curves[(qn, h, m)] = (rc, pr)
                for mode in MODES:
                    t = pick_thr(pme, yme, mode)
                    al = pte >= t
                    c = C.confusion(yte, al)
                    ev = C.event_level(yte, al)
                    rows.append({**base, "regla": mode, "umbral_prob": t, **c, **ev})
                    if mode == "f2":
                        store[m] = (pte, t)
            # bootstrap por bloques: AP y F2 (regla f2), y diferencias pareadas contra ARIMA
            if "arima" in store:
                ref = {}
                for k, ix in enumerate(idxs):
                    yb = yte[ix]
                    if yb.sum() == 0:
                        continue
                    for m, (p, t) in store.items():
                        apb = average_precision_score(yb, p[ix])
                        f2b = C.confusion(yb, p[ix] >= t)["f2"]
                        boots.append(dict(modelo=m, umbral=qn, h=h, rep=k, ap=apb, f2=f2b))
    ev_df = pd.DataFrame(rows)
    ev_df.to_csv(C.RES / f"events_metrics_{args.source}.csv", index=False)
    bt = pd.DataFrame(boots)
    summ = []
    if len(bt):
        for (qn, h), g in bt.groupby(["umbral", "h"]):
            pv = {k: g[g.modelo == k].set_index("rep") for k in g.modelo.unique()}
            for m, gm in pv.items():
                r = dict(modelo=m, umbral=qn, h=h, ap_lo=gm.ap.quantile(.05), ap_hi=gm.ap.quantile(.95),
                         f2_lo=gm.f2.quantile(.05), f2_hi=gm.f2.quantile(.95))
                if "arima" in pv and m != "arima":
                    j = gm.join(pv["arima"], rsuffix="_ref", how="inner")
                    r.update(d_ap_vs_arima=float((j.ap - j.ap_ref).mean()), d_ap_lo=float((j.ap - j.ap_ref).quantile(.05)),
                             d_ap_hi=float((j.ap - j.ap_ref).quantile(.95)), d_f2_vs_arima=float((j.f2 - j.f2_ref).mean()),
                             d_f2_lo=float((j.f2 - j.f2_ref).quantile(.05)), d_f2_hi=float((j.f2 - j.f2_ref).quantile(.95)))
                summ.append(r)
    pd.DataFrame(summ).to_csv(C.RES / f"events_boot_{args.source}.csv", index=False)

    # ---------------- regresion
    rg = []
    for h in C.HS:
        yo, ym = te[f"y_h{h}"].values, me[f"y_h{h}"].values
        for m in REG_MODELS:
            pt, pm = te[f"{m}_h{h}"].values, me[f"{m}_h{h}"].values
            sm = C.smearing(ym - pm)
            r = C.reg_metrics(yo, pt, sm)
            r0 = C.reg_metrics(yo, pt, 1.0)
            rg.append(dict(modelo=m, h=h, smear=sm, nse_sin_corregir=r0["nse"], **r))
            for qn, thv in thr.items():
                msk = yo > np.log(thv)
                rg[-1][f"sesgo_log_en_{qn}"] = float(np.mean(pt[msk] - yo[msk]))
                rg[-1][f"cociente_mediano_en_{qn}"] = float(np.median(np.exp(pt[msk] - yo[msk])))
            for lab, ms in (("humeda", te.index.month.isin([5, 6, 7, 8, 9, 10])), ("seca", ~te.index.month.isin([5, 6, 7, 8, 9, 10]))):
                rg[-1][f"rmse_log_{lab}"] = float(np.sqrt(np.mean((pt[ms] - yo[ms]) ** 2)))
        for s in range(10):
            for nm in ("gru_q", "gru_qp"):
                c_ = f"{nm}_s{s}_h{h}"
                if c_ in te.columns:
                    rg.append(dict(modelo=c_.rsplit("_h", 1)[0], h=h, **C.reg_metrics(yo, te[c_].values)))
    pd.DataFrame(rg).to_csv(C.RES / f"regression_metrics_{args.source}.csv", index=False)

    # ---------------- figuras
    cmap = plt.get_cmap("tab20")
    colr = {m: cmap(i) for i, m in enumerate(MODELS)}
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    for i, qn in enumerate(thr):
        for j, h in enumerate(C.HS):
            a_ = ax[i, j]
            for m in MODELS:
                if (qn, h, m) in curves:
                    rc, pr = curves[(qn, h, m)]
                    a_.plot(rc, pr, lw=2.2 if m.startswith("stack") else 1.0, color=colr[m],
                            label=LABEL[m], alpha=1 if m in ("stack_lr", "lgbclf", "arima", "gru_qp", "pers") else .6)
            sub = ev_df[(ev_df.umbral == qn) & (ev_df.h == h)]
            if len(sub):
                a_.axhline(sub.tasa_base.iloc[0], color="k", ls=":", lw=.8)
            a_.set_title(f"{qn.upper()} ({thr[qn]:.0f} m3/s), h={h} d", fontsize=10)
            a_.set_xlabel("recall"); a_.set_ylabel("precision"); a_.set_ylim(0, 1.02)
            a_.spines[["top", "right"]].set_visible(False)
    ax[0, 0].legend(fontsize=6.5)
    plt.tight_layout(); C.safe_savefig(fig, C.FIG / f"20_curvas_PR_{args.source}.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    for i, qn in enumerate(thr):
        for j, h in enumerate(C.HS):
            sub = ev_df[(ev_df.umbral == qn) & (ev_df.h == h) & (ev_df.regla == "f2")]
            x = np.arange(len(sub)); w = .27
            ax[i, j].bar(x - w, sub.recall, w, label="recall (1-FN)", color="#c0392b")
            ax[i, j].bar(x, sub.precision, w, label="precision (1-FAR)", color="#4c78a8")
            ax[i, j].bar(x + w, sub.f2, w, label="F2", color="#444")
            ax[i, j].set_xticks(x); ax[i, j].set_xticklabels([LABEL[m] for m in sub.modelo], rotation=60, ha="right", fontsize=7)
            ax[i, j].set_ylim(0, 1); ax[i, j].set_title(f"{qn.upper()}, h={h} d, umbral F2 elegido en meta", fontsize=9)
            ax[i, j].spines[["top", "right"]].set_visible(False)
    ax[0, 0].legend(fontsize=7)
    plt.tight_layout(); C.safe_savefig(fig, C.FIG / f"21_precision_recall_F2_{args.source}.png", dpi=130); plt.close(fig)

    # fiabilidad (calibracion) p95
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.5))
    for j, h in enumerate(C.HS):
        y95 = te[f"y_h{h}"].values > np.log(thr["p95"])
        for m in ("arima", "arima_gauss", "gru_qp", "lgbclf", "stack_lr", "arima_msg"):
            col = f"prob_{m}_p95_h{h}"
            if col not in te.columns or not np.isfinite(te[col].values).all():
                continue
            p = te[col].values
            bins = np.unique(np.quantile(p, np.linspace(0, 1, 11)))
            k = np.clip(np.digitize(p, bins[1:-1]), 0, len(bins) - 2)
            xs = [p[k == b].mean() for b in range(len(bins) - 1) if (k == b).any()]
            ys = [y95[k == b].mean() for b in range(len(bins) - 1) if (k == b).any()]
            ax[j].plot(xs, ys, "o-", ms=3, label=LABEL[m])
        ax[j].plot([0, 1], [0, 1], "k--", lw=.8); ax[j].set_xscale("symlog", linthresh=.02); ax[j].set_yscale("symlog", linthresh=.02)
        ax[j].set_title(f"Fiabilidad P95, h={h} d (test)", fontsize=10); ax[j].set_xlabel("prob. predicha"); ax[j].set_ylabel("frecuencia observada")
        ax[j].spines[["top", "right"]].set_visible(False)
    ax[0].legend(fontsize=7)
    plt.tight_layout(); C.safe_savefig(fig, C.FIG / f"22_fiabilidad_{args.source}.png", dpi=130); plt.close(fig)

    # linea de tiempo de aciertos/FN/FP del mejor modelo por F2 en p95 h=3
    sub = ev_df[(ev_df.umbral == "p95") & (ev_df.h == 3) & (ev_df.regla == "f2")].sort_values("f2", ascending=False)
    if len(sub):
        best = sub.iloc[0]
        y = te["y_h3"].values > np.log(thr["p95"])
        al = te[f"prob_{best.modelo}_p95_h3"].values >= best.umbral_prob
        tgt = te.index + pd.Timedelta(days=3)
        fig, ax = plt.subplots(figsize=(15, 4.5))
        ax.plot(tgt, np.exp(te["y_h3"].values), color="k", lw=.6)
        ax.axhline(thr["p95"], color="grey", ls="--", lw=.8)
        for msk, col, lab in ((y & al, "#2e8b57", "acierto (TP)"), (~y & al, "#e8a33d", "falso positivo (FP)"), (y & ~al, "#c0392b", "falso negativo (FN)")):
            ax.scatter(tgt[msk], np.exp(te["y_h3"].values)[msk], s=9, color=col, label=f"{lab}: {int(msk.sum())}", zorder=3)
        ax.set_yscale("log"); ax.legend(fontsize=8)
        ax.set_title(f"{LABEL[best.modelo]}: eventos P95 a 3 dias, test 2016+ (umbral F2 de meta)", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout(); C.safe_savefig(fig, C.FIG / f"23_linea_tiempo_FPFN_{args.source}.png", dpi=130); plt.close(fig)

    # tabla resumen legible
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        for qn in thr:
            for h in C.HS:
                s = ev_df[(ev_df.umbral == qn) & (ev_df.h == h) & (ev_df.regla == "f2")]
                print(f"\n=== {qn.upper()} h={h} (positivos test={int(s.pos_test.iloc[0])}) regla F2 ===")
                print(s[["modelo", "ap", "roc_auc", "tp", "fp", "fn", "precision", "recall", "f2", "csi", "pod_evento", "far_evento"]]
                      .round(3).to_string(index=False))
    print("\nOK")


if __name__ == "__main__":
    main()

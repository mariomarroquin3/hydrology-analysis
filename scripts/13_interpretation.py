"""Etapa 13: interpretacion. Que usan los modelos, donde fallan y por que (anatomia de FP/FN).

Salidas (results/v2, figures/v2):
  shap_importancia_<fuente>.csv      importancia media |SHAP| de LightGBM por variable y por grupo (test 2016+)
  gru_permutacion_<fuente>.csv       cuanto empeora el GRU+lluvia al barajar grupos de entradas
  fpfn_anatomia_<fuente>.csv         FN/FP/TP segun fase de la crecida, mes, lluvia previa y distancia al umbral
  picos_test_<fuente>.csv            los mayores picos de test: observado vs pronosticos y alarmas
  error_por_mes_<fuente>.csv, error_por_regimen_<fuente>.csv
"""
import argparse
import json
import warnings

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import lempa_common as C

warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="csv", choices=list(C.SOURCES))
    ap.add_argument("--modelo_eventos", default="stack_lr", help="modelo cuya anatomia de FP/FN se analiza")
    args = ap.parse_args()
    src = args.source
    d = C.load_source(src)
    df = pd.read_parquet(C.RES / f"preds_all_{src}.parquet")
    info = json.loads((C.RES / f"base_info_{src}.json").read_text())
    thr = info["umbrales_m3s"]
    ev_df = pd.read_csv(C.RES / f"events_metrics_{src}.csv")
    te = df[df["split"] == "test"]
    CF = C.clim_future(d)
    f = C.lgb_features(d)

    # ------------------------------------------------ 1) SHAP LightGBM
    rows = []
    shap_store = {}
    for h in C.HS:
        X = f.copy()
        X["clim_dh"] = CF[:, h - 1] - d["clim"].values
        Xt = X.loc[te.index]
        for kind, path in [("regresion", C.MOD / f"lgbm_reg_{src}_h{h}.txt")] + \
                          [(f"clasif_{qn}", C.MOD / f"lgbm_clf_{qn}_{src}_h{h}.txt") for qn in thr]:
            b = lgb.Booster(model_file=str(path))
            contrib = b.predict(Xt, pred_contrib=True)[:, :-1]
            m = np.abs(contrib).mean(axis=0)
            shap_store[(kind, h)] = (Xt, contrib)
            for name, v in zip(Xt.columns, m):
                grp = next((g for g, cols in C.FEATURE_GROUPS.items() if name in cols), "otro")
                rows.append(dict(modelo=kind, h=h, variable=name, grupo=grp, mean_abs_shap=float(v)))
    sh = pd.DataFrame(rows)
    sh["share"] = sh.groupby(["modelo", "h"]).mean_abs_shap.transform(lambda s: s / s.sum())
    sh.to_csv(C.RES / f"shap_importancia_{src}.csv", index=False)
    grp = sh.groupby(["modelo", "h", "grupo"]).share.sum().unstack("grupo")
    print("\nImportancia por grupo (fraccion de |SHAP|):\n", grp.round(3).to_string())
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    kinds = ["regresion"] + [f"clasif_{q}" for q in thr]
    for j, k in enumerate(kinds):
        g = grp.loc[k]
        g.plot(kind="barh", stacked=True, ax=ax[j], legend=(j == 2), width=.7)
        ax[j].set_title(f"LightGBM {k}", fontsize=10); ax[j].set_xlabel("fraccion de |SHAP|")
        ax[j].set_yticklabels([f"h={h} d" for h in g.index])
    ax[2].legend(fontsize=7, loc="center left", bbox_to_anchor=(1, .5))
    plt.tight_layout(); C.safe_savefig(fig, C.FIG / f"30_shap_grupos_{src}.png", dpi=130); plt.close(fig)

    Xt, ct = shap_store[("regresion", 3)]
    top = sh[(sh.modelo == "regresion") & (sh.h == 3)].nlargest(6, "mean_abs_shap").variable.tolist()
    fig, ax = plt.subplots(2, 3, figsize=(14, 7))
    for a_, v in zip(ax.ravel(), top):
        a_.scatter(Xt[v], ct[:, list(Xt.columns).index(v)], s=3, alpha=.35)
        a_.set_xlabel(v); a_.set_ylabel("efecto SHAP en cambio de anomalia (h=3)"); a_.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); C.safe_savefig(fig, C.FIG / f"31_shap_dependencia_{src}.png", dpi=130); plt.close(fig)

    # ------------------------------------------------ 2) permutacion GRU+lluvia (semilla 0)
    try:
        import torch
        feats = pd.read_csv(C.RES / f"gru_features_{src}.csv.gz", index_col=0, parse_dates=True)
        sd = info["gru"]["sd_anomalia"]
        model = C.make_gru(feats.shape[1])
        model.load_state_dict(torch.load(C.MOD / f"gru_qp_{src}_seed0.pt", map_location="cpu"))
        model.eval()
        groups = {"caudal (a)": ["a"], "estacion (sin,cos)": ["sin", "cos"], "lluvia (p,p7)": ["p", "p7"]}
        pos = np.where((d.index >= C.TEST_START) & (np.arange(len(d)) < len(d) - C.H))[0]
        rng = np.random.default_rng(3)
        prow = []

        def run(F):
            W = C.gru_windows(F.astype(np.float32), 30)
            with torch.no_grad():
                return model(torch.from_numpy(W[pos - 29].copy())).numpy()
        y_all = C.targets(d)
        base_out = run(feats.values)
        for h in C.HS:
            def rm(out):
                pr = CF[pos, h - 1] + d["a"].values[pos] + sd * out[:, h - 1]
                return float(np.sqrt(np.mean((pr - y_all[pos, h - 1]) ** 2)))
            b0 = rm(base_out)
            prow.append(dict(h=h, grupo="(sin permutar)", rmse_log=b0, delta=0.0))
            for gname, cols in groups.items():
                F = feats.copy()
                perm = rng.permutation(len(F))
                F[cols] = F[cols].values[perm]
                r = rm(run(F.values))
                prow.append(dict(h=h, grupo=gname, rmse_log=r, delta=r - b0))
        pd.DataFrame(prow).to_csv(C.RES / f"gru_permutacion_{src}.csv", index=False)
        print("\nPermutacion GRU+lluvia (RMSE log test):\n", pd.DataFrame(prow).round(3).to_string(index=False))
    except Exception as e:      # no detener la etapa por esto
        print("permutacion GRU omitida:", repr(e))

    # ------------------------------------------------ 3) anatomia FP/FN
    mdl = args.modelo_eventos
    an = []
    y_series = d["y"]
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    for i, qn in enumerate(("p95",)):
        lt = np.log(thr[qn])
        for j, h in enumerate(C.HS):
            r = ev_df[(ev_df.modelo == mdl) & (ev_df.umbral == qn) & (ev_df.h == h) & (ev_df.regla == "f2")]
            if r.empty:
                continue
            t = float(r.umbral_prob.iloc[0])
            p = te[f"prob_{mdl}_{qn}_h{h}"].values
            ytrue = te[f"y_h{h}"].values > lt
            al = p >= t
            cls = np.where(ytrue & al, "TP", np.where(~ytrue & al, "FP", np.where(ytrue & ~al, "FN", "TN")))
            tgt = te.index + pd.Timedelta(days=h)
            ytgt = y_series.reindex(tgt).values
            yprev = y_series.reindex(tgt - pd.Timedelta(days=1)).values
            dy = ytgt - yprev
            fase = np.where(dy > 0.05, "creciente", np.where(dy < -0.05, "recesion", "estable"))
            rain3 = np.log1p(d["rain"].rolling(3).sum()).reindex(te.index).values
            mu = te[f"stack_nnls_h{h}"].values
            tab = pd.DataFrame(dict(clase=cls, fase=fase, mes=tgt.month, rain3=rain3, dist_log=mu - lt, q_obs=np.exp(ytgt)))
            for c_, g in tab.groupby("clase"):
                an.append(dict(modelo=mdl, umbral=qn, h=h, clase=c_, n=len(g), rain3_media=g.rain3.mean(), dist_pred_umbral_log=g.dist_log.median(),
                               q_obs_mediano=g.q_obs.median(), **{f"fase_{k}": float((g.fase == k).mean()) for k in ("creciente", "estable", "recesion")},
                               **{f"mes_{m}": float((g.mes == m).mean()) for m in range(5, 12)}))
            for c_, col in (("FN", "#c0392b"), ("FP", "#e8a33d"), ("TP", "#2e8b57")):
                g = tab[tab.clase == c_]
                if len(g):
                    ax[0, j].bar(np.arange(3) + {"FN": -.27, "FP": 0, "TP": .27}[c_],
                                 [(g.fase == k).mean() for k in ("creciente", "estable", "recesion")], .27, color=col, label=f"{c_} (n={len(g)})")
                    ax[1, j].hist(g.dist_log.clip(-1.5, 1.5), bins=25, alpha=.55, color=col, label=c_)
            ax[0, j].set_xticks(range(3)); ax[0, j].set_xticklabels(["creciente", "estable", "recesion"])
            ax[0, j].set_title(f"{mdl}, P95, h={h}: fase del dia objetivo", fontsize=10); ax[0, j].legend(fontsize=7)
            ax[1, j].set_title("distancia pronostico-umbral (log q, Stack NNLS)", fontsize=9); ax[1, j].axvline(0, color="k", lw=.7)
            ax[1, j].legend(fontsize=7)
            for a_ in (ax[0, j], ax[1, j]):
                a_.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); C.safe_savefig(fig, C.FIG / f"32_anatomia_FPFN_{src}.png", dpi=130); plt.close(fig)
    pd.DataFrame(an).to_csv(C.RES / f"fpfn_anatomia_{src}.csv", index=False)
    print("\nAnatomia FP/FN:\n", pd.DataFrame(an)[["h", "clase", "n", "fase_creciente", "fase_estable", "fase_recesion", "rain3_media", "dist_pred_umbral_log"]].round(2).to_string(index=False))

    # ------------------------------------------------ 4) picos de test
    q = d["q"]
    qt = q[C.TEST_START:]
    peaks = []
    work = qt.copy()
    while len(peaks) < 12:
        i = work.idxmax()
        if work[i] <= 0:
            break
        peaks.append(i)
        work[i - pd.Timedelta(days=10): i + pd.Timedelta(days=10)] = 0
    prow = []
    for pk in sorted(peaks):
        r = dict(fecha_pico=pk.date(), q_obs=float(q[pk]))
        for h in C.HS:
            o = pk - pd.Timedelta(days=h)
            if o in df.index:
                for m in ("arima", "gru_qp", "lgbm", "stack_nnls"):
                    r[f"{m}_h{h}"] = float(np.exp(df.at[o, f"{m}_h{h}"]))
                lt = np.log(thr["p95"])
                rr = ev_df[(ev_df.modelo == mdl) & (ev_df.umbral == "p95") & (ev_df.h == h) & (ev_df.regla == "f2")]
                if len(rr):
                    r[f"alarma_{mdl}_h{h}"] = bool(df.at[o, f"prob_{mdl}_p95_h{h}"] >= rr.umbral_prob.iloc[0])
        prow.append(r)
    pk = pd.DataFrame(prow)
    pk.to_csv(C.RES / f"picos_test_{src}.csv", index=False)
    print("\nPicos de test (m3/s):\n", pk.round(0).to_string(index=False))

    # ------------------------------------------------ 5) error por mes y por regimen
    mrows = []
    for h in C.HS:
        for m in ("arima", "gru_qp", "lgbm", "stack_nnls"):
            e = (te[f"{m}_h{h}"] - te[f"y_h{h}"]) ** 2
            for mes, v in e.groupby(te.index.month).mean().items():
                mrows.append(dict(modelo=m, h=h, mes=mes, rmse_log=float(np.sqrt(v))))
    mm = pd.DataFrame(mrows)
    mm.to_csv(C.RES / f"error_por_mes_{src}.csv", index=False)
    piv = mm[mm.h == 3].pivot(index="modelo", columns="mes", values="rmse_log")
    fig, ax = plt.subplots(figsize=(10, 3))
    im = ax.imshow(piv.values, aspect="auto", cmap="viridis_r")
    ax.set_xticks(range(12)); ax.set_xticklabels(piv.columns); ax.set_yticks(range(len(piv))); ax.set_yticklabels(piv.index)
    for (i, j), v in np.ndenumerate(piv.values):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="w", fontsize=7)
    ax.set_title("RMSE de log(q) por mes (h=3 d, test)"); plt.colorbar(im)
    plt.tight_layout(); C.safe_savefig(fig, C.FIG / f"33_error_por_mes_{src}.png", dpi=130); plt.close(fig)
    if src == "csv":
        ms = pd.read_csv(C.ROOT / "results" / "msgarch_series_CSV_GEOGloWS.csv", index_col=0, parse_dates=True)["p_high_vol"]
        tgt1 = te.index + pd.Timedelta(days=1)
        reg = pd.Series(ms.reindex(tgt1).values > .5, index=te.index)
        rr = []
        for m in ("arima", "gru_qp", "lgbm", "stack_nnls"):
            e = (te[f"{m}_h1"] - te["y_h1"]).abs()
            rr.append(dict(modelo=m, mae_log_regimen_alto=float(e[reg].mean()), mae_log_regimen_bajo=float(e[~reg].mean()), pct_dias_alto=float(reg.mean())))
        pd.DataFrame(rr).to_csv(C.RES / "error_por_regimen_csv.csv", index=False)
        print("\nError a 1 dia por regimen MS-GARCH:\n", pd.DataFrame(rr).round(3).to_string(index=False))
    print("\nOK")


if __name__ == "__main__":
    main()

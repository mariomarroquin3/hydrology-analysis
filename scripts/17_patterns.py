"""Etapa 17: patrones en los datos (86 anios) y comparativos entre fuentes.

A  Climatologia de eventos: por decada y mes, duracion, picos, niveles de retorno, tendencias (Mann-Kendall)
B  Formas de hidrograma de las crecidas P95 (k-means) y que las distingue
C  Lluvia -> caudal: correlacion cruzada por punto de la cuenca y rezago
D  Propagacion aguas arriba -> tramo bajo: rezago por tramo (si se descargaron tramos)
E  Condiciones antecedentes: P(evento en 3 dias) segun lluvia reciente x humedad del suelo
F  Comparativo de fuentes: celdas GloFAS y tramos GEOGloWS contra el tramo bajo
G  Variabilidad entre anios: caudal anual vs lluvia anual, inicio de la epoca lluviosa
H  Anios mas dificiles de pronosticar (usa las OOF de la etapa 15)
Salida: results/v2/patrones_*.csv y figures/v2/5x_*.png
"""
import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kendalltau
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

import lempa_common as C

warnings.filterwarnings("ignore")
EXT = C.ROOT / "data" / "external" / "extra"
P = lambda name: C.RES / f"patrones_{name}.csv"


def episodes_df(q, thr, gap=3):
    ev = (q > thr).values
    out = []
    for s, e in C.episodes(ev, gap):
        seg = q.iloc[s:e + 1]
        pk = seg.idxmax()
        out.append(dict(inicio=q.index[s], fin=q.index[e], dias=e - s + 1, dias_sobre_umbral=int(ev[s:e + 1].sum()),
                        pico_fecha=pk, pico_m3s=float(seg.max()), volumen_rel=float((seg - thr).clip(lower=0).sum() / thr)))
    return pd.DataFrame(out)


def main():
    d = C.load_source("csv")
    q, y = d["q"], d["y"]
    thr95, thr99 = float(q.quantile(.95)), float(q.quantile(.99))
    summary = {}

    # ---------------------------------------------------------------- A
    ep = episodes_df(q, thr95)
    ep["anio"], ep["mes"] = ep.pico_fecha.dt.year, ep.pico_fecha.dt.month
    ep["decada"] = ep.anio // 10 * 10
    ep.to_csv(P("A_episodios_p95"), index=False)
    dec = ep.groupby("decada").agg(episodios=("dias", "size"), dias_medios=("dias", "mean"), pico_mediano=("pico_m3s", "median"),
                                  pico_max=("pico_m3s", "max"), dias_sobre_p95=("dias_sobre_umbral", "sum"))
    dec["dias_sobre_p99"] = [int((q[q.index.year // 10 * 10 == k] > thr99).sum()) for k in dec.index]
    dec.to_csv(P("A_por_decada"))
    mes = ep.groupby("mes").agg(episodios=("dias", "size"), pico_mediano=("pico_m3s", "median"), dias_medios=("dias", "mean"))
    mes.to_csv(P("A_por_mes"))
    ann = q.groupby(q.index.year).max()
    ann = ann[ann.index < 2026]
    gum_loc = ann.mean() - 0.5772 * ann.std() * np.sqrt(6) / np.pi
    gum_sc = ann.std() * np.sqrt(6) / np.pi
    rp = pd.DataFrame({"T_anios": [2, 5, 10, 25, 50, 100]})
    rp["gumbel_m3s"] = gum_loc - gum_sc * np.log(-np.log(1 - 1 / rp.T_anios))
    rp["empirico_m3s"] = [float(ann.quantile(1 - 1 / t)) if t <= len(ann) else np.nan for t in rp.T_anios]
    rp.to_csv(P("A_niveles_retorno"), index=False)
    tr = {}
    for nm, ser in (("maximo_anual", ann), ("dias_sobre_p95_por_anio", (q > thr95).groupby(q.index.year).sum()[:-1]),
                    ("caudal_medio_anual", q.groupby(q.index.year).mean()[:-1]),
                    ("caudal_medio_estiaje_nov_abr", q[q.index.month.isin([11, 12, 1, 2, 3, 4])].groupby(q[q.index.month.isin([11, 12, 1, 2, 3, 4])].index.year).mean()[1:-1])):
        tau, pv = kendalltau(ser.index, ser.values)
        slope = np.polyfit(ser.index, ser.values, 1)[0]
        tr[nm] = dict(tau=float(tau), p=float(pv), pendiente_por_anio=float(slope), media=float(ser.mean()))
    summary["A_tendencias"] = tr
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    ax[0].bar(dec.index, dec.dias_sobre_p95, width=8, color="#4c78a8", label="P95")
    ax[0].bar(dec.index, dec.dias_sobre_p99, width=5, color="#c0392b", label="P99")
    ax[0].set_title("Dias sobre umbral por decada"); ax[0].legend()
    ax[1].bar(mes.index, mes.episodios, color="#4c78a8"); ax[1].set_title("Episodios P95 por mes del pico"); ax[1].set_xticks(range(1, 13))
    ax[2].plot(ann.index, ann.values, "o-", ms=3, lw=.8, color="k")
    ax[2].plot(ann.index, np.polyval(np.polyfit(ann.index, ann.values, 1), ann.index), "r--", lw=1)
    ax[2].set_title(f"Maximo anual (tendencia tau={tr['maximo_anual']['tau']:.2f}, p={tr['maximo_anual']['p']:.2f})")
    for a_ in ax:
        a_.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); C.safe_savefig(fig, C.FIG / "50_patrones_climatologia_eventos.png", dpi=125); plt.close(fig)

    # ---------------------------------------------------------------- B
    rain = d["rain"]
    rows, shapes = [], []
    for _, r in ep.iterrows():
        pk = r.pico_fecha
        i = y.index.get_loc(pk)
        if i < 15 or i + 20 >= len(y):
            continue
        seg = y.iloc[i - 15:i + 21].values - y.iloc[i - 15]
        shapes.append(seg)
        sub = y.iloc[i - 15:i + 21]
        rise = int(np.argmax(sub.values >= np.log(thr95))) if (sub.values >= np.log(thr95)).any() else 0
        rows.append(dict(pico=pk, pico_m3s=r.pico_m3s, mes=pk.month, dur=r.dias, subida_dias=15 - rise,
                         base_prev=float(np.exp(y.iloc[i - 15])), lluvia_prev7=float(rain.iloc[i - 10:i - 3].sum()),
                         lluvia_prev3=float(rain.iloc[i - 3:i + 1].sum())))
    sh = np.array(shapes)
    ev_tab = pd.DataFrame(rows)
    km = KMeans(n_clusters=4, n_init=20, random_state=3).fit(sh)
    ev_tab["grupo"] = km.labels_
    ev_tab.to_csv(P("B_episodios_grupos"), index=False)
    g = ev_tab.groupby("grupo").agg(n=("pico", "size"), pico_mediano=("pico_m3s", "median"), dur_mediana=("dur", "median"),
                                   base_previa=("base_prev", "median"), lluvia_7d_previa=("lluvia_prev7", "median"),
                                   lluvia_3d=("lluvia_prev3", "median"), mes_mediano=("mes", "median"))
    g.to_csv(P("B_grupos_resumen"))
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    xs = np.arange(-15, 21)
    for k in range(4):
        m = sh[km.labels_ == k]
        ax[0].plot(xs, m.mean(0), lw=2, label=f"grupo {k} (n={len(m)})")
    ax[0].axvline(0, color="grey", ls=":"); ax[0].set_xlabel("dias desde el pico"); ax[0].set_ylabel("log q relativo a -15 d"); ax[0].legend(fontsize=8)
    ax[0].set_title("Hidrograma medio de crecidas P95 por grupo")
    mm = ev_tab.groupby(["grupo", "mes"]).size().unstack(fill_value=0)
    mm.T.plot(kind="bar", stacked=True, ax=ax[1], width=.8); ax[1].set_title("Mes del pico por grupo")
    for a_ in ax:
        a_.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); C.safe_savefig(fig, C.FIG / "51_patrones_hidrogramas.png", dpi=125); plt.close(fig)

    # ---------------------------------------------------------------- C
    f = EXT / "era5_extra_puntos.csv"
    if f.exists():
        e = pd.read_csv(f, parse_dates=["time"])
        pr = e.pivot_table(index="time", columns="pt", values="precipitation_sum").reindex(d.index)
        dly = y.diff()
        rows = []
        for c in pr.columns:
            lp3 = np.log1p(pr[c].fillna(0).rolling(3, min_periods=1).sum())
            cc = {f"lag{L}": float(lp3.shift(L).corr(dly)) for L in range(0, 8)}
            best = max(cc, key=lambda k: cc[k])
            rows.append(dict(punto=c, lat=float(c.split(",")[0]), lon=float(c.split(",")[1]), corr_nivel=float(np.log1p(pr[c].rolling(30, min_periods=1).sum()).corr(y)),
                             mejor_rezago=best, mejor_corr=cc[best], lluvia_anual_mm=float(pr[c].groupby(pr.index.year).sum().mean()), **cc))
        pd.DataFrame(rows).sort_values("mejor_corr", ascending=False).to_csv(P("C_lluvia_por_punto"), index=False)
        summary["C_top_puntos"] = pd.DataFrame(rows).sort_values("mejor_corr", ascending=False).head(3)[["punto", "mejor_rezago", "mejor_corr"]].to_dict("records")

    # ---------------------------------------------------------------- D / F  (tramos GEOGloWS)
    f = EXT / "geoglows_tramos_caudal.csv"
    if f.exists():
        import lempa_extra as X
        t = pd.read_csv(f, index_col=0, parse_dates=True)
        t.columns = [int(c) for c in t.columns]
        sel, allt = X.select_tributaries(t.reindex(d.index), np.log(t[X.MAIN_ID].reindex(d.index).clip(lower=0.01)) if X.MAIN_ID in t.columns else y, max_n=8)
        allt.to_csv(P("D_tramos_rezago"), index=False)
        rows = []
        for c in t.columns:
            if c == X.MAIN_ID:
                continue
            s = t[c].reindex(d.index)
            rows.append(dict(river_id=c, media=float(s.mean()), cociente_media_vs_bajo=float(s.mean() / q.mean()),
                             corr_log_nivel=float(np.log(s.clip(lower=.01)).corr(y)), p95=float(s.quantile(.95))))
        pd.DataFrame(rows).sort_values("media", ascending=False).to_csv(P("F_tramos_vs_tramo_bajo"), index=False)
    f = EXT / "glofas_rejilla.csv"
    if f.exists():
        gcl = pd.read_csv(f, parse_dates=["time"])
        rows = []
        for (la, lo), s in gcl.groupby(["cell_lat", "cell_lon"]):
            s = s.set_index("time")["glofas"]
            j = pd.concat([q, s], axis=1).dropna()
            j.columns = ["csv", "glofas"]
            if len(j) < 500 or s.mean() < 10:
                continue
            rows.append(dict(lat=la, lon=lo, media=float(s.mean()), cociente_vs_csv=float(s.mean() / j.csv.mean()),
                             corr_diaria=float(j.corr().iloc[0, 1]), corr_mensual=float(j.resample("MS").mean().corr().iloc[0, 1]),
                             p95_cociente=float(s.quantile(.95) / j.csv.quantile(.95))))
        if rows:
            pd.DataFrame(rows).sort_values("corr_diaria", ascending=False).to_csv(P("F_glofas_celdas_vs_csv"), index=False)

    # ---------------------------------------------------------------- E
    wetm = d.index.month.isin([5, 6, 7, 8, 9, 10])
    yy3 = np.r_[(y.values[3:] > np.log(thr95)).astype(float), [np.nan] * 3]
    lab = pd.Series(yy3, index=d.index)
    r3 = np.log1p(rain.rolling(3, min_periods=1).sum())
    base_f = pd.DataFrame({"r3": r3, "a": d["a"], "ev3": lab})
    fs = EXT / "era5land_suelo_presion_diario.csv"
    if fs.exists():
        s = pd.read_csv(fs, parse_dates=["time"]).groupby("time")["soil_moisture_0_to_7cm"].mean().reindex(d.index)
        base_f["suelo"] = s
    sel_ = base_f[wetm].dropna()
    sel_["r3_t"] = pd.qcut(sel_.r3, 3, labels=["lluvia baja", "media", "alta"])
    sel_["a_t"] = pd.qcut(sel_.a, 3, labels=["caudal bajo", "medio", "alto"])
    pd.crosstab(sel_.a_t, sel_.r3_t, values=sel_.ev3, aggfunc="mean").to_csv(P("E_prob_evento_caudal_x_lluvia"))
    if "suelo" in sel_:
        sel_["s_t"] = pd.qcut(sel_.suelo, 3, labels=["suelo seco", "medio", "humedo"])
        pd.crosstab(sel_.s_t, sel_.r3_t, values=sel_.ev3, aggfunc="mean").to_csv(P("E_prob_evento_suelo_x_lluvia"))
        pd.crosstab(sel_.a_t, sel_.s_t, values=sel_.ev3, aggfunc="mean").to_csv(P("E_prob_evento_caudal_x_suelo"))

    # ---------------------------------------------------------------- G
    yr_q = q.groupby(q.index.year).mean()
    yr_r = rain.groupby(rain.index.year).sum()
    gtab = pd.DataFrame({"q_medio": yr_q, "lluvia_mm": yr_r}).iloc[:-1]
    onset = {}
    sm = q.rolling(7, min_periods=1).mean()
    for yr in range(1940, 2026):
        s_ = sm[f"{yr}-04-01":f"{yr}-07-31"]
        thr_on = float(q.median())
        hit = s_[s_ > thr_on]
        onset[yr] = hit.index[0].dayofyear if len(hit) else np.nan
    gtab["inicio_lluvias_doy"] = pd.Series(onset)
    gtab.to_csv(P("G_anual"))
    summary["G_corr_q_lluvia_anual"] = float(gtab.q_medio.corr(gtab.lluvia_mm))
    tau, pv = kendalltau(gtab.index, gtab.inicio_lluvias_doy.fillna(gtab.inicio_lluvias_doy.mean()))
    summary["G_tendencia_inicio_lluvias"] = dict(tau=float(tau), p=float(pv), media_doy=float(gtab.inicio_lluvias_doy.mean()))

    # ---------------------------------------------------------------- H
    fo = C.RES / "preds_oof_csv.parquet"
    if fo.exists():
        o = pd.read_parquet(fo)
        rows = []
        for yr, gdf in o.groupby("anio"):
            r = dict(anio=int(yr), fold=int(gdf.fold.iloc[0]), q_max=float(np.exp(gdf.y_t.max())), dias_p95=int((np.exp(gdf.y_t) > thr95).sum()))
            for m in ("arima", "gru_qp", "lgbm"):
                for h in (1, 3):
                    r[f"rmse_{m}_h{h}"] = float(np.sqrt(np.mean((gdf[f"{m}_h{h}"] - gdf[f"y_h{h}"]) ** 2)))
            rows.append(r)
        ho = pd.DataFrame(rows).sort_values("rmse_lgbm_h3", ascending=False)
        ho.to_csv(P("H_anios_dificiles"), index=False)
        summary["H_peores_anios_lgbm_h3"] = ho.head(5)[["anio", "rmse_lgbm_h3", "q_max", "dias_p95"]].round(3).to_dict("records")
        summary["H_corr_rmse_vs_dias_p95"] = float(ho.rmse_lgbm_h3.corr(ho.dias_p95))
    (C.RES / "patrones_resumen.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=str))
    print("\nPor decada:\n", dec.round(1).to_string())
    print("\nNiveles de retorno:\n", rp.round(0).to_string(index=False))
    print("\nGrupos de hidrograma:\n", g.round(1).to_string())
    print("OK")


if __name__ == "__main__":
    main()

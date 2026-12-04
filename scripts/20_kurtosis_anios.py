"""Etapa 20: varianza y curtosis del caudal a traves de los anios (estiaje vs lluvias).

Estiaje = noviembre-abril; la temporada se etiqueta con el anio de abril (temporada 2007 = nov 2006 - abr 2007).
Series: cambio diario de log q (no depende de ningun modelo), anomalia de log q (clima <= 2010), caudal.
  - por temporada: varianza, curtosis en exceso, asimetria, fraccion de dias con salto |d log q| > 0.1, CV
  - tendencias: Mann-Kendall + Theil-Sen en 1941-2026 y en las ultimas 20 temporadas
  - comparacion de ventanas: 1987-2006 vs 2007-2026 (Mann-Whitney entre temporadas; razon de varianzas con IC por bootstrap de TEMPORADAS)
  - curtosis movil de 20 temporadas con IC (bootstrap de temporadas)
  - GloFAS (1997+) como segunda fuente
Salida: results/v2/kurt_anios_*.csv y figures/v2/61_kurtosis_anios.png
"""
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import lempa_common as C

warnings.filterwarnings("ignore")
rng = np.random.default_rng(21)
MIN_DAYS = 170


def season_table(d, months, label):
    y, a, q = d["y"], d["a"], d["q"]
    dl = y.diff()
    m = d.index.month
    sel = np.isin(m, months)
    yr = np.where(m >= 11, d.index.year + 1, d.index.year) if 11 in months else d.index.year
    rows = []
    for s in sorted(set(yr[sel])):
        k = sel & (yr == s)
        x = dl[k].dropna().values
        if len(x) < MIN_DAYS or (11 in months and s < 1941) or s > 2026:
            continue
        aa = a[k].values
        rows.append(dict(epoca=label, temporada=int(s), n=len(x), var_dlog=float(x.var()), sd_dlog=float(x.std()),
                         kurt_dlog=float(stats.kurtosis(x)), skew_dlog=float(stats.skew(x)),
                         saltos_frac=float(np.mean(np.abs(x) > 0.1)), mad_dlog=float(stats.median_abs_deviation(x, scale="normal")),
                         var_anom=float(aa.var()), kurt_anom=float(stats.kurtosis(aa)), q_medio=float(q[k].mean()),
                         cv_q=float(q[k].std() / q[k].mean()), q_min=float(q[k].min())))
    return pd.DataFrame(rows)


def trend(df, col, label):
    out = []
    t0, t1 = int(df.temporada.min()), int(df.temporada.max())
    for nm, sub in ((f"{t0}-{t1}", df), ("ultimas 20 temporadas", df[df.temporada >= t1 - 19]),
                    (f"{t0}-2006", df[df.temporada <= 2006])):
        if len(sub) < 8:
            continue
        tau, p = stats.kendalltau(sub.temporada, sub[col])
        ts = stats.theilslopes(sub[col], sub.temporada)
        out.append(dict(fuente=label, variable=col, periodo=nm, n_temporadas=len(sub), tau=float(tau), p_mk=float(p),
                        pendiente_theilsen=float(ts[0]), ic95_lo=float(ts[2]), ic95_hi=float(ts[3]), media=float(sub[col].mean())))
    return out


def window_compare(d, col_series, a_rng, b_rng, months, nb=1000):
    """Razon de varianzas de d log q (ventana B / ventana A) con IC por bootstrap de temporadas."""
    dl = col_series.diff()
    m = d.index.month
    yr = np.where(m >= 11, d.index.year + 1, d.index.year)
    sel = np.isin(m, months)
    per = {s: dl[sel & (yr == s)].dropna().values for s in range(a_rng[0], b_rng[1] + 1)}
    per = {s: v for s, v in per.items() if len(v) >= MIN_DAYS}
    A = [per[s] for s in per if a_rng[0] <= s <= a_rng[1]]
    B = [per[s] for s in per if b_rng[0] <= s <= b_rng[1]]
    va, vb = np.var(np.concatenate(A)), np.var(np.concatenate(B))
    rr = []
    for _ in range(nb):
        ia, ib = rng.integers(0, len(A), len(A)), rng.integers(0, len(B), len(B))
        rr.append(np.var(np.concatenate([B[i] for i in ib])) / np.var(np.concatenate([A[i] for i in ia])))
    ka, kb = stats.kurtosis(np.concatenate(A)), stats.kurtosis(np.concatenate(B))
    mw = stats.mannwhitneyu([np.var(x) for x in A], [np.var(x) for x in B])
    lev = stats.levene(np.concatenate(A), np.concatenate(B), center="median")
    return dict(var_A=float(va), var_B=float(vb), razon_B_sobre_A=float(vb / va), ic90_lo=float(np.quantile(rr, .05)), ic90_hi=float(np.quantile(rr, .95)),
                kurt_A=float(ka), kurt_B=float(kb), p_mannwhitney_temporadas=float(mw.pvalue), p_levene_diario_orientativo=float(lev.pvalue),
                temporadas_A=len(A), temporadas_B=len(B))


def rolling_kurt(d, months, width=20, nb=200):
    dl = d["y"].diff()
    m = d.index.month
    yr = np.where(m >= 11, d.index.year + 1, d.index.year)
    sel = np.isin(m, months)
    per = {s: dl[sel & (yr == s)].dropna().values for s in range(1941, 2027)}
    per = {s: v for s, v in per.items() if len(v) >= MIN_DAYS}
    ys = sorted(per)
    rows = []
    for i in range(len(ys) - width + 1):
        w = ys[i:i + width]
        x = np.concatenate([per[s] for s in w])
        ks = []
        for _ in range(nb):
            pick = rng.choice(w, width)
            ks.append(stats.kurtosis(np.concatenate([per[s] for s in pick])))
        rows.append(dict(inicio=w[0], fin=w[-1], kurt=float(stats.kurtosis(x)), lo=float(np.quantile(ks, .05)), hi=float(np.quantile(ks, .95)),
                         var=float(x.var()), saltos=float(np.mean(np.abs(x) > 0.1))))
    return pd.DataFrame(rows)


def main():
    d = C.load_source("csv")
    dry, wet = [11, 12, 1, 2, 3, 4], [5, 6, 7, 8, 9, 10]
    ts_dry = season_table(d, dry, "estiaje")
    ts_wet = season_table(d, wet, "lluvias")
    allts = pd.concat([ts_dry, ts_wet])
    allts.to_csv(C.RES / "kurt_anios_temporadas_csv.csv", index=False)

    tr = []
    for col in ("var_dlog", "kurt_dlog", "saltos_frac", "var_anom", "cv_q"):
        tr += trend(ts_dry, col, "CSV estiaje")
    for col in ("var_dlog", "kurt_dlog", "saltos_frac"):
        tr += trend(ts_wet, col, "CSV lluvias")
    # GloFAS como corroboracion
    g = C.load_source("glofas")
    ts_g = season_table(g, dry, "estiaje")
    ts_g.to_csv(C.RES / "kurt_anios_temporadas_glofas.csv", index=False)
    for col in ("var_dlog", "kurt_dlog", "saltos_frac"):
        tr += trend(ts_g, col, "GloFAS estiaje")
    trd = pd.DataFrame(tr)
    trd.to_csv(C.RES / "kurt_anios_tendencias.csv", index=False)

    cmp_rows = []
    for nm, ser, mo in (("CSV estiaje", d["y"], dry), ("CSV lluvias", d["y"], wet)):
        cmp_rows.append(dict(serie=nm, ventana_A="1987-2006", ventana_B="2007-2026", **window_compare(d, ser, (1987, 2006), (2007, 2026), mo)))
    cmp_rows.append(dict(serie="GloFAS estiaje", ventana_A="1998-2011", ventana_B="2012-2026", **window_compare(g, g["y"], (1998, 2011), (2012, 2026), dry)))
    cmpd = pd.DataFrame(cmp_rows)
    cmpd.to_csv(C.RES / "kurt_anios_ventanas.csv", index=False)

    rk = rolling_kurt(d, dry)
    rk.to_csv(C.RES / "kurt_anios_movil_estiaje.csv", index=False)
    rkw = rolling_kurt(d, wet)

    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print("Tendencias (estiaje CSV):\n", trd[trd.fuente == "CSV estiaje"][["variable", "periodo", "n_temporadas", "tau", "p_mk", "pendiente_theilsen", "media"]].round(4).to_string(index=False))
        print("\nTendencias (otras):\n", trd[trd.fuente != "CSV estiaje"][["fuente", "variable", "periodo", "tau", "p_mk"]].round(3).to_string(index=False))
        print("\nComparacion de ventanas (varianza de d log q):\n", cmpd.round(4).to_string(index=False))
        print("\nCurtosis movil 20 temporadas (estiaje), primeras/ultimas:\n", rk.iloc[[0, len(rk) // 2, -1]].round(2).to_string(index=False))
        print("\nPor temporada (estiaje), ultimas 10:\n", ts_dry.tail(10)[["temporada", "var_dlog", "kurt_dlog", "saltos_frac", "q_medio"]].round(3).to_string(index=False))

    fig, ax = plt.subplots(2, 2, figsize=(14, 8.5))
    for a_, col, ttl in ((ax[0, 0], "var_dlog", "Varianza del cambio diario de log q, estiaje"),
                         (ax[0, 1], "saltos_frac", "Fraccion de dias con salto |d log q| > 0.1, estiaje")):
        a_.plot(ts_dry.temporada, ts_dry[col], "o-", ms=3, lw=.7, color="k")
        sl = stats.theilslopes(ts_dry[col], ts_dry.temporada)
        a_.plot(ts_dry.temporada, sl[1] + sl[0] * ts_dry.temporada, "r--", lw=1.2, label="Theil-Sen 1941-2026")
        r20 = ts_dry[ts_dry.temporada >= 2007]
        sl2 = stats.theilslopes(r20[col], r20.temporada)
        a_.plot(r20.temporada, sl2[1] + sl2[0] * r20.temporada, color="#1f6f8b", lw=2, label="Theil-Sen ultimas 20")
        a_.axvspan(2006.5, 2026.5, color="#1f6f8b", alpha=.07)
        a_.set_title(ttl, fontsize=10); a_.legend(fontsize=8)
    ax[1, 0].plot(ts_dry.temporada, ts_dry.kurt_dlog, "o-", ms=3, lw=.6, color="#999", label="por temporada")
    mid = (rk.inicio + rk.fin) / 2
    ax[1, 0].plot(mid, rk["kurt"], color="#c0392b", lw=2, label="movil 20 temporadas")
    ax[1, 0].fill_between(mid, rk.lo, rk.hi, color="#c0392b", alpha=.2)
    ax[1, 0].set_yscale("symlog", linthresh=5); ax[1, 0].set_title("Curtosis en exceso de d log q, estiaje", fontsize=10); ax[1, 0].legend(fontsize=8)
    midw = (rkw.inicio + rkw.fin) / 2
    ax[1, 1].plot(mid, rk["var"], color="#c0392b", lw=2, label="estiaje (movil 20)")
    ax[1, 1].plot(midw, rkw["var"], color="#1f6f8b", lw=2, label="lluvias (movil 20)")
    ax[1, 1].set_title("Varianza de d log q: estiaje vs lluvias", fontsize=10); ax[1, 1].legend(fontsize=8)
    for a_ in ax.ravel():
        a_.spines[["top", "right"]].set_visible(False); a_.set_xlabel("temporada (anio de abril)" if a_ is not ax[1, 1] else "centro de la ventana")
    plt.tight_layout(); C.safe_savefig(fig, C.FIG / "61_kurtosis_anios.png", dpi=125); plt.close(fig)
    print("OK")


if __name__ == "__main__":
    main()

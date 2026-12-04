"""Etapa 24 (pregunta 1): ¿ha cambiado la varianza del caudal en la epoca seca en los ultimos 20 anios, y se relaciona con ENSO?

Datos: varianza/curtosis por temporada (etapa 20) + indice ONI de NOAA CPC (data/external/extra/oni.ascii.txt, anomalia de SST Nino 3.4, 1950+).
La varianza se mide con el cambio diario de log q (no depende de ningun modelo). Como la varianza depende del nivel del rio, los analisis se
repiten controlando por el caudal medio de la temporada.
  - Spearman con ONI (varias definiciones de fase) en toda la serie y en las ultimas 20 temporadas, con p ajustado (Holm)
  - clases ENSO (El Nino >= 0.5, La Nina <= -0.5) y Kruskal-Wallis
  - regresion log(var) ~ anio + ONI + ONI^2 + log(q medio): ¿persiste la tendencia al controlar ENSO?
  - ¿cambio la frecuencia de fases ENSO entre 1987-2006 y 2007-2026?
Salida: results/v2/q1_*.csv, figures/v2/73_q1_enso.png
"""
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

import lempa_common as C

warnings.filterwarnings("ignore")
SEAS = ["DJF", "JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON", "OND", "NDJ"]


def load_oni():
    o = pd.read_csv(C.ROOT / "data" / "external" / "extra" / "oni.ascii.txt", sep=r"\s+")
    o.columns = ["seas", "yr", "total", "anom"]
    return {(r.seas, int(r.yr)): float(r.anom) for r in o.itertuples()}


def holm(p):
    p = np.asarray(p)
    o = np.argsort(p)
    adj = np.empty(len(p))
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def boot_spearman(x, y, nb=2000, seed=61):
    rng = np.random.default_rng(seed)
    n = len(x)
    r = []
    for _ in range(nb):
        ix = rng.integers(0, n, n)
        r.append(stats.spearmanr(x[ix], y[ix])[0])
    return float(np.nanquantile(r, .05)), float(np.nanquantile(r, .95))


def main():
    oni = load_oni()
    ts = pd.read_csv(C.RES / "kurt_anios_temporadas_csv.csv")
    out_rows = []
    figdata = {}
    for epoca in ("estiaje", "lluvias"):
        t = ts[ts.epoca == epoca].copy().set_index("temporada")
        if epoca == "estiaje":
            defs = {"ONI otono previo (SON, anio-1)": lambda s: oni.get(("SON", s - 1)),
                    "ONI invierno (DJF, durante la temporada)": lambda s: oni.get(("DJF", s)),
                    "ONI promedio NDJ-DJF-JFM": lambda s: np.mean([oni.get(("NDJ", s - 1)), oni.get(("DJF", s)), oni.get(("JFM", s))]) if all(k in oni for k in (("NDJ", s - 1), ("DJF", s), ("JFM", s))) else None}
            phase = lambda s: oni.get(("DJF", s))
        else:
            defs = {"ONI JJA (durante)": lambda s: oni.get(("JJA", s)), "ONI ASO (durante)": lambda s: oni.get(("ASO", s)),
                    "ONI DJF previo": lambda s: oni.get(("DJF", s))}
            phase = lambda s: oni.get(("JJA", s))
        for nm, f in defs.items():
            t[nm] = [f(s) for s in t.index]
        t["fase_oni"] = [phase(s) for s in t.index]
        t["clase"] = pd.cut(t.fase_oni, [-9, -0.5, 0.5, 9], labels=["La Nina", "Neutral", "El Nino"])
        figdata[epoca] = t
        t = t[t.index >= 1951]
        for per, sub in (("1951-2026", t), ("ultimas 20", t[t.index >= t.index.max() - 19])):
            for nm in defs:
                s = sub.dropna(subset=[nm, "var_dlog", "q_medio"])
                if len(s) < 12:
                    continue
                r, p = stats.spearmanr(s[nm], s.var_dlog)
                lo, hi = boot_spearman(s[nm].values, s.var_dlog.values)
                # correlacion parcial (por rangos) controlando el caudal medio
                rx, ry, rz = stats.rankdata(s[nm]), stats.rankdata(s.var_dlog), stats.rankdata(s.q_medio)
                res_x = sm.OLS(rx, sm.add_constant(rz)).fit().resid
                res_y = sm.OLS(ry, sm.add_constant(rz)).fit().resid
                rp, pp = stats.pearsonr(res_x, res_y)
                rk, pk = stats.spearmanr(s[nm], s.kurt_dlog)
                out_rows.append(dict(epoca=epoca, periodo=per, indice=nm, n=len(s), spearman_var=float(r), p_var=float(p), ic90_lo=lo, ic90_hi=hi,
                                     parcial_control_q=float(rp), p_parcial=float(pp), spearman_curtosis=float(rk), p_curtosis=float(pk)))
    cor = pd.DataFrame(out_rows)
    cor["p_var_holm"] = holm(cor.p_var.values)
    cor["p_parcial_holm"] = holm(cor.p_parcial.values)
    cor.to_csv(C.RES / "q1_correlaciones_oni.csv", index=False)

    # clases ENSO
    krow = []
    for epoca, t in figdata.items():
        tt = t[t.index >= 1951].dropna(subset=["clase", "var_dlog"])
        grp = [g.var_dlog.values for _, g in tt.groupby("clase", observed=True)]
        kw = stats.kruskal(*grp)
        for cl, g in tt.groupby("clase", observed=True):
            krow.append(dict(epoca=epoca, clase=str(cl), n=len(g), mediana_var=float(g.var_dlog.median()), media_var=float(g.var_dlog.mean()),
                             mediana_saltos=float(g.saltos_frac.median()), mediana_curtosis=float(g.kurt_dlog.median()), p_kruskal=float(kw.pvalue)))
    kc = pd.DataFrame(krow)
    kc.to_csv(C.RES / "q1_clases_enso.csv", index=False)

    # regresion: la tendencia persiste al controlar ENSO y nivel?
    reg = []
    for epoca, t in figdata.items():
        t = t[t.index >= 1951].dropna(subset=["fase_oni"]).copy()
        t["anio"] = t.index.astype(float)
        t["lvar"] = np.log(t.var_dlog)
        t["lq"] = np.log(t.q_medio)
        t["oni"] = t.fase_oni
        t["oni2"] = t.fase_oni ** 2
        for per, sub in (("1951-2026", t), ("ultimas 20", t[t.index >= t.index.max() - 19])):
            for nm, cols in (("solo anio", ["anio"]), ("anio + nivel", ["anio", "lq"]), ("anio + nivel + ONI + ONI^2", ["anio", "lq", "oni", "oni2"])):
                X = sm.add_constant(sub[cols])
                m = sm.OLS(sub.lvar, X).fit(cov_type="HC3")
                ci = m.conf_int(alpha=0.10).loc["anio"]
                reg.append(dict(epoca=epoca, periodo=per, modelo=nm, n=len(sub), coef_anio_por_decada_en_log_var=float(m.params["anio"] * 10), ic90_lo=float(ci[0] * 10),
                                ic90_hi=float(ci[1] * 10), p_anio=float(m.pvalues["anio"]), r2=float(m.rsquared),
                                p_oni=float(m.pvalues.get("oni", np.nan)), p_oni2=float(m.pvalues.get("oni2", np.nan))))
    rg = pd.DataFrame(reg)
    rg.to_csv(C.RES / "q1_regresiones.csv", index=False)

    # frecuencia de fases ENSO: ultimas 20 vs 20 previas (DJF)
    t = figdata["estiaje"]
    A = t[(t.index >= 1987) & (t.index <= 2006)].clase.value_counts()
    B = t[(t.index >= 2007) & (t.index <= 2026)].clase.value_counts()
    tabf = pd.DataFrame({"1987-2006": A, "2007-2026": B}).fillna(0).astype(int)
    chi = stats.chi2_contingency(tabf.values)
    tabf.to_csv(C.RES / "q1_frecuencia_fases.csv")

    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print("Correlaciones (Spearman) varianza vs ONI:\n", cor[["epoca", "periodo", "indice", "n", "spearman_var", "ic90_lo", "ic90_hi", "p_var", "p_var_holm", "parcial_control_q", "p_parcial_holm", "spearman_curtosis"]].round(3).to_string(index=False))
        print("\nClases ENSO:\n", kc.round(4).to_string(index=False))
        print("\nRegresiones log(var) ~ anio (+ controles):\n", rg[["epoca", "periodo", "modelo", "n", "coef_anio_por_decada_en_log_var", "ic90_lo", "ic90_hi", "p_anio", "p_oni", "p_oni2", "r2"]].round(3).to_string(index=False))
        print("\nFrecuencia de fases ENSO (DJF) 1987-2006 vs 2007-2026:\n", tabf.to_string(), f"\nchi2 p = {chi[1]:.3f}")

    fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))
    td = figdata["estiaje"]
    td = td[td.index >= 1951]
    cmap = {"La Nina": "#1f6f8b", "Neutral": "#999999", "El Nino": "#c0392b"}
    for cl, g in td.groupby("clase", observed=True):
        ax[0, 0].scatter(g.fase_oni, g.var_dlog, s=22, color=cmap[str(cl)], label=str(cl))
    last = td[td.index >= 2007]
    ax[0, 0].scatter(last.fase_oni, last.var_dlog, s=70, facecolors="none", edgecolors="k", label="ultimas 20")
    ax[0, 0].set_xlabel("ONI de DJF"); ax[0, 0].set_ylabel("varianza de d log q, estiaje"); ax[0, 0].legend(fontsize=7); ax[0, 0].set_title("Estiaje: varianza vs ONI", fontsize=10)
    data = [g.var_dlog.values for _, g in td.groupby("clase", observed=True)]
    ax[0, 1].boxplot(data, tick_labels=[str(k) for k, _ in td.groupby("clase", observed=True)], showfliers=False)
    ax[0, 1].set_title("Estiaje: varianza por fase ENSO", fontsize=10)
    ax[0, 2].plot(td.index, td.var_dlog / td.var_dlog.mean(), "k-", lw=.7, label="varianza estiaje (relativa)")
    ax2 = ax[0, 2].twinx()
    ax2.bar(td.index, td.fase_oni, color=[cmap[str(c)] if isinstance(c, str) or c == c else "w" for c in td.clase], alpha=.35)
    ax[0, 2].set_title("Varianza del estiaje y ONI (DJF)", fontsize=10)
    tw = figdata["lluvias"]
    tw = tw[tw.index >= 1951]
    for cl, g in tw.groupby("clase", observed=True):
        ax[1, 0].scatter(g.fase_oni, g.var_dlog, s=22, color=cmap[str(cl)], label=str(cl))
    ax[1, 0].set_xlabel("ONI de JJA"); ax[1, 0].set_ylabel("varianza de d log q, lluvias"); ax[1, 0].set_title("Lluvias: varianza vs ONI", fontsize=10)
    sub = rg[(rg.modelo == "solo anio") | (rg.modelo == "anio + nivel + ONI + ONI^2")]
    for k, (ep, per) in enumerate((("estiaje", "1951-2026"), ("estiaje", "ultimas 20"), ("lluvias", "1951-2026"), ("lluvias", "ultimas 20"))):
        for j, mdl in enumerate(("solo anio", "anio + nivel + ONI + ONI^2")):
            r = sub[(sub.epoca == ep) & (sub.periodo == per) & (sub.modelo == mdl)].iloc[0]
            ax[1, 1].errorbar(k + (j - 0.5) * 0.25, r.coef_anio_por_decada_en_log_var, yerr=[[r.coef_anio_por_decada_en_log_var - r.ic90_lo], [r.ic90_hi - r.coef_anio_por_decada_en_log_var]],
                              fmt="o", color=["k", "#c0392b"][j], capsize=3, label=mdl if k == 0 else None)
    ax[1, 1].axhline(0, color="grey", lw=.7); ax[1, 1].set_xticks(range(4)); ax[1, 1].set_xticklabels(["estiaje\n1951-2026", "estiaje\núltimas 20", "lluvias\n1951-2026", "lluvias\núltimas 20"], fontsize=8)
    ax[1, 1].set_title("Cambio por decada en log(varianza), IC 90%", fontsize=10); ax[1, 1].legend(fontsize=7)
    ax[1, 2].axis("off")
    for a_ in ax.ravel()[:5]:
        a_.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); C.safe_savefig(fig, C.FIG / "73_q1_enso.png", dpi=125); plt.close(fig)
    print("OK")


if __name__ == "__main__":
    main()

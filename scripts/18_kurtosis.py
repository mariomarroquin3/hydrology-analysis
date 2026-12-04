"""Etapa 18: curtosis, asimetria y colas pesadas.

Para cada serie: asimetria, curtosis en exceso (Fisher; 0 = normal), prueba de curtosis de D'Agostino (scipy.kurtosistest),
Jarque-Bera, e IC 90% por bootstrap de BLOQUES de 30 dias (las pruebas clasicas suponen datos independientes y estas series
no lo son, asi que el IC por bloques es la referencia; los p-valores clasicos son solo orientativos).
Series: q, log q, anomalia, cambio diario de log q, residuo ARIMA (CSV y GloFAS), residuo estandarizado por MS-GARCH,
residuo estandarizado por sigma mensual, lluvia. Desgloses por epoca, mes y decada. Indice de cola (Hill) de q y del residuo.
Salida: results/v2/curtosis_*.csv y figures/v2/60_curtosis.png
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
R0 = C.ROOT / "results"
NB, BL = 400, 30


def block_ci(x, rng):
    x = np.asarray(x)
    n = len(x)
    nb = int(np.ceil(n / BL))
    ks = []
    for _ in range(NB):
        st = rng.integers(0, n - BL, nb)
        ks.append(stats.kurtosis(np.concatenate([x[s:s + BL] for s in st])[:n]))
    return float(np.quantile(ks, .05)), float(np.quantile(ks, .95))


def summarize(name, s, rng, ci=True):
    x = pd.Series(s).replace([np.inf, -np.inf], np.nan).dropna().values
    if len(x) < 50:
        return None
    k = stats.kurtosis(x)
    z, pk = stats.kurtosistest(x)
    jb, pjb = stats.jarque_bera(x)
    lo, hi = block_ci(x, rng) if ci else (np.nan, np.nan)
    return dict(serie=name, n=len(x), media=float(x.mean()), sd=float(x.std()), asimetria=float(stats.skew(x)), curtosis_exceso=float(k),
                ic90_lo=lo, ic90_hi=hi, z_curtosis=float(z), p_curtosis_iid=float(pk), jarque_bera=float(jb), p_jb_iid=float(pjb),
                min=float(x.min()), max=float(x.max()))


def hill(x, frac=0.05):
    x = np.sort(np.asarray(x)[np.asarray(x) > 0])[::-1]
    k = max(int(len(x) * frac), 20)
    return float(1.0 / np.mean(np.log(x[:k] / x[k])))


def main():
    rng = np.random.default_rng(9)
    d = C.load_source("csv")
    q, y, a = d["q"], d["y"], d["a"]
    dl = y.diff()
    rc = pd.read_csv(R0 / "arima_resid_csv.csv", index_col=0, parse_dates=True)["resid"].iloc[5:]
    rg = pd.read_csv(R0 / "arima_resid_glofas.csv", index_col=0, parse_dates=True)["resid"].iloc[5:]
    ms = pd.read_csv(R0 / "msgarch_series_CSV_GEOGloWS.csv", index_col=0, parse_dates=True)
    msg = pd.read_csv(R0 / "msgarch_series_GloFAS.csv", index_col=0, parse_dates=True)
    z_ms = (rc.reindex(ms.index) / ms["sd_msgarch"]).dropna()
    z_msg = (rg.reindex(msg.index) / msg["sd_msgarch"]).dropna()
    mon_sd = rc.groupby(rc.index.month).transform("std")
    z_mon = rc / mon_sd
    mon_sd_g = rg.groupby(rg.index.month).transform("std")
    z_mon_g = rg / mon_sd_g
    series = {
        "q (m3/s) CSV": q, "log q CSV": y, "anomalia log q CSV": a, "cambio diario log q CSV": dl,
        "residuo ARIMA CSV": rc, "residuo ARIMA CSV / sigma mensual": z_mon, "residuo ARIMA CSV / sd MS-GARCH (1997+)": z_ms,
        "residuo ARIMA GloFAS": rg, "residuo ARIMA GloFAS / sigma mensual": z_mon_g, "residuo ARIMA GloFAS / sd MS-GARCH": z_msg,
        "lluvia ERA5 (mm/dia)": d["rain"], "log1p lluvia ERA5": np.log1p(d["rain"]),
    }
    rows = [summarize(k, v, rng) for k, v in series.items()]
    tab = pd.DataFrame([r for r in rows if r])
    tab.to_csv(C.RES / "curtosis_resumen.csv", index=False)

    # desgloses del residuo ARIMA y del cambio diario
    wet = lambda idx: idx.month.isin([5, 6, 7, 8, 9, 10])
    rows = []
    for nm, s in (("residuo ARIMA CSV", rc), ("cambio diario log q CSV", dl.dropna()), ("residuo ARIMA GloFAS", rg)):
        for lab, key in (("epoca", np.where(wet(s.index), "lluvias (may-oct)", "estiaje (nov-abr)")), ("mes", s.index.month.values),
                         ("decada", (s.index.year // 10 * 10).values)):
            for v in np.unique(key):
                r = summarize(nm, s[key == v], rng, ci=False)
                if r:
                    rows.append(dict(agrupacion=lab, valor=str(v), **r))
    br = pd.DataFrame(rows)
    br.to_csv(C.RES / "curtosis_desgloses.csv", index=False)

    # curtosis por anio (variabilidad temporal) y su relacion con el maximo anual
    yr = pd.DataFrame({"curt_resid": rc.groupby(rc.index.year).apply(stats.kurtosis),
                       "curt_dlog": dl.dropna().groupby(dl.dropna().index.year).apply(stats.kurtosis),
                       "q_max": q.groupby(q.index.year).max()}).dropna()
    yr.to_csv(C.RES / "curtosis_por_anio.csv")

    # colas: Hill sobre q y sobre |residuo|
    tails = dict(hill_alpha_q_top5=hill(q.values), hill_alpha_resid_pos_top5=hill(rc[rc > 0].values),
                 hill_alpha_resid_neg_top5=hill((-rc[rc < 0]).values), hill_alpha_dlog_pos_top5=hill(dl[dl > 0].dropna().values),
                 hill_alpha_dlog_neg_top5=hill((-dl[dl < 0]).dropna().values))
    pd.Series(tails).to_csv(C.RES / "curtosis_colas_hill.csv", header=["valor"])

    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(tab[["serie", "n", "asimetria", "curtosis_exceso", "ic90_lo", "ic90_hi", "z_curtosis", "p_jb_iid"]].round(3).to_string(index=False))
        print("\nResiduo ARIMA CSV por epoca / decada:")
        print(br[(br.serie == "residuo ARIMA CSV") & br.agrupacion.isin(["epoca", "decada"])][["agrupacion", "valor", "n", "asimetria", "curtosis_exceso"]].round(2).to_string(index=False))
        print("\nResiduo ARIMA CSV por mes:")
        print(br[(br.serie == "residuo ARIMA CSV") & (br.agrupacion == "mes")][["valor", "sd", "asimetria", "curtosis_exceso"]].round(2).to_string(index=False))
        print("\nIndices de cola (Hill, alfa menor = cola mas pesada):", {k: round(v, 2) for k, v in tails.items()})
        print("\nCurtosis anual del residuo: mediana", round(yr.curt_resid.median(), 2), " corr con maximo anual:", round(yr.curt_resid.corr(np.log(yr.q_max)), 2))

    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    for a_, (nm, s) in zip(ax[0], (("residuo ARIMA CSV", rc), ("residuo / sigma mensual", z_mon), ("residuo / sd MS-GARCH", z_ms))):
        x = ((s - s.mean()) / s.std()).dropna().values
        a_.hist(x, bins=200, range=(-8, 8), density=True, color="#4c78a8", alpha=.75)
        g = np.linspace(-8, 8, 400)
        a_.plot(g, stats.norm.pdf(g), "k", lw=1, label="normal")
        nu = stats.t.fit(x, floc=0)[0]
        a_.plot(g, stats.t.pdf(g, nu, scale=np.sqrt((nu - 2) / nu) if nu > 2 else 1), "r--", lw=1, label=f"t (nu={nu:.1f})")
        a_.set_yscale("log"); a_.set_ylim(1e-5, 1); a_.legend(fontsize=8)
        a_.set_title(f"{nm}: curtosis exceso {stats.kurtosis(x):.1f}", fontsize=10)
    stats.probplot(((rc - rc.mean()) / rc.std()).values, dist="norm", plot=ax[1, 0]); ax[1, 0].set_title("QQ residuo ARIMA CSV", fontsize=10)
    ax[1, 1].plot(yr.index, yr.curt_resid, "o-", ms=3, lw=.8, color="k"); ax[1, 1].axhline(0, color="grey", lw=.6)
    ax[1, 1].set_title("Curtosis en exceso del residuo, por anio", fontsize=10)
    m = br[(br.serie == "residuo ARIMA CSV") & (br.agrupacion == "mes")]
    ax[1, 2].bar(m.valor.astype(int), m.curtosis_exceso, color="#c0392b"); ax[1, 2].set_title("Curtosis en exceso por mes (residuo CSV)", fontsize=10)
    ax[1, 2].set_xticks(range(1, 13))
    for a_ in ax.ravel():
        a_.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); C.safe_savefig(fig, C.FIG / "60_curtosis.png", dpi=125); plt.close(fig)
    print("OK")


if __name__ == "__main__":
    main()

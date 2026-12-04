"""Porcentaje de dias en regimen alto del MS-GARCH por anio, para ver si las epocas (lluvias/estiaje) cambian en el tiempo.
Parametros del MS-GARCH ya estimados (04_msgarch.py, train 1997-2015); aqui solo se filtra el residuo ARIMA.
Descriptivo: usa todo el periodo, no mide capacidad predictiva. Solo el CSV de GEOGloWS."""
import importlib.util, json, time
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from scipy.stats import theilslopes, kendalltau

ROOT = Path(__file__).resolve().parents[1]; RES, FIG = ROOT / "results", ROOT / "figures"
s = importlib.util.spec_from_file_location("msg", ROOT / "scripts/04_msgarch.py"); msg = importlib.util.module_from_spec(s); s.loader.exec_module(msg)
G = json.load(open(RES / "msgarch_results.json"))

def prob_alta(tag, f, start):
    r = pd.read_csv(RES / f, index_col=0, parse_dates=True)["resid"]
    r = r[start:] if start else r
    J = G[tag]; M = J["msgarch"]; lo, hi = M["regime_low"], M["regime_high"]
    e = (r / J["scale_sd"]).values.astype(float)
    w = np.array([lo["omega"], hi["omega"]]); al = np.array([lo["alpha"], hi["alpha"]]); be = np.array([lo["beta"], hi["beta"]])
    xi = msg._filter(e, w, al, be, M["nu"], lo["p_stay"], hi["p_stay"], 2)[1]
    return pd.Series(xi[:, 1], index=r.index)

series = {"CSV GEOGloWS": prob_alta("CSV_GEOGloWS", "arima_resid_csv.csv", None)}
out, rows = {}, []
fig, ax = plt.subplots(2, 1, figsize=(8.5, 8.5), gridspec_kw=dict(height_ratios=[1, 1.1]))
cols = {"CSV GEOGloWS": "#1f6f8b"}
for j, (nm, p) in enumerate(series.items()):
    hi = p > .5; yr = hi.groupby(p.index.year)
    wet = p.index.month.isin(range(5, 11))
    A = pd.DataFrame({"todo": hi.groupby(p.index.year).mean() * 100,
                      "lluvias": hi[wet].groupby(p.index[wet].year).mean() * 100,
                      "estiaje": hi[~wet].groupby(p.index[~wet].year).mean() * 100})
    A = A[A.index.map(lambda y: (p.index.year == y).sum() >= 360)]            # solo anios completos
    A.to_csv(RES / f"regimen_alto_por_anio_{nm.split()[0]}.csv")
    a = ax[0]
    a.plot(A.index, A.todo, color="k", lw=1.3, label="todo el año"); a.plot(A.index, A.lluvias, color=cols[nm], lw=1, label="mayo–oct"); a.plot(A.index, A.estiaje, color="#888", lw=1, label="nov–abr")
    for c, colr in (("todo", "k"), ("lluvias", cols[nm]), ("estiaje", "#888")):
        sl = theilslopes(A[c].values, A.index.values); tau, pv = kendalltau(A.index.values, A[c].values)
        a.plot(A.index, sl[1] + sl[0] * A.index.values, ls="--", color=colr, lw=.8)
        rows.append(dict(fuente=nm, serie=c, desde=int(A.index.min()), hasta=int(A.index.max()), pendiente_pp_por_decada=float(sl[0] * 10), tau=float(tau), p=float(pv), media=float(A[c].mean())))
    a.axvline(2015.5, color="r", ls=":", lw=.8); a.set_ylim(0, 100); a.set_ylabel("% de días en régimen alto")
    a.set_title(f"{nm}: régimen alto por año ({A.index.min()}–{A.index.max()})", fontsize=10); a.legend(fontsize=8, ncol=3, loc="lower center")
    a.spines[["top", "right"]].set_visible(False)
    H = p.groupby([p.index.year, p.index.month]).mean().unstack(); H = H.loc[A.index]
    im = ax[1].imshow(H.values.T, aspect="auto", cmap="Blues", vmin=0, vmax=1, extent=[A.index.min() - .5, A.index.max() + .5, 12.5, .5])
    ax[1].set_yticks(range(1, 13)); ax[1].set_ylabel("mes"); ax[1].set_title("P(régimen alto) media por año y mes", fontsize=10)
    ax[1].axvline(2015.5, color="r", ls=":", lw=.8)
plt.colorbar(im, ax=ax[1], shrink=.8, label="probabilidad")
for i in range(6):
    try: plt.savefig(FIG / "11_regimen_por_anio.png", dpi=130, bbox_inches="tight"); break
    except OSError: time.sleep(1.5)
pd.DataFrame(rows).to_csv(RES / "regimen_alto_tendencias.csv", index=False)
print(pd.DataFrame(rows).round(3).to_string(index=False))
for nm in series:
    A = pd.read_csv(RES / f"regimen_alto_por_anio_{nm.split()[0]}.csv", index_col=0)
    A["dec"] = (A.index // 10) * 10; print(nm); print(A.groupby("dec")[["todo", "lluvias", "estiaje"]].mean().round(1).to_string())

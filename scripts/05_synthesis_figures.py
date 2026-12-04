"""Figuras de sintesis para sacar conclusiones (solo el CSV de GEOGloWS y la lluvia ERA5)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _safe_savefig(path, **kw):
    """Reintenta: en carpetas sincronizadas/protegidas de Windows el guardado falla de forma intermitente (Errno 22)."""
    import time
    for i in range(6):
        try:
            import matplotlib.pyplot as _p; _p.savefig(path, **kw); return
        except OSError:
            time.sleep(1.5)
    raise OSError(f"no se pudo guardar {path}")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
C = {"csv": "#1f6f8b", "arima": "#4c78a8", "gru": "#c0392b", "gru0": "#e8a09a", "pers": "#999999", "clim": "#cccccc"}

df = pd.read_csv(RES / "dataset_unificado_diario.csv", index_col=0, parse_dates=True)
m = json.load(open(RES / "arima_gru_metrics.json"))
g = json.load(open(RES / "msgarch_results.json"))
q = df.q_csv.dropna()

# ---- Fig 5: panorama del caudal
fig = plt.figure(figsize=(13, 9))
gs = fig.add_gridspec(3, 2, height_ratios=[1.1, 1, 1])
ax = fig.add_subplot(gs[0, :])
ax.plot(q.index, q.values, lw=.3, color=C["csv"])
ax.set_yscale("log"); ax.set_ylabel("m³/s (log)")
ax.set_title("Caudal diario del bajo Lempa 1940–2026 (CSV GEOGloWS) y mayores crecidas", pad=22)
for d, lab in [("1969-09-07", "1969"), ("1998-11-01", "Mitch 1998"), ("2008-10-20", "2008"), ("2011-10-18", "12E 2011"), ("2020-06-02", "Amanda 2020")]:
    v = q[pd.Timestamp(d) - pd.Timedelta(days=10): pd.Timestamp(d) + pd.Timedelta(days=10)].max()
    ax.annotate(lab, (pd.Timestamp(d), v), xytext=(0, 14), textcoords="offset points", ha="center", fontsize=8, arrowprops=dict(arrowstyle="-", lw=.6))
ax = fig.add_subplot(gs[1, 0])
cl = q.groupby(q.index.month).mean()
ax.plot(cl.index, cl.values, "o-", color=C["csv"])
ax.set_xticks(range(1, 13)); ax.set_xlabel("mes"); ax.set_ylabel("m³/s"); ax.set_title("Ciclo estacional medio del CSV (1940–2026)")
ax = fig.add_subplot(gs[1, 1])
ann = q.resample("YE").mean().iloc[:-1]; ann.index = ann.index.year
ax.bar(ann.index, ann.values, color=C["csv"], width=.8)
z = np.polyfit(ann.index, ann.values, 1); ax.plot(ann.index, np.polyval(z, ann.index), "k--", lw=1)
ax.set_title(f"Caudal medio anual (tendencia {z[0]:+.2f} m³/s por año)"); ax.set_ylabel("m³/s")
ax = fig.add_subplot(gs[2, 0])
mm = df[["q_csv", "era5_prec"]].dropna().resample("MS").agg({"q_csv": "mean", "era5_prec": "sum"})
ax.scatter(mm.era5_prec, mm.q_csv, s=6, alpha=.5, color=C["csv"]); ax.set_yscale("log")
ax.set_xlabel("lluvia ERA5 mensual, promedio de 5 puntos (mm)"); ax.set_ylabel("caudal mensual del CSV (m³/s, log)")
ax.set_title(f"Caudal vs lluvia mensual: correlación de rangos {mm.corr(method='spearman').iloc[0, 1]:.2f}")
ax = fig.add_subplot(gs[2, 1])
cc = pd.read_csv(RES / "crosscorr_q_vs_era5_prec.csv")
for w, d in cc.groupby("win"): ax.plot(d.lag, d["corr"], label=f"lluvia acum. {w} d")
ax.set_xlabel("rezago lluvia → caudal (días)"); ax.set_ylabel("correlación"); ax.legend(fontsize=8)
ax.set_title("Respuesta del caudal a la lluvia ERA5 de la cuenca")
plt.tight_layout(); _safe_savefig(FIG / "05_panorama.png", dpi=130); plt.close()

# ---- Fig 6: modelos
def pick(d, key): return [d[key][str(h)]["rmse_log"] for h in (1, 3, 7)]
def nse(d, key): return [d[key][str(h)]["nse"] for h in (1, 3, 7)]
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
ar = [k for k in m["csv"] if k.startswith("ARIMA")][0]
labels = [("climatologia", "Climatología", C["clim"]), ("persistencia", "Persistencia", C["pers"]), (ar, "ARIMA", C["arima"]), ("GRU_caudal", "GRU caudal", C["gru0"]), ("GRU_caudal_lluvia", "GRU + lluvia", C["gru"])]
w = .16
for i, (k, l, c) in enumerate(labels):
    ax[0].bar(np.arange(3) + i * w, pick(m["csv"], k), w, color=c, label=l)
ax[0].set_xticks(np.arange(3) + 2 * w); ax[0].set_xticklabels(["1 día", "3 días", "7 días"]); ax[0].set_ylabel("RMSE de log(q)  (menor = mejor)")
ax[0].set_title("CSV GEOGloWS: error por horizonte (test 2016–26)"); ax[0].legend(fontsize=7)
for i, (k, l, c) in enumerate(labels):
    ax[1].bar(np.arange(3) + i * w, nse(m["csv"], k), w, color=c)
ax[1].axhline(0, color="k", lw=.6); ax[1].set_xticks(np.arange(3) + 2 * w); ax[1].set_xticklabels(["1 día", "3 días", "7 días"])
ax[1].set_ylabel("NSE en m³/s (mayor = mejor)"); ax[1].set_title("CSV: eficiencia en caudal (crecidas pesan más)")
plt.tight_layout(); _safe_savefig(FIG / "06_modelos_resumen.png", dpi=130); plt.close()

# ---- Fig 7: regimenes MS-GARCH
sc = pd.read_csv(RES / "msgarch_series_CSV_GEOGloWS.csv", index_col=0, parse_dates=True)
fig = plt.figure(figsize=(13, 9.5))
gs = fig.add_gridspec(3, 2)
ax = fig.add_subplot(gs[0, :])
ax.plot(sc.index, np.log(q.reindex(sc.index)), lw=.3, color="k")
ax2 = ax.twinx(); ax2.fill_between(sc.index, sc.p_high_vol, color=C["gru"], alpha=.25, lw=0); ax2.set_ylim(0, 1); ax2.set_ylabel("P(régimen alto)")
ax.set_ylabel("log q"); ax.set_title("CSV: régimen de alta volatilidad (rojo) sobre log(caudal)")
ax = fig.add_subplot(gs[1, :])
mp = sc.p_high_vol.groupby(sc.index.month).mean()
ax.bar(mp.index, mp.values, color=C["csv"]); ax.set_xticks(range(1, 13)); ax.set_ylim(0, 1)
ax.set_title("CSV GEOGloWS: P(régimen alto) por mes"); ax.set_xlabel("mes")
ax = fig.add_subplot(gs[2, 0])
ev = g["CSV_GEOGloWS"]["P_regimen_alto_en_eventos"]
names = list(ev); x = np.arange(len(names))
ax.barh(x, [ev[n] for n in names], .5, color=C["csv"])
ax.set_yticks(x); ax.set_yticklabels(names, fontsize=8); ax.invert_yaxis(); ax.set_xlim(0, 1)
ax.set_title("P(régimen alto) durante eventos extremos")
ax = fig.add_subplot(gs[2, 1])
oos = ["logscore_const", "logscore_garch", "logscore_msgarch"]
gain = lambda s: [g[s]["out_of_sample"][k] - g[s]["out_of_sample"]["logscore_const"] for k in oos[1:]]
ax.bar(np.arange(2), gain("CSV_GEOGloWS"), .5, color=C["csv"])
ax.set_xticks(range(2)); ax.set_xticklabels(["GARCH(1,1)", "MS-GARCH (2 reg.)"]); ax.set_ylabel("ganancia de log-score vs σ constante")
ax.set_title("Fuera de muestra (2016–26): ¿modelar la volatilidad ayuda?")
plt.tight_layout(); _safe_savefig(FIG / "07_msgarch_regimenes.png", dpi=130); plt.close()

# ---- Fig 8: zoom Mitch y Eta/Iota en la volatilidad
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for a_, (t0, t1, ttl) in zip(ax, [("1998-09-15", "1998-12-15", "Mitch 1998"), ("2020-10-15", "2020-12-15", "Eta/Iota 2020")]):
    s = sc[t0:t1]; qq = q[t0:t1]
    a_.plot(qq.index, qq.values, color="k", lw=1.2); a_.set_ylabel("m³/s"); a_.set_title(f"{ttl}: caudal (negro) y σ condicional")
    b = a_.twinx(); b.plot(s.index, s.sd_garch, color=C["arima"], lw=1, label="GARCH"); b.plot(s.index, s.sd_msgarch, color=C["gru"], lw=1, label="MS-GARCH"); b.legend(fontsize=8, loc="upper right")
plt.tight_layout(); _safe_savefig(FIG / "08_zoom_eventos.png", dpi=130); plt.close()
print("ok")

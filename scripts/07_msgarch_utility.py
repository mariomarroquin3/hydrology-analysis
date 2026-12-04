"""¿Sirvio el MS-GARCH? Se compara contra alternativas mas simples fuera de muestra (2016+).

Modelos de volatilidad del residuo ARIMA a 1 dia:
  1. sigma constante
  2. GARCH(1,1)-t
  3. GARCH estacional: varianza por mes del anio (calendario, estimada en train) x GARCH(1,1)-t sobre el residuo reescalado
  4. MS-GARCH de 2 regimenes (parametros ya estimados en 04_msgarch.py, se reconstruyen desde el JSON)
Metricas: log-score, cobertura 90% (total, mayo-octubre, noviembre-abril), ancho medio del intervalo e
interval score de Gneiting-Raftery (menor es mejor; penaliza ancho y fallos).
"""
import importlib.util
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import t as student

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
spec = importlib.util.spec_from_file_location("msg", ROOT / "scripts" / "04_msgarch.py")
msg = importlib.util.module_from_spec(spec); spec.loader.exec_module(msg)
TRAIN_END = pd.Timestamp("2015-12-31")
ALPHA = 0.10
g = json.load(open(RES / "msgarch_results.json"))


def garch_h(e, w, a, b, nu):
    return msg._filter(e, np.array([w, w]), np.array([a, a]), np.array([b, b]), nu, 0.5, 0.5, 2)[2][:, 0]


def zq(nu): return student.ppf(1 - ALPHA / 2, nu) * np.sqrt((nu - 2) / nu)


def mix_halfwidth(h, pred, nu):
    lo, hi = np.zeros(len(h)), np.full(len(h), 60.0)
    s = np.sqrt(h * (nu - 2) / nu)
    for _ in range(45):
        mid = (lo + hi) / 2
        c = (pred * (student.cdf(mid[:, None] / s, nu) - student.cdf(-mid[:, None] / s, nu))).sum(axis=1)
        lo = np.where(c < 1 - ALPHA, mid, lo); hi = np.where(c >= 1 - ALPHA, mid, hi)
    return (lo + hi) / 2


def score(name, e, half, ls, wet, sd):
    cov = np.abs(e) < half
    iscore = 2 * half + (2 / ALPHA) * np.maximum(np.abs(e) - half, 0)      # intervalo simetrico centrado en 0
    return dict(modelo=name, logscore=float(ls), cover=float(cov.mean()), cover_humeda=float(cov[wet].mean()), cover_seca=float(cov[~wet].mean()),
                ancho_medio_log=float((2 * half * sd).mean()), interval_score=float((iscore * sd).mean()))


def run(tag, resid):
    J = g[tag]; sd = J["scale_sd"]
    e = (resid / sd).values.astype(np.float64); idx = resid.index
    ntr = int((idx <= TRAIN_END).sum()); te = slice(ntr, None); etr, ete = e[:ntr], e[te]
    wet = idx[te].month.isin([5, 6, 7, 8, 9, 10])

    # constante
    nug = J["garch"]["nu"]; var0 = etr.var()
    l0 = msg.tpdf_logscore(ete, var0, nug); ls0 = l0.mean(); half0 = np.full(len(ete), zq(nug) * np.sqrt(var0))
    # GARCH
    hg = garch_h(e, J["garch"]["omega"], J["garch"]["alpha"], J["garch"]["beta"], nug)[te]
    lg_ = msg.tpdf_logscore(ete, hg, nug); lsg = lg_.mean(); halfg = zq(nug) * np.sqrt(hg)
    # GARCH estacional (varianza por mes del anio estimada en train)
    mon = idx.month.values
    cm = np.array([np.mean(etr[mon[:ntr] == m] ** 2) for m in range(1, 13)])
    z = e / np.sqrt(cm[mon - 1])
    r = minimize(msg.nll_g, np.array([-3.0, 2.5, -1.5, 1.5]), args=(z[:ntr],), method="L-BFGS-B")
    from scipy.special import expit
    wz, rho, u, nuz = np.exp(r.x[0]), expit(r.x[1]) * 0.9999, expit(r.x[2]), 2.2 + np.exp(r.x[3])
    hz = garch_h(z, wz, rho * u, rho * (1 - u), nuz)
    hs = (cm[mon - 1] * hz)[te]
    lsd = msg.tpdf_logscore(ete, hs, nuz); lss = lsd.mean(); halfs = zq(nuz) * np.sqrt(hs)
    # MS-GARCH reconstruido desde el JSON
    M = J["msgarch"]; lo, hi = M["regime_low"], M["regime_high"]
    w = np.array([lo["omega"], hi["omega"]]); al = np.array([lo["alpha"], hi["alpha"]]); be = np.array([lo["beta"], hi["beta"]])
    _, xi, hk, pred = msg._filter(e, w, al, be, M["nu"], lo["p_stay"], hi["p_stay"], 2)
    comp = np.stack([np.exp(msg.tpdf_logscore(ete, hk[te][:, k], M["nu"])) for k in range(2)], axis=1)
    lm_ = np.log((pred[te] * comp).sum(axis=1) + 1e-300); lsm = lm_.mean()
    halfm = mix_halfwidth(hk[te], pred[te], M["nu"])

    # validacion de la reconstruccion contra lo ya reportado
    chk = dict(logscore_garch_json=J["out_of_sample"]["logscore_garch"], logscore_garch_aqui=float(lsg),
               logscore_ms_json=J["out_of_sample"]["logscore_msgarch"], logscore_ms_aqui=float(lsm))
    rows = [score("σ constante", ete, half0, ls0, wet, sd), score("GARCH(1,1)", ete, halfg, lsg, wet, sd),
            score("GARCH estacional (mes)", ete, halfs, lss, wet, sd), score("MS-GARCH 2 reg.", ete, halfm, lsm, wet, sd)]
    def dm(d, L=20):
        d = d - 0.0; n = len(d); mu = d.mean(); dc = d - mu
        v = dc @ dc / n + 2 * sum((1 - k / (L + 1)) * (dc[k:] @ dc[:-k]) / n for k in range(1, L + 1))
        return dict(dif_media=float(mu), estadistico=float(mu / np.sqrt(v / n)))
    dmt = dict(ms_vs_garch=dm(lm_ - lg_), ms_vs_estacional=dm(lm_ - lsd), estacional_vs_garch=dm(lsd - lg_))
    return dict(n_test=int(len(ete)), check=chk, filas=rows, nu_estacional=float(nuz), dm=dmt)


out = {}
for tag, f, start in (("CSV_GEOGloWS", "arima_resid_csv.csv", "1997"),):
    r = pd.read_csv(RES / f, index_col=0, parse_dates=True)["resid"]
    if start: r = r[start:]
    out[tag] = run(tag, r)
    print(tag, out[tag]["check"]); print("DM:", json.dumps(out[tag]["dm"]))
    print(pd.DataFrame(out[tag]["filas"]).round(3).to_string(index=False))
json.dump(out, open(RES / "msgarch_utility.json", "w"), indent=2)

# ---------- figura ----------
cols = ["#999999", "#4c78a8", "#e8a33d", "#c0392b"]
fig, axs = plt.subplots(1, 3, figsize=(13, 4.2))
for r_i, (tag, lab) in enumerate((("CSV_GEOGloWS", "CSV GEOGloWS"),)):
    rows = out[tag]["filas"]; names = [r["modelo"].replace("GARCH estacional (mes)", "GARCH estac.").replace("MS-GARCH 2 reg.", "MS-GARCH") for r in rows]
    x = np.arange(len(rows)); w = .38; ax = axs
    ax[0].bar(x - w / 2, [r["cover_humeda"] * 100 for r in rows], w, color=cols)
    ax[0].bar(x + w / 2, [r["cover_seca"] * 100 for r in rows], w, color=cols, alpha=.45)
    ax[0].axhline(90, color="k", ls="--", lw=1); ax[0].set_ylim(70, 100)
    for i, r in enumerate(rows):
        ax[0].text(i - w / 2, r["cover_humeda"] * 100 + .4, f"{r['cover_humeda']*100:.0f}", ha="center", fontsize=7)
        ax[0].text(i + w / 2, r["cover_seca"] * 100 + .4, f"{r['cover_seca']*100:.0f}", ha="center", fontsize=7)
    ax[0].set_ylabel("cobertura del intervalo 90% (%)"); ax[0].set_title(f"{lab}: cobertura por época\n(fuerte = mayo-octubre, claro = noviembre-abril)", fontsize=9)
    base = rows[0]["logscore"]; gain = [r["logscore"] - base for r in rows]
    ax[1].bar(x, gain, .6, color=cols)
    for i, gv in enumerate(gain): ax[1].text(i, gv + max(gain) * .015, f"{gv:+.3f}", ha="center", fontsize=8)
    ax[1].set_ylabel("ganancia de log-score vs σ constante"); ax[1].set_title(f"{lab}: log-score fuera de muestra\n(mayor = mejor)", fontsize=9)
    ax[2].bar(x, [r["interval_score"] for r in rows], .6, color=cols)
    for i, r in enumerate(rows): ax[2].text(i, r["interval_score"] * 1.01, f"{r['interval_score']:.3f}", ha="center", fontsize=8)
    ax[2].set_ylim(0, max(r["interval_score"] for r in rows) * 1.12); ax[2].set_ylabel("interval score en log q"); ax[2].set_title(f"{lab}: interval score del intervalo 90%\n(menor = mejor)", fontsize=9)
    for a in ax:
        a.set_xticks(x); a.set_xticklabels(names, rotation=15, fontsize=8); a.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
for i in range(6):
    try: plt.savefig(FIG / "10_msgarch_utilidad.png", dpi=140); break
    except OSError: time.sleep(1.5)
print("ok")

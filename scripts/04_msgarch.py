"""MS-GARCH (Haas, Mittnik & Paolella 2004) de 2 regimenes sobre los residuos del ARIMA.

Cada regimen k tiene su propia varianza GARCH(1,1) h_k,t = w_k + a_k e_{t-1}^2 + b_k h_k,t-1
(evolucion desacoplada, sin dependencia de trayectoria), innovaciones Student-t con nu comun y
cadena de Markov de 2 estados. Verosimilitud por filtro de Hamilton. Se compara con GARCH(1,1)-t
de un regimen. Train <=2015, test 2016+ (log-score y cobertura de intervalo 90% a 1 dia).
"""
import json
import math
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
from scipy.optimize import minimize
from scipy.special import gammaln, expit
from scipy.stats import t as student

try:
    from numba import njit
except Exception:  # sin numba: bucle Python (mas lento)
    def njit(f=None, **k):
        return f if f else (lambda g: g)

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
TRAIN_END = "2015-12-31"


@njit(cache=False)
def _filter(e, w, al, be, nu, P11, P22, K):
    """Devuelve -loglik, probs filtradas (n,K), varianzas por regimen (n,K), probs predichas (n,K)."""
    n = len(e)
    h = np.empty((n, K)); xi = np.empty((n, K)); pred = np.empty((n, K))
    for k in range(K):
        h[0, k] = w[k] / max(1e-6, 1 - al[k] - be[k])
    P = np.array([[P11, 1 - P11], [1 - P22, P22]])
    prev = np.array([(1 - P22) / (2 - P11 - P22), (1 - P11) / (2 - P11 - P22)])
    c = math.lgamma((nu + 1) / 2) - math.lgamma(nu / 2) - 0.5 * np.log(np.pi * (nu - 2))
    ll = 0.0
    for t in range(n):
        if t > 0:
            for k in range(K):
                h[t, k] = w[k] + al[k] * e[t - 1] ** 2 + be[k] * h[t - 1, k]
        p0 = P[0, 0] * prev[0] + P[1, 0] * prev[1]
        p1 = P[0, 1] * prev[0] + P[1, 1] * prev[1]
        pred[t, 0] = p0; pred[t, 1] = p1
        f0 = np.exp(c - 0.5 * np.log(h[t, 0]) - (nu + 1) / 2 * np.log(1 + e[t] ** 2 / ((nu - 2) * h[t, 0])))
        f1 = np.exp(c - 0.5 * np.log(h[t, 1]) - (nu + 1) / 2 * np.log(1 + e[t] ** 2 / ((nu - 2) * h[t, 1])))
        m = p0 * f0 + p1 * f1
        if m < 1e-300:
            m = 1e-300
        ll += np.log(m)
        prev[0] = p0 * f0 / m; prev[1] = p1 * f1 / m
        xi[t, 0] = prev[0]; xi[t, 1] = prev[1]
    return -ll, xi, h, pred


def unpack(th):
    w = np.exp(th[[0, 3]]); rho = expit(th[[1, 4]]) * 0.9999; u = expit(th[[2, 5]])
    al, be = rho * u, rho * (1 - u)
    P11, P22 = expit(th[6]), expit(th[7])
    nu = 2.2 + np.exp(th[8])
    return w, al, be, nu, P11, P22


def nll_ms(th, e):
    try:
        w, al, be, nu, P11, P22 = unpack(th)
        v = _filter(e, w, al, be, nu, P11, P22, 2)[0]
        return v if np.isfinite(v) else 1e12
    except Exception:
        return 1e12


def fit_ms(e):
    best = None
    inits = [
        [-3.0, 2.5, -1.5, -0.5, 2.0, -1.0, 4.0, 4.0, 1.5],
        [-4.0, 3.0, -2.0, -1.5, 2.5, -2.0, 3.0, 3.0, 2.0],
        [-2.0, 1.5, -1.0, 0.0, 1.5, -0.5, 5.0, 3.5, 1.0],
    ]
    for th0 in inits:
        r = minimize(nll_ms, np.array(th0), args=(e,), method="L-BFGS-B", options=dict(maxiter=300))
        print("   start ->", round(r.fun, 2), flush=True)
        if best is None or r.fun < best.fun:
            best = r
    return best


def nll_g(th, e):
    w = np.exp(th[0]); rho = expit(th[1]) * 0.9999; u = expit(th[2]); nu = 2.2 + np.exp(th[3])
    al, be = rho * u, rho * (1 - u)
    v = _filter(e, np.array([w, w]), np.array([al, al]), np.array([be, be]), nu, 0.5, 0.5, 2)[0]
    return v if np.isfinite(v) else 1e12


def tpdf_logscore(e, h, nu):
    c = gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2))
    return c - 0.5 * np.log(h) - (nu + 1) / 2 * np.log(1 + e ** 2 / ((nu - 2) * h))


def analyze(tag, resid, out):
    sd = resid[:TRAIN_END].std()
    e = (resid / sd).values.astype(np.float64)
    idx = resid.index
    ntr = int((idx <= pd.Timestamp(TRAIN_END)).sum())
    etr = e[:ntr]
    print(f"[{tag}] n={len(e)} train={ntr}", flush=True)

    # --- GARCH 1 regimen
    rg = minimize(nll_g, np.array([-3.0, 2.5, -1.5, 1.5]), args=(etr,), method="L-BFGS-B")
    wg = np.exp(rg.x[0]); rho = expit(rg.x[1]) * 0.9999; u = expit(rg.x[2]); nug = 2.2 + np.exp(rg.x[3])
    ag, bg = rho * u, rho * (1 - u)
    # --- MS-GARCH
    rm = fit_ms(etr)
    w, al, be, nu, P11, P22 = unpack(rm.x)
    order = np.argsort(w / (1 - al - be))     # regimen 0 = baja volatilidad
    # (reordenamiento solo para reportar; las probs usan el orden original y se reetiquetan)
    nll_tr, xi, hk, pred = _filter(e, w, al, be, nu, P11, P22, 2)
    lo, hi = order[0], order[1]

    # --- ajuste in-sample
    npar_g, npar_m = 4, 9
    aic_g, aic_m = 2 * npar_g + 2 * rg.fun, 2 * npar_m + 2 * rm.fun
    bic_g, bic_m = np.log(ntr) * npar_g + 2 * rg.fun, np.log(ntr) * npar_m + 2 * rm.fun

    # --- fuera de muestra: log-score y cobertura 90% a un dia (varianza predictiva)
    _, _, hg_all, _ = _filter(e, np.array([wg, wg]), np.array([ag, ag]), np.array([bg, bg]), nug, 0.5, 0.5, 2)
    hg = hg_all[:, 0]
    hm_mix = (pred * hk).sum(axis=1)  # varianza predictiva mezcla (probs predichas)
    te = slice(ntr, None)
    ls_const = tpdf_logscore(e[te], np.var(etr), nug).mean()
    ls_g = tpdf_logscore(e[te], hg[te], nug).mean()
    # densidad mezcla para MS
    comp = np.stack([np.exp(tpdf_logscore(e[te], hk[te][:, k], nu)) for k in range(2)], axis=1)
    ls_m = np.log((pred[te] * comp).sum(axis=1) + 1e-300).mean()
    z = student.ppf(0.95, nug) * np.sqrt((nug - 2) / nug)
    cov_const = np.mean(np.abs(e[te]) < z * np.sqrt(np.var(etr)) * 1.0)
    cov_g = np.mean(np.abs(e[te]) < z * np.sqrt(hg[te]))
    # cobertura MS: cuantil de la mezcla por biseccion
    def mix_cdf(x, hh, pp):
        s = np.sqrt(hh * (nu - 2) / nu)
        return (pp * student.cdf(x[:, None] / s, nu)).sum(axis=1)
    lo_b, hi_b = np.zeros(len(e[te])), np.full(len(e[te]), 60.0)
    hh, pp = hk[te], pred[te]
    for _ in range(40):
        mid = (lo_b + hi_b) / 2
        c = mix_cdf(mid, hh, pp) - mix_cdf(-mid, hh, pp)
        lo_b = np.where(c < 0.90, mid, lo_b); hi_b = np.where(c >= 0.90, mid, hi_b)
    cov_m = np.mean(np.abs(e[te]) < hi_b)

    idx_wet = idx.month.isin([5, 6, 7, 8, 9, 10])
    p_hi = pd.Series(xi[:, hi], index=idx)
    stay_lo = (P11 if lo == 0 else P22); stay_hi = (P11 if hi == 0 else P22)
    res = dict(
        n=len(e), scale_sd=float(sd),
        garch=dict(omega=float(wg), alpha=float(ag), beta=float(bg), nu=float(nug), loglik_train=float(-rg.fun), aic=float(aic_g), bic=float(bic_g)),
        msgarch=dict(
            regime_low=dict(omega=float(w[lo]), alpha=float(al[lo]), beta=float(be[lo]), uncond_var=float(w[lo] / (1 - al[lo] - be[lo])), p_stay=float(stay_lo), mean_duration_days=float(1 / (1 - stay_lo))),
            regime_high=dict(omega=float(w[hi]), alpha=float(al[hi]), beta=float(be[hi]), uncond_var=float(w[hi] / (1 - al[hi] - be[hi])), p_stay=float(stay_hi), mean_duration_days=float(1 / (1 - stay_hi))),
            nu=float(nu), loglik_train=float(-rm.fun), aic=float(aic_m), bic=float(bic_m)),
        out_of_sample=dict(logscore_const=float(ls_const), logscore_garch=float(ls_g), logscore_msgarch=float(ls_m),
                           cover90_const=float(cov_const), cover90_garch=float(cov_g), cover90_msgarch=float(cov_m)),
        frac_time_high=float((p_hi > .5).mean()),
        frac_high_in_wet_season=float((p_hi[idx_wet] > .5).mean()),
        frac_high_in_dry_season=float((p_hi[~idx_wet] > .5).mean()),
    )
    # eventos: probabilidad del regimen alto en ventanas conocidas
    ev = {}
    for name, a, b in (("Mitch 1998-10/11", "1998-10-25", "1998-11-10"), ("Tormenta 12E 2011-10", "2011-10-09", "2011-10-20"),
                       ("Agatha 2010-05", "2010-05-28", "2010-06-05"), ("Amanda/Cristobal 2020", "2020-05-30", "2020-06-10"),
                       ("Eta/Iota 2020-11", "2020-11-03", "2020-11-20"), ("2008-10", "2008-10-14", "2008-10-24")):
        sl = p_hi[a:b]
        if len(sl):
            ev[name] = float(sl.mean())
    res["P_regimen_alto_en_eventos"] = ev
    out[tag] = res

    fig, ax = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    ax[0].plot(idx, resid * 1, lw=.4, color="k"); ax[0].set_title(f"{tag}: residuo ARIMA (log q)")
    ax[1].plot(idx, np.sqrt(hg) * sd, lw=.5, label="GARCH(1,1)")
    ax[1].plot(idx, np.sqrt(hm_mix) * sd, lw=.5, label="MS-GARCH (mezcla)"); ax[1].legend(); ax[1].set_title("Desviacion condicional")
    ax[2].fill_between(idx, p_hi.values, color="tab:red", alpha=.6, lw=0); ax[2].set_ylim(0, 1)
    ax[2].set_title("P(regimen de alta volatilidad) filtrada")
    plt.tight_layout(); _safe_savefig(FIG / f"04_msgarch_{tag}.png", dpi=130); plt.close()
    pd.DataFrame({"p_high_vol": p_hi, "sd_garch": np.sqrt(hg) * sd, "sd_msgarch": np.sqrt(hm_mix) * sd}).to_csv(RES / f"msgarch_series_{tag}.csv")
    return p_hi


def compare_msgarch_on_different_years(cutoffs=("2005-12-31", "2010-12-31", "2015-12-31")):
    """Compara el porcentaje de tiempo en regimen alto cuando el MS-GARCH se reajusta con distintos cortes de entrenamiento.

    Para cada corte: se reajusta el MS-GARCH solo con datos <= corte, se filtra toda la serie y se mide
    (a) % de dias con P(regimen alto) > 0.5 en todo el periodo, en lluvias (mayo-oct) y estiaje (nov-abr),
    (b) lo mismo en 2016+, que es fuera de muestra para todos los cortes (comparacion limpia),
    (c) acuerdo con el ajuste de corte 2015 y log-score fuera de muestra 2016+ en unidades de log q.
    """
    fuentes = {"CSV_GEOGloWS": ("arima_resid_csv.csv", "1997")}
    out, yearly = {}, {}
    for tag, (f, start) in fuentes.items():
        r = pd.read_csv(RES / f, index_col=0, parse_dates=True)["resid"]
        r = r[start:] if start else r
        idx = r.index
        wet = idx.month.isin([5, 6, 7, 8, 9, 10])
        test = idx >= pd.Timestamp("2016-01-01")
        probs, res = {}, {}
        for c in cutoffs:
            sd = r[:c].std()
            e = (r / sd).values.astype(np.float64)
            ntr = int((idx <= pd.Timestamp(c)).sum())
            print(f"[{tag}] corte {c}: n_train={ntr}", flush=True)
            rm = fit_ms(e[:ntr])
            w, al, be, nu, P11, P22 = unpack(rm.x)
            lo, hi = np.argsort(w / (1 - al - be))
            stay = np.array([P11, P22])
            _, xi, hk, pred = _filter(e, w, al, be, nu, P11, P22, 2)
            p = pd.Series(xi[:, hi], index=idx)
            probs[c] = p
            te = slice(int((~test).sum()), None)
            comp = np.stack([np.exp(tpdf_logscore(e[te], hk[te][:, k], nu)) for k in range(2)], axis=1)
            ls = float(np.log((pred[te] * comp).sum(axis=1) + 1e-300).mean() - np.log(sd))   # a unidades de log q
            h = p > .5
            res[c] = dict(n_train=ntr, nll_train=float(rm.fun), nu=float(nu),
                          uncond_var_bajo=float(w[lo] / (1 - al[lo] - be[lo])), uncond_var_alto=float(w[hi] / (1 - al[hi] - be[hi])),
                          duracion_bajo_dias=float(1 / (1 - stay[lo])), duracion_alto_dias=float(1 / (1 - stay[hi])),
                          pct_alto_todo=float(h.mean() * 100), pct_alto_lluvias=float(h[wet].mean() * 100), pct_alto_estiaje=float(h[~wet].mean() * 100),
                          pct_alto_2016p=float(h[test].mean() * 100), pct_alto_2016p_lluvias=float(h[test & wet].mean() * 100),
                          pct_alto_2016p_estiaje=float(h[test & ~wet].mean() * 100), logscore_2016p_logq=ls)
        ref = probs[cutoffs[-1]]
        for c in cutoffs:
            res[c]["corr_prob_vs_corte_ref"] = float(np.corrcoef(probs[c], ref)[0, 1])
            res[c]["acuerdo_etiqueta_vs_corte_ref"] = float(((probs[c] > .5) == (ref > .5)).mean())
            res[c]["acuerdo_etiqueta_2016p"] = float(((probs[c] > .5) == (ref > .5))[test].mean())
        out[tag] = res
        yearly[tag] = pd.DataFrame({c: (probs[c] > .5).groupby(idx.year).mean() * 100 for c in cutoffs})
        yearly[tag].to_csv(RES / f"regimen_alto_por_corte_{tag}.csv")
    (RES / "msgarch_cortes_entrenamiento.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    cols = {"2005-12-31": "#e8a33d", "2010-12-31": "#4c78a8", "2015-12-31": "#c0392b"}
    fig, ax = plt.subplots(2, 1, figsize=(7.5, 8), squeeze=False)
    for j, tag in enumerate(fuentes):
        Y = yearly[tag]
        for c in cutoffs:
            ax[0, j].plot(Y.index, Y[c], lw=1.2, color=cols.get(c), label=f"entrenado hasta {c[:4]}")
            ax[0, j].axvline(int(c[:4]) + .5, color=cols.get(c), ls=":", lw=.8)
        ax[0, j].set_ylim(0, max(100, Y.values.max() * 1.05) if tag == "CSV_GEOGloWS" else Y.values.max() * 1.3)
        ax[0, j].set_ylabel("% de días en régimen alto"); ax[0, j].legend(fontsize=8)
        ax[0, j].set_title(f"{tag}: % anual en régimen alto según el corte de entrenamiento", fontsize=10)
        x = np.arange(3); wd = .25
        for i, c in enumerate(cutoffs):
            R = out[tag][c]
            vals = [R["pct_alto_2016p"], R["pct_alto_2016p_lluvias"], R["pct_alto_2016p_estiaje"]]
            ax[1, j].bar(x + (i - 1) * wd, vals, wd, color=cols.get(c), label=f"hasta {c[:4]}")
            for k, v in enumerate(vals): ax[1, j].text(k + (i - 1) * wd, v + 0.012 * max(out[tag][cc]["pct_alto_2016p_lluvias"] for cc in cutoffs), f"{v:.1f}", ha="center", fontsize=7)
        ax[1, j].set_xticks(x); ax[1, j].set_xticklabels(["todo el año", "mayo–oct", "nov–abr"]); ax[1, j].legend(fontsize=8)
        ax[1, j].set_ylabel("% de días"); ax[1, j].set_title(f"{tag}: solo 2016+ (fuera de muestra para los tres cortes)", fontsize=10)
    for a in ax.ravel(): a.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); _safe_savefig(FIG / "12_regimen_por_corte.png", dpi=130); plt.close()
    for tag in fuentes:
        print(tag); print(pd.DataFrame(out[tag]).T.round(3).to_string())
    return out


def main():
    out = {}
    rc = pd.read_csv(RES / "arima_resid_csv.csv", index_col=0, parse_dates=True)["resid"]
    rc = rc["1997":]            # el MS-GARCH se ajusta con los datos desde 1997
    p1 = analyze("CSV_GEOGloWS", rc, out)
    (RES / "msgarch_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    import sys
    if "--compare" in sys.argv:      # python scripts/04_msgarch.py --compare
        compare_msgarch_on_different_years()
    else:
        main()

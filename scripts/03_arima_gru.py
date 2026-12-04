"""ARIMA y GRU para el caudal diario (log) del Lempa. Horizonte 1-7 dias.

Esquema: log q = clima(dia del anio, armonicos) + anomalia. ARIMA modela la anomalia.
Train 1940-2015 / test 2016-2026. Origenes de evaluacion: semanales en test.
"""
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
H = 7
TRAIN_END, TEST_START = "2015-12-31", "2016-01-01"
torch.manual_seed(7); np.random.seed(7)


def harmonics(idx, k=3):
    d = idx.dayofyear.values / 365.25 * 2 * np.pi
    cols = [np.ones(len(idx))]
    for i in range(1, k + 1):
        cols += [np.sin(i * d), np.cos(i * d)]
    return np.column_stack(cols)


def prep(df, col):
    s = df[col].dropna()
    s = s[s > 0]
    y = np.log(s)
    tr = y[:TRAIN_END]
    X = harmonics(y.index)
    beta = np.linalg.lstsq(harmonics(tr.index), tr.values, rcond=None)[0]
    clim = pd.Series(X @ beta, index=y.index)
    return y, clim, (y - clim)


def metrics(obs_log, pred_log):
    o, p = np.exp(obs_log), np.exp(pred_log)
    return dict(rmse_log=float(np.sqrt(np.mean((obs_log - pred_log) ** 2))),
                mae_m3s=float(np.mean(np.abs(o - p))),
                rmse_m3s=float(np.sqrt(np.mean((o - p) ** 2))),
                nse=float(1 - np.sum((o - p) ** 2) / np.sum((o - o.mean()) ** 2)))


def fit_arima(a_tr):
    best = None
    rows = []
    for d in (0, 1):
        for p in range(0, 4):
            for q in range(0, 3):
                if p == 0 and q == 0:
                    continue
                try:
                    r = ARIMA(a_tr.values, order=(p, d, q), trend="n" if d else "c").fit()
                    rows.append(dict(order=f"({p},{d},{q})", aic=r.aic, bic=r.bic))
                    if best is None or r.bic < best[0]:
                        best = (r.bic, (p, d, q), r)
                except Exception:
                    pass
    return best[1], best[2], pd.DataFrame(rows).sort_values("bic")


def arima_forecasts(res_tr, a_all, test_idx, origins):
    """Pronostico h=1..H desde cada origen semanal (parametros fijos, estado actualizado)."""
    pos = {t: i for i, t in enumerate(a_all.index)}
    first = pos[test_idx[0]]
    chunk = a_all.values[len(res_tr.model.endog):first]
    res = res_tr.append(chunk, refit=False) if len(chunk) else res_tr
    cur, out = first, {}
    for o in origins:
        po = pos[o]
        if po + 1 > cur:
            res = res.append(a_all.values[cur:po + 1], refit=False); cur = po + 1
        out[o] = np.asarray(res.forecast(H))
    return out


class GRU(nn.Module):
    def __init__(self, nf, hid=64):
        super().__init__()
        self.g = nn.GRU(nf, hid, batch_first=True, num_layers=1)
        self.head = nn.Sequential(nn.Linear(hid, 64), nn.ReLU(), nn.Linear(64, H))

    def forward(self, x):
        o, _ = self.g(x)
        return self.head(o[:, -1])


def gru_run(a, feats, origins, win=30, epochs=40, label="gru"):
    """a: anomalia estandarizada (Series), feats: DataFrame alineado. Devuelve dict origen->H pronosticos (anomalia)."""
    F = feats.values.astype(np.float32); A = a.values.astype(np.float32)
    n = len(A)
    idx = np.arange(win - 1, n - H)
    Y = np.stack([A[idx + h] - A[idx] for h in range(1, H + 1)], axis=1)
    dates = a.index[idx]
    tr = dates <= pd.Timestamp("2010-12-31"); va = (dates > pd.Timestamp("2010-12-31")) & (dates <= pd.Timestamp(TRAIN_END))

    def batch(ii):
        return torch.tensor(np.stack([F[i - win + 1:i + 1] for i in idx[ii]])), torch.tensor(Y[ii])

    model = GRU(F.shape[1]); opt = torch.optim.Adam(model.parameters(), 2e-3)
    Xv, Yv = batch(np.where(va)[0]); tri = np.where(tr)[0]
    best, bad, state = 1e9, 0, None
    for ep in range(epochs):
        model.train(); np.random.shuffle(tri)
        for b in range(0, len(tri), 256):
            xb, yb = batch(tri[b:b + 256])
            opt.zero_grad(); loss = nn.functional.smooth_l1_loss(model(xb), yb, beta=0.5); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval()
        with torch.no_grad(): vl = nn.functional.smooth_l1_loss(model(Xv), Yv, beta=0.5).item()
        if vl < best - 1e-5: best, bad, state = vl, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 6: break
    model.load_state_dict(state)
    print(f"  {label}: epocas={ep+1} val_loss={best:.4f}")
    pos = {t: i for i, t in enumerate(a.index)}
    out = {}
    model.eval()
    with torch.no_grad():
        for o in origins:
            i = pos[o]
            x = torch.tensor(F[i - win + 1:i + 1][None])
            out[o] = A[i] + model(x).numpy()[0]
    return out


def evaluate(name, fc_anom, clim, y, origins, scale=1.0, store=None):
    res = {}
    for h in (1, 3, 7):
        ob, pr = [], []
        for o in origins:
            t = y.index[y.index.get_loc(o) + h]
            ob.append(y[t]); pr.append(clim[t] + fc_anom[o][h - 1] * scale)
        res[h] = metrics(np.array(ob), np.array(pr))
        if store is not None and h == 1:
            store[name] = pd.Series(pr, index=[y.index[y.index.get_loc(o) + 1] for o in origins])
    return res


def main():
    df = pd.read_csv(RES / "dataset_unificado_diario.csv", index_col=0, parse_dates=True)
    out = {}

    # ---------- CSV (GEOGloWS) ----------
    y, clim, a = prep(df, "q_csv")
    adf = adfuller(a[:TRAIN_END].values[::5], autolag="AIC")
    out["adf_anomalia_p"] = float(adf[1])
    test_idx = a[TEST_START:].index
    origins = [t for t in test_idx[::7] if y.index.get_loc(t) + H < len(y)]
    order, res_tr, tab = fit_arima(a[:TRAIN_END])
    tab.to_csv(RES / "arima_order_search_csv.csv", index=False)
    out["arima_order_csv"] = order
    out["arima_params_csv"] = {k: float(v) for k, v in zip(res_tr.param_names, res_tr.params)}
    print("ARIMA csv", order, "ADF p", adf[1])
    fc_ar = arima_forecasts(res_tr, a, test_idx, origins)

    # baselines
    fc_pers = {o: np.repeat(a[o], H) for o in origins}
    fc_clim = {o: np.zeros(H) for o in origins}

    # GRU: features estandarizadas con estadisticas de train
    sd = a[:TRAIN_END].std()
    az = a / sd
    p = np.log1p(df["era5_prec"].reindex(a.index).fillna(0))
    p7 = p.rolling(7, min_periods=1).mean()
    mu, sg = p[:TRAIN_END].mean(), p[:TRAIN_END].std()
    mu7, sg7 = p7[:TRAIN_END].mean(), p7[:TRAIN_END].std()
    doy = a.index.dayofyear.values / 365.25 * 2 * np.pi
    base = pd.DataFrame({"a": az, "sin": np.sin(doy), "cos": np.cos(doy)}, index=a.index)
    withp = base.assign(p=(p - mu) / sg, p7=(p7 - mu7) / sg7)
    print("Entrenando GRU...")
    fc_g1 = gru_run(az, base, origins, label="GRU solo caudal")
    fc_g2 = gru_run(az, withp, origins, label="GRU caudal+lluvia ERA5")
    fc_g1 = {o: v for o, v in fc_g1.items()}; fc_g2 = {o: v for o, v in fc_g2.items()}

    store = {}
    out["csv"] = {
        "climatologia": evaluate("clim", fc_clim, clim, y, origins),
        "persistencia": evaluate("pers", fc_pers, clim, y, origins),
        f"ARIMA{order}": evaluate("arima", fc_ar, clim, y, origins, 1.0, store),
        "GRU_caudal": evaluate("gru1", fc_g1, clim, y, origins, sd, store),
        "GRU_caudal_lluvia": evaluate("gru2", fc_g2, clim, y, origins, sd, store),
    }
    out["n_origenes_test"] = len(origins)

    # residuos ARIMA un-paso sobre toda la serie (insumo del MS-GARCH)
    r_full = res_tr.apply(a.values, refit=False)
    resid_csv = pd.Series(np.asarray(r_full.resid), index=a.index, name="resid")
    resid_csv.to_csv(RES / "arima_resid_csv.csv")

    # ---------- GloFAS: misma receta, train 1984-2015 ----------
    yg, climg, ag = prep(df.loc["1984":], "q_glofas")
    og, resg, _ = fit_arima(ag[:TRAIN_END])
    fcg = arima_forecasts(resg, ag, ag[TEST_START:].index, [o for o in origins if o in ag.index])
    og_origins = [o for o in origins if o in ag.index]
    out["glofas"] = {f"ARIMA{og}": evaluate("arima_glofas", fcg, climg, yg, og_origins),
                     "persistencia": evaluate("p", {o: np.repeat(ag[o], H) for o in og_origins}, climg, yg, og_origins)}
    resid_g = pd.Series(np.asarray(resg.apply(ag.values, refit=False).resid), index=ag.index, name="resid")
    resid_g.to_csv(RES / "arima_resid_glofas.csv")
    out["arima_order_glofas"] = og

    # ---------- Figuras ----------
    obs = pd.Series([y[y.index[y.index.get_loc(o) + 1]] for o in origins],
                    index=[y.index[y.index.get_loc(o) + 1] for o in origins])
    fig, ax = plt.subplots(2, 1, figsize=(11, 7))
    ax[0].plot(np.exp(obs), "k", lw=1, label="observado (CSV)")
    for k, c in (("arima", "tab:blue"), ("gru2", "tab:red")):
        ax[0].plot(np.exp(store[k]), c, lw=.8, label={"arima": f"ARIMA{order}", "gru2": "GRU+lluvia"}[k])
    ax[0].set_yscale("log"); ax[0].legend(); ax[0].set_title("Pronostico a 1 dia (origenes semanales, test 2016-2026)"); ax[0].set_ylabel("m3/s")
    labs = ["climatologia", "persistencia", f"ARIMA{order}", "GRU_caudal", "GRU_caudal_lluvia"]
    w = .15
    for i, l in enumerate(labs):
        ax[1].bar(np.arange(3) + i * w, [out["csv"][l][h]["rmse_log"] for h in (1, 3, 7)], w, label=l)
    ax[1].set_xticks(np.arange(3) + 2 * w); ax[1].set_xticklabels(["h=1", "h=3", "h=7"]); ax[1].set_ylabel("RMSE log(q)")
    ax[1].legend(fontsize=7); plt.tight_layout(); plt.savefig(FIG / "03_arima_vs_gru.png", dpi=130); plt.close()

    (RES / "arima_gru_metrics.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()

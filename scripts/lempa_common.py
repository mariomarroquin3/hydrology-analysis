"""Utilidades compartidas del pipeline v2 (scripts 10-13).

Esquema temporal SIN fuga:
  base  : origenes <= 2010-12-24  -> ajuste de modelos base (GRU entrena <=2005, valida 2006-2010)
  meta  : 2011-01-01 .. 2015-12-24 -> entrenar stacking, calibrar probabilidades, elegir umbrales de decision
  test  : 2016-01-01 .. fin-7     -> evaluacion final (nunca se usa para ajustar nada)
Los umbrales de evento (P90, P95) se definen con cuantiles de q hasta 2015 (definicion, no ajuste).
Todos los modelos predicen log(q) a h = 1..7 dias; se evalua h = 1, 3, 7.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "v2"
FIG = ROOT / "figures" / "v2"
MOD = RES / "models"
for _p in (RES, FIG, MOD):
    _p.mkdir(parents=True, exist_ok=True)

H = 7
HS = (1, 3, 7)
BASE_END = pd.Timestamp("2010-12-24")       # ultimo origen de 'base' (target <= 2010-12-31)
GRU_TRAIN_END = pd.Timestamp("2005-12-24")  # GRU/LGBM: entrena hasta aqui, valida (2006..2010-12-24)
META_START, META_END = pd.Timestamp("2011-01-01"), pd.Timestamp("2015-12-24")
TEST_START = pd.Timestamp("2016-01-01")
EVENT_Q = {"p90": 0.90, "p95": 0.95}
SOURCES = {"csv": "q_csv", "glofas": "q_glofas"}


def safe_savefig(fig, path, **kw):
    """Reintenta: en carpetas protegidas de Windows el guardado falla a veces (Errno 22)."""
    import time
    for _ in range(6):
        try:
            fig.savefig(path, **kw)
            return
        except OSError:
            time.sleep(1.5)
    raise OSError(f"no se pudo guardar {path}")


# ----------------------------------------------------------------------------- datos
def harmonics(idx, k=3):
    d = idx.dayofyear.values / 365.25 * 2 * np.pi
    cols = [np.ones(len(idx))]
    for i in range(1, k + 1):
        cols += [np.sin(i * d), np.cos(i * d)]
    return np.column_stack(cols)


def load_source(source="csv"):
    """Serie diaria completa (sin huecos): q, log q, clima, anomalia, lluvia ERA5 (mm/dia)."""
    df = pd.read_csv(ROOT / "results" / "dataset_unificado_diario.csv", index_col=0, parse_dates=True)
    q = df[SOURCES[source]].copy()
    q = q[q.first_valid_index():q.last_valid_index()]     # recorta NaN iniciales y finales
    q = q.asfreq("D")
    y = np.log(q.where(q > 0)).interpolate(limit=7, limit_area="inside")
    ok = y.notna()
    y = y[ok.idxmax():]
    rain = df["era5_prec"].reindex(y.index).fillna(0.0).clip(lower=0)
    q = np.exp(y)
    fit = y[:"2010-12-31"]
    beta = np.linalg.lstsq(harmonics(fit.index), fit.values, rcond=None)[0]
    clim = pd.Series(harmonics(y.index) @ beta, index=y.index)
    a = y - clim
    out = pd.DataFrame({"q": q, "y": y, "clim": clim, "a": a, "rain": rain})
    if out["y"].isna().any():
        raise ValueError("quedan huecos en la serie tras interpolar")
    return out


def event_thresholds(d):
    """Umbral de evento en m3/s: cuantiles de q hasta 2015 (definicion fija)."""
    tr = d["q"][:"2015-12-31"]
    return {k: float(tr.quantile(v)) for k, v in EVENT_Q.items()}


def split_labels(index):
    """'base' | 'meta' | 'test' | 'gap' segun la fecha de ORIGEN (con 7 dias de separacion)."""
    s = np.full(len(index), "gap", dtype=object)
    s[index <= BASE_END] = "base"
    s[(index >= META_START) & (index <= META_END)] = "meta"
    s[index >= TEST_START] = "test"
    s[np.arange(len(index)) >= len(index) - H] = "gap"   # sin target completo
    return s


def targets(d):
    """Matriz y[t+h] (n x H) de log q."""
    y = d["y"].values
    n = len(y)
    Y = np.full((n, H), np.nan)
    for h in range(1, H + 1):
        Y[: n - h, h - 1] = y[h:]
    return Y


def clim_future(d):
    c = d["clim"].values
    n = len(c)
    C = np.full((n, H), np.nan)
    for h in range(1, H + 1):
        C[: n - h, h - 1] = c[h:]
    return C


# ----------------------------------------------------------------------------- ARIMA
def fit_arima(a_train):
    from statsmodels.tsa.arima.model import ARIMA
    best, rows = None, []
    for dd in (0, 1):
        for p in range(0, 4):
            for q in range(0, 3):
                if p == 0 and q == 0:
                    continue
                try:
                    r = ARIMA(a_train.values, order=(p, dd, q), trend="n" if dd else "c").fit()
                    rows.append(dict(order=f"({p},{dd},{q})", aic=r.aic, bic=r.bic))
                    if best is None or r.bic < best[0]:
                        best = (r.bic, (p, dd, q), r)
                except Exception:
                    pass
    return best[1], best[2], pd.DataFrame(rows).sort_values("bic")


def arima_forecast_all(a, order, res_tr):
    """Pronostico h=1..7 de anomalia desde TODOS los origenes (recursion manual; valida contra statsmodels)."""
    p, dd, q = order
    par = dict(zip(res_tr.param_names, res_tr.params))
    phi = np.array([par[f"ar.L{i}"] for i in range(1, p + 1)])
    th = np.array([par[f"ma.L{i}"] for i in range(1, q + 1)])
    c = par.get("const", 0.0)
    av = a.values
    n = len(av)
    eps = np.asarray(res_tr.apply(av, refit=False).resid, dtype=float)
    if dd == 1:
        W = np.r_[0.0, np.diff(av)]
        eps[0] = 0.0
    else:
        W = av - c
    L = max(p, q, 1)
    Wp = np.r_[np.zeros(L), W]
    Ep = np.r_[np.zeros(L), eps]
    Wh = np.zeros((n, L + H))
    Eh = np.zeros((n, L + H))
    ar_ = np.arange(n)
    for m in range(L):
        Wh[:, m] = Wp[ar_ + 1 + m]
        Eh[:, m] = Ep[ar_ + 1 + m]
    for k in range(1, H + 1):
        col = L - 1 + k
        v = np.zeros(n)
        for j in range(1, p + 1):
            v += phi[j - 1] * Wh[:, col - j]
        for j in range(1, q + 1):
            v += th[j - 1] * Eh[:, col - j]
        Wh[:, col] = v
    inc = Wh[:, L:L + H]
    out = av[:, None] + np.cumsum(inc, axis=1) if dd == 1 else inc + c
    # validacion contra statsmodels en 3 origenes
    for i in (int(n * 0.5), int(n * 0.8), n - 40):
        ref = res_tr.apply(av[: i + 1], refit=False).forecast(H)
        err = np.max(np.abs(ref - out[i]))
        if err > 1e-4:
            raise AssertionError(f"ARIMA manual != statsmodels en origen {i}: {err}")
    return out


# ----------------------------------------------------------------------------- GRU
def make_gru(nf, hid=64, kind="gru"):
    """Red recurrente de 1 capa + cabeza densa. kind='gru' (por defecto) o 'lstm' (misma arquitectura, celda LSTM)."""
    import torch.nn as nn
    cell = {"gru": nn.GRU, "lstm": nn.LSTM}[kind]

    class GRU(nn.Module):
        def __init__(self):
            super().__init__()
            self.g = cell(nf, hid, batch_first=True)
            self.head = nn.Sequential(nn.Linear(hid, 64), nn.ReLU(), nn.Linear(64, H))

        def forward(self, x):
            o, _ = self.g(x)
            return self.head(o[:, -1])

    return GRU()


def gru_windows(F, win):
    from numpy.lib.stride_tricks import sliding_window_view
    w = sliding_window_view(F, (win, F.shape[1]))[:, 0]      # (n-win+1, win, nf); fila j ~ origen j+win-1
    return w


def get_device():
    """GPU si hay CUDA; forzar CPU con la variable de entorno LEMPA_DEVICE=cpu."""
    import os
    import torch
    want = os.environ.get("LEMPA_DEVICE", "auto").lower()
    if want != "cpu" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def gru_fit_predict(feats, az, dates, seed, win=30, epochs=60, patience=7, label="gru", kind="gru"):
    """Entrena GRU (<=2005, valida 2006-2010) y devuelve prediccion de cambio de anomalia estandarizada (n x H).
    Los datos viven en el dispositivo (GPU si hay) y las ventanas se arman con unfold; el modelo vuelve en CPU."""
    import torch
    import torch.nn as nn
    dev = get_device()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    F = feats.values.astype(np.float32)
    A = az.astype(np.float32)
    n = len(A)
    org = np.arange(win - 1, n)                 # origen de cada ventana
    Y = np.full((len(org), H), np.nan, dtype=np.float32)
    for h in range(1, H + 1):
        ok = org + h < n
        Y[ok, h - 1] = A[org[ok] + h] - A[org[ok]]
    od = dates[org]
    good = ~np.isnan(Y).any(axis=1)
    tr = np.where(good & (od <= GRU_TRAIN_END))[0]
    va = np.where(good & (od > GRU_TRAIN_END) & (od <= BASE_END))[0]
    Ft = torch.from_numpy(F).to(dev)
    Wt = Ft.unfold(0, win, 1).permute(0, 2, 1)          # (n-win+1, win, nf), vista sin copia
    Yt = torch.from_numpy(Y).to(dev)
    vat = torch.from_numpy(va).to(dev)
    Xv, Yv = Wt[vat], Yt[vat]
    model = make_gru(F.shape[1], kind=kind).to(dev)
    opt = torch.optim.Adam(model.parameters(), 2e-3)
    best, bad, state = 1e9, 0, None
    for ep in range(epochs):
        model.train()
        rng.shuffle(tr)
        for b in range(0, len(tr), 256):
            ii = torch.from_numpy(tr[b:b + 256]).to(dev)
            opt.zero_grad()
            loss = nn.functional.smooth_l1_loss(model(Wt[ii]), Yt[ii], beta=0.5)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = nn.functional.smooth_l1_loss(model(Xv), Yv, beta=0.5).item()
        if vl < best - 1e-5:
            best, bad, state = vl, 0, {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(state)
    model.eval()
    out = np.full((n, H), np.nan)
    with torch.no_grad():
        for b in range(0, len(org), 4096):
            out[org[b:b + 4096]] = model(Wt[b:b + 4096]).cpu().numpy()
    print(f"    {label} semilla {seed} [{dev.type}]: epocas={ep + 1} val_loss={best:.4f}", flush=True)
    return out, model.cpu()


# ----------------------------------------------------------------------------- features LightGBM
def lgb_features(d):
    y, a, clim, r = d["y"], d["a"], d["clim"], d["rain"]
    f = pd.DataFrame(index=d.index)
    f["a0"] = a
    for k in (1, 2, 3, 5, 7, 14, 30):
        f[f"a_l{k}"] = a.shift(k)
    for k in (1, 3, 7):
        f[f"da{k}"] = a - a.shift(k)
    for k in (3, 7, 30):
        f[f"a_m{k}"] = a.rolling(k, min_periods=1).mean()
    f["a_max7"] = a.rolling(7, min_periods=1).max()
    f["a_min7"] = a.rolling(7, min_periods=1).min()
    f["logq"] = y
    lp = np.log1p(r)
    for k in range(0, 4):
        f[f"rain_l{k}"] = lp.shift(k)
    for k in (2, 3, 7, 14, 30, 60):
        f[f"rain_s{k}"] = np.log1p(r.rolling(k, min_periods=1).sum())
    f["rain_max7"] = r.rolling(7, min_periods=1).max()
    doy = d.index.dayofyear.values / 365.25 * 2 * np.pi
    f["doy_sin"], f["doy_cos"] = np.sin(doy), np.cos(doy)
    f["clim_t"] = clim
    return f


FEATURE_GROUPS = {
    "caudal_actual": ["a0", "logq", "a_l1", "a_l2", "a_l3", "a_l5"],
    "tendencia_caudal": ["da1", "da3", "da7", "a_max7", "a_min7"],
    "memoria_caudal": ["a_l7", "a_l14", "a_l30", "a_m3", "a_m7", "a_m30"],
    "lluvia_reciente": ["rain_l0", "rain_l1", "rain_l2", "rain_l3", "rain_s2", "rain_s3", "rain_max7"],
    "lluvia_acumulada": ["rain_s7", "rain_s14", "rain_s30", "rain_s60"],
    "estacionalidad": ["doy_sin", "doy_cos", "clim_t", "clim_dh"],
}


# ----------------------------------------------------------------------------- metricas
def smearing(resid_log):
    """Factor de Duan para volver de log q a m3/s sin sesgo a la baja."""
    return float(np.mean(np.exp(resid_log)))


def reg_metrics(y_obs_log, y_pred_log, smear=1.0):
    o = np.exp(y_obs_log)
    p = np.exp(y_pred_log) * smear
    return dict(rmse_log=float(np.sqrt(np.mean((y_obs_log - y_pred_log) ** 2))),
                mae_log=float(np.mean(np.abs(y_obs_log - y_pred_log))),
                rmse_m3s=float(np.sqrt(np.mean((o - p) ** 2))),
                nse=float(1 - np.sum((o - p) ** 2) / np.sum((o - o.mean()) ** 2)),
                bias_log=float(np.mean(y_pred_log - y_obs_log)))


def confusion(y, alarm):
    y = np.asarray(y, bool)
    alarm = np.asarray(alarm, bool)
    tp = int((y & alarm).sum())
    fp = int((~y & alarm).sum())
    fn = int((y & ~alarm).sum())
    tn = int((~y & ~alarm).sum())
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    f = lambda b: ((1 + b * b) * prec * rec / (b * b * prec + rec)) if tp > 0 else 0.0
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=prec, recall=rec, far=(fp / (tp + fp) if tp + fp else np.nan),
                csi=tp / (tp + fp + fn) if tp + fp + fn else np.nan, f1=f(1), f2=f(2),
                fpr=fp / (fp + tn) if fp + tn else np.nan)


def best_threshold(prob, y, mode="f2", target_recall=0.9):
    """Umbral de probabilidad elegido en 'meta'. mode: f2 | f1 | csi | recall (menos FP con recall >= objetivo)."""
    prob = np.asarray(prob)
    y = np.asarray(y, bool)
    cand = np.unique(np.quantile(prob, np.linspace(0.02, 0.999, 400)))
    best, bt = -1.0, 0.5
    for t in cand:
        c = confusion(y, prob >= t)
        if mode == "recall":
            if c["recall"] >= target_recall and (c["precision"] if c["precision"] == c["precision"] else 0) > best:
                best, bt = c["precision"], t
        else:
            s = c[mode]
            if s == s and s > best:
                best, bt = s, t
    return float(bt)


def episodes(flag_days, gap=3):
    """Lista de (inicio, fin) posicionales de rachas de True separadas por <= gap dias."""
    pos = np.where(flag_days)[0]
    if len(pos) == 0:
        return []
    out, s, p = [], pos[0], pos[0]
    for x in pos[1:]:
        if x - p > gap:
            out.append((s, p))
            s = x
        p = x
    out.append((s, p))
    return out


def event_level(y, alarm, gap=3, tol=2):
    """POD por episodio observado y proporcion de grupos de alarma falsos (sin evento observado a +-tol dias)."""
    y = np.asarray(y, bool)
    alarm = np.asarray(alarm, bool)
    obs_ep = episodes(y, gap)
    hit = sum(1 for s, e in obs_ep if alarm[s:e + 1].any())
    al_ep = episodes(alarm, gap)
    n = len(y)
    false = sum(1 for s, e in al_ep if not y[max(0, s - tol):min(n, e + tol + 1)].any())
    return dict(n_ep_obs=len(obs_ep), ep_detectados=int(hit), ep_perdidos=len(obs_ep) - int(hit),
                pod_evento=(hit / len(obs_ep) if obs_ep else np.nan),
                n_ep_alarma=len(al_ep), ep_alarma_falsos=int(false),
                far_evento=(false / len(al_ep) if al_ep else np.nan))

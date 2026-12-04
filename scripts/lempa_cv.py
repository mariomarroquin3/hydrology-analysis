"""Folds agrupados y estratificados reutilizables (identicos a 15_kfold_oof.py: StratifiedGroupKFold, grupos = anios,
estratificacion por evento P95 a 3 dias, random_state=7, embargo de 7 d antes y 30 d despues de cada anio de validacion).

iter_folds() entrega, por fold, todo lo necesario para reajustar modelos con SOLO datos de entrenamiento:
clima y anomalia reajustados, mascaras de entrenamiento / sub-validacion interna / validacion.
drop_mask: dias adicionales a excluir del ENTRENAMIENTO (por ejemplo la ventana de Mitch) con su embargo.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

import lempa_common as C

QS = {"p90": 0.90, "p95": 0.95, "p99": 0.99}
EMB_BEFORE, EMB_AFTER = C.H, 30


def dilate(mask, before, after):
    """True en los dias de 'mask' y en 'before' dias previos / 'after' posteriores."""
    c = np.cumsum(np.r_[0, mask.astype(int)])
    n = len(mask)
    lo = np.clip(np.arange(n) - after, 0, n)
    hi = np.clip(np.arange(n) + before + 1, 0, n)
    return (c[hi] - c[lo]) > 0


def make_folds(src="csv", folds=5):
    d0 = C.load_source(src)
    n = len(d0)
    y = d0["y"].values
    years = d0.index.year.values
    thr = {k: float(d0["q"].quantile(v)) for k, v in QS.items()}
    lab = np.zeros(n, int)
    lab[:n - 3] = (y[3:] > np.log(thr["p95"])).astype(int)
    fold_of_year = {}
    for k, (_, vi) in enumerate(StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=7).split(np.zeros(n), lab, groups=years)):
        for yr in np.unique(years[vi]):
            fold_of_year[yr] = k
    fold = np.array([fold_of_year[yr] for yr in years])
    return d0, thr, fold


def iter_folds(src="csv", folds=5, drop_mask=None):
    d0, thr, fold = make_folds(src, folds)
    n = len(d0)
    dates = d0.index
    y = d0["y"].values
    years = dates.year.values
    valid_origin = np.arange(n) < n - C.H
    Y = C.targets(d0)
    for k in range(folds):
        val_o = (fold == k) & valid_origin
        excl = dilate(fold == k, EMB_BEFORE, EMB_AFTER)
        if drop_mask is not None:
            excl_tr = excl | dilate(drop_mask, EMB_BEFORE, EMB_AFTER)
            fitm = ~(excl | drop_mask)
        else:
            excl_tr = excl
            fitm = ~excl
        trn_all = ~excl_tr & valid_origin
        tr_years = sorted(set(years[trn_all]))
        inner = np.isin(years, list(set(tr_years[::6])))
        inner_excl = dilate(inner, EMB_BEFORE, EMB_AFTER)
        va_in, tr_in = inner & trn_all, trn_all & ~inner_excl
        beta = np.linalg.lstsq(C.harmonics(dates[fitm]), y[fitm], rcond=None)[0]
        clim = pd.Series(C.harmonics(dates) @ beta, index=dates)
        a = pd.Series(y, index=dates) - clim
        d = d0.copy()
        d["clim"], d["a"] = clim, a
        yield dict(k=k, d=d, a=a, clim=clim, CF=C.clim_future(d), Y=Y, sd=float(a[fitm].std()), fitm=fitm, val_o=val_o,
                   trn_all=trn_all, tr_in=tr_in, va_in=va_in, valid_origin=valid_origin, thr=thr, fold=fold, years=years)

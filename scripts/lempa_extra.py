"""Variables adicionales de la cuenca (descargadas con 14_fetch_extra.py) para LightGBM/GRU.

build_extra(d) devuelve un DataFrame indexado por fecha con:
  lluvia de toda la cuenca (11 puntos ERA5): media, norte (Guatemala/Honduras), este; acumulados 1-30 dias; maximo puntual
  clima: temperatura media y ET0 suavizadas
  suelo y presion (ERA5-Land, 1950+): humedad 0-7 y 7-28 cm, su cambio a 7 dias, anomalia y caida de presion
  caudal de tramos GEOGloWS aguas arriba/afluentes (seleccion con datos <= 2010, ver select_tributaries)
Todo usa solo informacion disponible hasta el dia t (sin adelantos).
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "data" / "external" / "extra"
MAIN_ID = 710148392
N_TRIB = 8


def select_tributaries(t, main_log, max_n=N_TRIB, min_mean=5.0):
    """Elige tramos cuyo caudal (cambio diario en log, rezago 1-3 d) mas se relaciona con el tramo bajo. Solo datos <= 2010."""
    rows = []
    dm = main_log[:"2010-12-31"].diff()
    for c in t.columns:
        if int(c) == MAIN_ID:
            continue
        s = t[c]
        if s[:"2010-12-31"].mean() < min_mean or s.isna().mean() > 0.01:
            continue
        ls = np.log(s.clip(lower=0.01))
        dl = ls[:"2010-12-31"].diff()
        cors = {L: dl.shift(L).corr(dm) for L in (0, 1, 2, 3)}
        best_l = max(cors, key=lambda k: np.nan_to_num(cors[k]))
        rows.append(dict(river_id=int(c), media_m3s=float(s[:"2010-12-31"].mean()), corr_l0=cors[0], corr_l1=cors[1],
                         corr_l2=cors[2], corr_l3=cors[3], mejor_rezago=best_l, mejor_corr=cors[best_l],
                         corr_nivel=float(ls[:"2010-12-31"].corr(main_log[:"2010-12-31"]))))
    tab = pd.DataFrame(rows).sort_values("mejor_corr", ascending=False)
    # los tramos grandes (>= 50 m3/s) entran siempre: son los unicos que son "estaciones aguas arriba" utiles
    big = tab[tab.media_m3s >= 50]
    rest = tab[tab.media_m3s < 50].head(max(0, max_n - len(big)))
    return pd.concat([big, rest]), tab


def build_extra(d):
    idx = d.index
    out = {}
    # ---- lluvia/clima en 11 puntos
    e = pd.read_csv(EXT / "era5_extra_puntos.csv", parse_dates=["time"])
    pr = e.pivot_table(index="time", columns="pt", values="precipitation_sum").reindex(idx)
    lat = {c: float(c.split(",")[0]) for c in pr.columns}
    lon = {c: float(c.split(",")[1]) for c in pr.columns}
    north = [c for c in pr.columns if lat[c] >= 14.2]
    east = [c for c in pr.columns if lon[c] >= -88.7]
    r_all, r_n, r_e = pr.mean(axis=1).fillna(0), pr[north].mean(axis=1).fillna(0), pr[east].mean(axis=1).fillna(0)
    for k in (1, 3, 7, 14, 30):
        out[f"x_rain_all_s{k}"] = np.log1p(r_all.rolling(k, min_periods=1).sum())
    for k in (3, 7):
        out[f"x_rain_norte_s{k}"] = np.log1p(r_n.rolling(k, min_periods=1).sum())
        out[f"x_rain_este_s{k}"] = np.log1p(r_e.rolling(k, min_periods=1).sum())
    out["x_rain_pmax3"] = pr.fillna(0).rolling(3, min_periods=1).sum().max(axis=1)
    out["x_rain_disp"] = pr.fillna(0).rolling(3, min_periods=1).sum().std(axis=1)        # que tan desigual es la lluvia
    tm = e.pivot_table(index="time", columns="pt", values="temperature_2m_mean").reindex(idx).mean(axis=1)
    et = e.pivot_table(index="time", columns="pt", values="et0_fao_evapotranspiration").reindex(idx).mean(axis=1)
    out["x_temp7"] = tm.rolling(7, min_periods=1).mean()
    out["x_et0_7"] = et.rolling(7, min_periods=1).mean()
    out["x_et0_30"] = et.rolling(30, min_periods=1).mean()
    # ---- suelo y presion
    f = EXT / "era5land_suelo_presion_diario.csv"
    if f.exists():
        s = pd.read_csv(f, parse_dates=["time"])
        g = s.groupby("time")[["soil_moisture_0_to_7cm", "soil_moisture_7_to_28cm", "pressure_msl"]].mean().reindex(idx)
        out["x_soil1"] = g["soil_moisture_0_to_7cm"]
        out["x_soil2"] = g["soil_moisture_7_to_28cm"]
        out["x_soil1_d7"] = g["soil_moisture_0_to_7cm"] - g["soil_moisture_0_to_7cm"].shift(7)
        out["x_pres_anom"] = g["pressure_msl"] - g["pressure_msl"].rolling(30, min_periods=10).mean()
        out["x_pres_d3"] = g["pressure_msl"] - g["pressure_msl"].shift(3)
    # ---- tramos aguas arriba / afluentes
    f = EXT / "geoglows_tramos_caudal.csv"
    if f.exists():
        t = pd.read_csv(f, index_col=0, parse_dates=True).reindex(idx)
        t.columns = [int(c) for c in t.columns]
        main_log = np.log(t[MAIN_ID].clip(lower=0.01)) if MAIN_ID in t.columns else d["y"]
        sel, _ = select_tributaries(t, main_log)
        tot = 0
        for rid in sel.river_id:
            ls = np.log(t[rid].clip(lower=0.01)).interpolate(limit=7)
            out[f"x_up{rid}_lq"] = ls
            out[f"x_up{rid}_d1"] = ls.diff(1)
            out[f"x_up{rid}_d3"] = ls.diff(3)
            tot = tot + t[rid].fillna(0)
        out["x_up_suma_lq"] = np.log(tot.clip(lower=0.01)) if not isinstance(tot, int) else np.nan
        out["x_up_suma_d1"] = out["x_up_suma_lq"].diff(1) if not isinstance(tot, int) else np.nan
    df = pd.DataFrame(out, index=idx)
    return df.loc[:, df.notna().any()]

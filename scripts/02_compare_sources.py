"""Comparacion del CSV (GEOGloWS) contra las fuentes por API. Salida: results/ y figures/."""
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
EXT, RES, FIG = ROOT / "data/external", ROOT / "results", ROOT / "figures"
RES.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)


def load_csv():
    df = pd.read_csv(ROOT / "data/raw/retrospective_710148392.csv")
    df.columns = ["time", "csv"]
    df["time"] = pd.to_datetime(df["time"]).dt.tz_localize(None).dt.normalize()
    return df.set_index("time")["csv"]


def kge(sim, obs):
    r = np.corrcoef(sim, obs)[0, 1]
    a, b = sim.std() / obs.std(), sim.mean() / obs.mean()
    return 1 - np.sqrt((r - 1) ** 2 + (a - 1) ** 2 + (b - 1) ** 2)


def nse(sim, obs):
    return 1 - ((sim - obs) ** 2).sum() / ((obs - obs.mean()) ** 2).sum()


def main():
    q = load_csv()
    out = {}
    lines = []

    # 1) CSV vs API GEOGloWS (reproducibilidad)
    g = pd.read_csv(EXT / "geoglows_api_retro.csv", parse_dates=["time"])
    g["time"] = g["time"].dt.tz_localize(None).dt.normalize()
    g = g.set_index("time")["geoglows_api"]
    j = pd.concat([q, g], axis=1).dropna()
    lines.append(f"GEOGloWS API vs CSV: n={len(j)}, max|dif|={np.abs(j.csv - j.geoglows_api).max():.4f}, corr={j.corr().iloc[0,1]:.6f}")

    # 2) GloFAS (elegimos la celda con mejor correlacion)
    gc = pd.read_csv(EXT / "glofas_candidates.csv", parse_dates=["time"])
    rows = []
    for (la, lo), d in gc.groupby(["q_lat", "q_lon"]):
        s = d.set_index("time")["glofas"]
        jj = pd.concat([q, s], axis=1).dropna()
        if len(jj) > 100:
            rows.append(dict(q_lat=la, q_lon=lo, cell_lat=d.lat_cell.iloc[0], cell_lon=d.lon_cell.iloc[0],
                             n=len(jj), mean_glofas=jj.glofas.mean(), mean_csv=jj.csv.mean(),
                             corr=jj.corr().iloc[0, 1], kge=kge(jj.glofas, jj.csv), nse=nse(jj.glofas, jj.csv)))
    cells = pd.DataFrame(rows).sort_values("corr", ascending=False)
    # descartar celdas de tributarios menores (caudal medio < 50 m3/s): no son el cauce principal
    main = cells[cells.mean_glofas > 50]
    cells.to_csv(RES / "glofas_cells_comparison.csv", index=False)
    best = main.iloc[0]
    s = gc[(gc.q_lat == best.q_lat) & (gc.q_lon == best.q_lon)].set_index("time")["glofas"]
    lines.append(f"GloFAS mejor celda ({best.cell_lat},{best.cell_lon}): corr={best['corr']:.3f} KGE={best.kge:.3f} NSE={best.nse:.3f} "
                 f"media GloFAS={best.mean_glofas:.1f} vs CSV={best.mean_csv:.1f}")
    both = pd.concat([q, s], axis=1).dropna()
    both.columns = ["csv", "glofas"]
    # mensual
    m = both.resample("MS").mean()
    lines.append(f"GloFAS vs CSV mensual: corr={m.corr().iloc[0,1]:.3f}")
    # climatologia por mes
    clim = both.groupby(both.index.month).mean()
    clim.to_csv(RES / "climatology_monthly_csv_vs_glofas.csv")

    # 3) Precipitacion ERA5 y NASA POWER (promedio de la cuenca)
    e = pd.read_csv(EXT / "era5_precip_points.csv", parse_dates=["time"])
    p_era = e.groupby("time")["precipitation_sum"].mean().rename("era5_prec")
    pw = pd.read_csv(EXT / "nasa_power_precip_points.csv", parse_dates=["time"])
    p_pw = pw.groupby("time")["power_prec"].mean().rename("power_prec")
    P = pd.concat([q.rename("q"), p_era, p_pw], axis=1)
    lines.append(f"Precip ERA5 vs NASA POWER (cuenca) corr diaria={P[['era5_prec','power_prec']].dropna().corr().iloc[0,1]:.3f}")
    # correlacion cruzada caudal vs lluvia acumulada (ventanas) por rezago
    cc = []
    for win in (1, 7, 15, 30):
        pr = P["era5_prec"].rolling(win).sum()
        for lag in range(0, 61, 3):
            cc.append(dict(win=win, lag=lag, corr=P["q"].corr(pr.shift(lag))))
    cc = pd.DataFrame(cc)
    cc.to_csv(RES / "crosscorr_q_vs_era5_prec.csv", index=False)
    bcc = cc.loc[cc["corr"].idxmax()]
    lines.append(f"Mejor correlacion caudal-lluvia ERA5: ventana={int(bcc.win)}d rezago={int(bcc.lag)}d corr={bcc['corr']:.3f}")
    lines.append(f"Precip anual media cuenca ERA5={P.era5_prec.resample('YE').sum(min_count=300).mean():.0f} mm; POWER={P.power_prec.resample('YE').sum(min_count=300).mean():.0f} mm (1981+)")
    mm_ = P[['era5_prec','power_prec']].dropna().resample('MS').sum()
    lines.append(f"Precip ERA5 vs POWER mensual: corr={mm_.corr().iloc[0,1]:.3f}")

    # tendencias anuales
    ann = q.resample("YE").mean()
    ann.index = ann.index.year
    ann = ann.iloc[:-1]  # 2026 incompleto
    sl = np.polyfit(ann.index, ann.values, 1)[0]
    lines.append(f"Tendencia caudal medio anual CSV: {sl:.3f} m3/s por anio (1940-2025); media {ann.mean():.0f}")
    big = {int(y): float(v) for y, v in q.groupby(q.index.year).max().nlargest(5).items()}
    lines.append(f"Maximos anuales mas altos: {big}")

    # Figuras
    fig, ax = plt.subplots(3, 1, figsize=(11, 9))
    both.resample("MS").mean().plot(ax=ax[0], lw=0.9); ax[0].set_title("Caudal mensual: CSV GEOGloWS vs GloFAS (Open-Meteo)"); ax[0].set_ylabel("m3/s")
    clim.plot(ax=ax[1], marker="o"); ax[1].set_title("Climatologia mensual (1997+, solape con GloFAS)"); ax[1].set_xlabel("mes")
    ann.plot(ax=ax[2], marker=".", lw=0.8); ax[2].set_title("Caudal medio anual CSV"); ax[2].set_ylabel("m3/s")
    plt.tight_layout(); _safe_savefig(FIG / "01_comparacion_fuentes.png", dpi=130); plt.close()

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].scatter(both.glofas, both.csv, s=2, alpha=.3); ax[0].set_xscale("log"); ax[0].set_yscale("log")
    ax[0].set_xlabel("GloFAS"); ax[0].set_ylabel("CSV GEOGloWS"); ax[0].set_title("Dispersion diaria (log-log)")
    for w in (1, 7, 15, 30):
        d = cc[cc.win == w]; ax[1].plot(d.lag, d["corr"], label=f"{w}d")
    ax[1].legend(); ax[1].set_title("Corr. caudal vs lluvia ERA5 acumulada"); ax[1].set_xlabel("rezago (dias)")
    plt.tight_layout(); _safe_savefig(FIG / "02_dispersion_y_lluvia.png", dpi=130); plt.close()

    # dataset unificado para modelado
    full = pd.concat([q.rename("q_csv"), s.rename("q_glofas"), p_era, p_pw], axis=1)
    full.to_csv(RES / "dataset_unificado_diario.csv")
    (RES / "comparacion_fuentes.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

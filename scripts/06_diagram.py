"""Diagrama del flujo: entradas -> limpieza -> variables -> modelos -> salidas y metricas."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
INK = "#1b2a38"
COL = {"in": "#dcecf3", "clean": "#e4efd9", "feat": "#f5ecd0", "model": "#f7dcd7", "out": "#e6e0f1"}
EDGE = {"in": "#1f6f8b", "clean": "#5d8a3c", "feat": "#b58a1b", "model": "#c0392b", "out": "#6c4fa0"}

W, H = 7.5, 10.0
fig, ax = plt.subplots(figsize=(W, H))
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")


def box(x, y, w, h, title, lines, kind, fs=6.6, tfs=7.4):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.07", fc=COL[kind], ec=EDGE[kind], lw=1.0))
    ax.text(x + w / 2, y + h - 0.12, title, ha="center", va="top", fontsize=tfs * 1.12, fontweight="bold", color=INK)
    ax.text(x + 0.08, y + h - 0.40, "\n".join(lines), ha="left", va="top", fontsize=fs * 1.17, color=INK, linespacing=1.26)


def stage(y, label, kind):
    ax.text(0.05, y, label, ha="left", va="center", fontsize=9.4, fontweight="bold", color=EDGE[kind], zorder=1)
    ax.plot([0.05, W - 0.05], [y - 0.14, y - 0.14], color=EDGE[kind], lw=.7, alpha=.6)


def arrow(p, q, style="-|>", ls="-", color=INK, rad=0.0, lw=1.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=9, lw=lw, ls=ls, color=color, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=2))


# ---------- 1 ENTRADAS ----------
y1 = 9.62
stage(y1, "1  ENTRADAS", "in")
gap, x0 = 0.12, 0.05
bw = (W - 0.1 - 3 * gap) / 4
ins = [("CSV del usuario", ["GEOGloWS, caudal diario (m³/s)", "1940-01-01 a 2026-11-26", "31,742 días"]),
       ("API GEOGloWS", ["mismo ID de río, 31,743 días", "(+1 día: 11-27)", "solo para verificar el CSV"]),
       ("API ERA5", ["Open-Meteo Archive", "lluvia diaria, 5 puntos de la", "cuenca, 1940+ (31,746 días)"]),
       ("API NASA POWER", ["lluvia corregida, 5 puntos", "de la cuenca, 1981+", "(16,769 días), solo comparar"])]
for i, (t, l) in enumerate(ins):
    box(x0 + i * (bw + gap), 8.22, bw, 1.15, t, l, "in", fs=6.1, tfs=6.7)

# ---------- 2 LIMPIEZA ----------
y2 = 8.05
stage(y2, "2  LIMPIEZA Y UNIFICACIÓN  (scripts 01 y 02)", "clean")
box(0.05, 6.55, 3.55, 1.34, "Caudal del CSV", ["Fecha UTC → fecha sin zona", "0 duplicados, 0 huecos, 0 nulos", "0 valores ≤ 0 (mín. 5.1 m³/s)", "Crecidas se conservan (reales)", "Igual a la API: dif. máx. 0.0000"], "clean", fs=6.4)
box(3.75, 6.55, 3.55, 1.34, "Lluvia ERA5 y POWER", ["POWER: −999 → NaN", "ERA5 pedido en 5 tramos", "Promedio simple de los 5 puntos", "ERA5 (4.2 mm/d) ≠ POWER (2.9)", "Entrada del GRU: ERA5 (desde 1940)"], "clean", fs=6.4)
box(1.55, 5.78, 4.1, 0.55, "dataset_unificado_diario.csv", ["31,747 días: q_csv, era5_prec, power_prec"], "clean", fs=6.3, tfs=7.0)
arrow((1.8, 6.55), (2.6, 6.33)); arrow((5.5, 6.55), (4.6, 6.33))
for i, tx in enumerate((1.8, 1.8, 5.5, 5.5)):
    cx = x0 + i * (bw + gap) + bw / 2
    arrow((cx, 8.22), (tx, 7.89), color="#5b6770", lw=.8)

# ---------- 3 VARIABLES ----------
y3 = 5.55
stage(y3, "3  VARIABLES Y PARTICIÓN TEMPORAL  (script 03)", "feat")
box(0.05, 3.92, 2.28, 1.4, "Serie objetivo", ["y = log(caudal)", "clima = 3 armónicos anuales", "(solo con 1940-2015)", "anomalía a = y − clima", "ADF: estacionaria (p ≈ 1e-18)"], "feat", fs=6.3)
box(2.46, 3.92, 2.28, 1.4, "Entradas del GRU", ["anomalía estandarizada", "seno y coseno del día del año", "log(1 + lluvia ERA5) del día", "media móvil de 7 días de lluvia", "ventana de 30 días → 7 salidas"], "feat", fs=6.3)
box(4.87, 3.92, 2.28, 1.4, "Partición cronológica", [], "feat", fs=6.3)
ax.text(4.95, 4.98, "entrenamiento: 1940-2010 (GRU);", fontsize=6.6, va="center", color=INK)
ax.text(4.95, 4.85, "ARIMA, clima y GARCH: hasta 2015", fontsize=6.6, va="center", color=INK)
ax.text(4.95, 4.72, "validación 2011-2015 (parada temprana)", fontsize=6.6, va="center", color=INK)
bx, by, bwid = 4.97, 4.22, 2.08
t0, t1, t2, t3 = 1940, 2011, 2016, 2027
f = lambda v: bx + (v - t0) / (t3 - t0) * bwid
for a_, b_, c_, lab in [(t0, t1, "#9ec5d6", "entrenamiento"), (t1, t2, "#f0c46a", ""), (t2, t3, "#e08a7e", "")]:
    ax.add_patch(Rectangle((f(a_), by), f(b_) - f(a_), 0.26, fc=c_, ec=INK, lw=.6))
    if lab: ax.text((f(a_) + f(b_)) / 2, by + 0.13, lab, ha="center", va="center", fontsize=6.2, color=INK)
for yr, ha in ((t0, "left"), (t3, "right")):
    ax.text(f(yr) + (0.0), by - 0.05, str(yr if yr != t3 else 2026), ha=ha, va="top", fontsize=6.0, color=INK)
ax.text(6.0, 3.99, "rojo: prueba 2016-2026, 568 orígenes semanales", fontsize=6.4, ha="center", va="top", color=INK, style="italic")
arrow((3.6, 5.78), (1.19, 5.32)); arrow((3.6, 5.78), (3.6, 5.32)); arrow((3.6, 5.78), (6.0, 5.32))

# ---------- 4 MODELOS ----------
y4 = 3.7
stage(y4, "4  MODELOS", "model")
box(0.05, 2.1, 1.55, 1.4, "ARIMA(3,1,2)", ["sobre la anomalía", "elegido por BIC entre", "22 órdenes", "filtro de Kalman,", "parámetros fijos"], "model", fs=6.1)
box(1.85, 2.1, 1.55, 1.4, "MS-GARCH", ["2 regímenes, t-Student", "GARCH(1,1) por régimen", "+ cadena de Markov", "(filtro de Hamilton)", "sobre residuos de ARIMA"], "model", fs=6.1)
box(3.65, 2.1, 1.7, 1.4, "GRU", ["1 capa, 64 unidades", "(a) solo caudal", "(b) caudal + lluvia", "predice a(t+h) − a(t),", "h = 1…7; semilla 7"], "model", fs=6.1)
box(5.6, 2.1, 1.55, 1.4, "Referencias", ["Persistencia:", "a(t+h) = a(t)", "Climatología:", "anomalía = 0", "GARCH(1,1) simple"], "model", fs=6.1)
arrow((1.19, 3.92), (0.83, 3.5))
arrow((3.6, 3.92), (4.5, 3.5))
arrow((1.6, 2.8), (1.85, 2.8), color=EDGE["model"], lw=1.3)
ax.text(1.725, 3.15, "residuos", fontsize=6.2, ha="center", va="center", rotation=90, color=EDGE["model"], style="italic", zorder=6)

# ---------- 5 SALIDAS ----------
y5 = 1.88
stage(y5, "5  SALIDAS Y MÉTRICAS", "out")
box(0.05, 0.15, 2.26, 1.5, "Pronóstico a 1, 3 y 7 días", ["Salida: log(q) y caudal (m³/s)", "en 568 orígenes (2016-2026)", "Métricas:", "• RMSE de log(q)  (menor mejor)", "• NSE en m³/s  (mayor mejor)", "• MAE y RMSE en m³/s"], "out", fs=6.1)
box(2.43, 0.15, 2.3, 1.5, "Volatilidad", ["Salida: P(régimen alto) y", "desviación condicional por día", "Métricas:", "• AIC y BIC (dentro de muestra)", "• log-score fuera de muestra", "• cobertura del intervalo 90%"], "out", fs=6.1)
box(4.85, 0.15, 2.22, 1.5, "Datos y lluvia", ["CSV vs API GEOGloWS: dif. máx.", "Lluvia ERA5 vs POWER:", "correlación diaria y mensual", "Caudal vs lluvia: rezago"], "out", fs=6.1)
arrow((0.83, 2.1), (1.0, 1.65))
arrow((2.62, 2.1), (3.4, 1.65))
arrow((4.5, 2.1), (2.0, 1.65))
arrow((6.37, 2.1), (2.15, 1.65), color="#5b6770", lw=.8)
arrow((7.36, 6.55), (7.36, 1.55), ls=(0, (3, 2)), color="#5b6770", lw=.8)
ax.text(7.27, 4.1, "usa las 3 series para describir los datos", fontsize=6.0, rotation=90, ha="center", va="center", color="#5b6770", style="italic", zorder=6)

plt.subplots_adjust(0, 0, 1, 1)
for i in range(6):
    try:
        plt.savefig(FIG / "09_diagrama_flujo.png", dpi=190); break
    except OSError:
        import time; time.sleep(1.5)
print("ok")

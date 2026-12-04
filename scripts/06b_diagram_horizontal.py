"""Diagrama horizontal del flujo (entradas -> limpieza -> variables -> modelos -> validacion y salidas) para las diapositivas.
Mismo contenido que el diagrama vertical del PDF (06_diagram.py), actualizado con LightGBM, LSTM, stacking y la validacion agrupada,
y dibujado al tamano real de la diapositiva (14.6 x 6.0 cm) para que el texto se lea."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
INK = "#10202B"
STAGES = [
    ("ENTRADAS", "#0B7285", "#E2F3F5", [
        ("Caudal estimado", ["GEOGloWS, 1940–2026", "31 742 días"]),
        ("Lluvia", ["ERA5 y NASA POWER", "5 puntos de la cuenca"]),
        ("Adicionales", ["8 tramos aguas arriba", "ONI (El Niño / La Niña)"])]),
    ("LIMPIEZA", "#2F8F5B", "#E4F2EA", [
        ("Controles", ["0 duplicados, 0 huecos", "fechas sin zona UTC"]),
        ("Huecos ≤ 7 días", ["se interpolan en log"]),
        ("Dataset diario", ["caudal + lluvia + extras"])]),
    ("VARIABLES", "#E08A1E", "#FBF0DC", [
        ("Anomalía de log q", ["clima: 3 armónicos"]),
        ("Rezagos y lluvia", ["acumulada de 1 a 60 días"]),
        ("Eventos", ["q sobre P90, P95 y P99"])]),
    ("MODELOS", "#B83A2E", "#F8E3E0", [
        ("Persistencia y ARIMA(X)", []),
        ("GRU y LSTM", []),
        ("LightGBM", []),
        ("Stacking + calibración", []),
        ("MS-GARCH", ["incertidumbre"])]),
    ("EVALUACIÓN", "#0E4F6B", "#DDE9EF", [
        ("Hold-out 2016+", ["umbrales en 2011–2015"]),
        ("K-fold por años", ["86 años, con embargo"]),
        ("Métricas", ["RMSE, FN/FP, F2, costo", "IC por bootstrap de años"])]),
]

W_IN, H_IN = 14.6 / 2.54, 6.0 / 2.54
fig, ax = plt.subplots(figsize=(W_IN, H_IN))
ax.set_xlim(0, 100); ax.set_ylim(0, 41.1); ax.axis("off")
plt.subplots_adjust(0, 0, 1, 1)
col_w, gap = 17.6, 3.0
top, bot = 35.2, 0.6

for i, (name, edge, fill, boxes) in enumerate(STAGES):
    x = i * (col_w + gap)
    # cabecera de la etapa
    ax.add_patch(FancyBboxPatch((x, 36.6), col_w, 4.1, boxstyle="round,pad=0,rounding_size=0.9", fc=edge, ec="none"))
    ax.text(x + col_w / 2, 38.65, f"{i + 1}  {name}", ha="center", va="center", fontsize=5.1, fontweight="bold", color="white")
    n = len(boxes)
    bgap = 1.1
    bh = (top - bot - bgap * (n - 1)) / n
    for j, (title, lines) in enumerate(boxes):
        y = top - (j + 1) * bh - j * bgap
        ax.add_patch(FancyBboxPatch((x, y), col_w, bh, boxstyle="round,pad=0,rounding_size=0.9", fc=fill, ec=edge, lw=0.6))
        if lines:
            ax.text(x + 0.9, y + bh - 1.0, title, ha="left", va="top", fontsize=5.8, fontweight="bold", color=INK)
            ax.text(x + 0.9, y + bh - 3.7, "\n".join(lines), ha="left", va="top", fontsize=5.1, color=INK, linespacing=1.3)
        else:
            ax.text(x + col_w / 2, y + bh / 2, title, ha="center", va="center", fontsize=5.0, fontweight="bold", color=INK)
    if i < len(STAGES) - 1:
        ax.add_patch(FancyArrowPatch((x + col_w + 0.35, 20.5), (x + col_w + gap - 0.35, 20.5), arrowstyle="-|>", mutation_scale=7, lw=1.0, color=INK))

for k in range(6):
    try:
        plt.savefig(FIG / "09b_diagrama_flujo_horizontal.png", dpi=420); break
    except OSError:
        import time; time.sleep(1.5)
print("ok")

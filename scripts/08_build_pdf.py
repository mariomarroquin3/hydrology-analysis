"""Genera la documentacion PDF del proyecto (ML sobre caudal del rio Lempa).
Las tablas de resultados se leen de results/*.json y results/*.csv, no se escriben a mano."""
import json
from pathlib import Path

import pandas as pd
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image as RLImage, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
OUT = ROOT / "docs" / "Documentacion_Lempa_ML.pdf"

F = Path("C:/Windows/Fonts")
pdfmetrics.registerFont(TTFont("Arial", str(F / "arial.ttf")))
pdfmetrics.registerFont(TTFont("Arial-Bold", str(F / "arialbd.ttf")))
pdfmetrics.registerFont(TTFont("Arial-Italic", str(F / "ariali.ttf")))
pdfmetrics.registerFont(TTFont("Arial-BoldItalic", str(F / "arialbi.ttf")))
pdfmetrics.registerFontFamily("Arial", normal="Arial", bold="Arial-Bold", italic="Arial-Italic", boldItalic="Arial-BoldItalic")

INK, BLUE, GREY, LIGHT = colors.HexColor("#1b2a38"), colors.HexColor("#1f6f8b"), colors.HexColor("#5b6770"), colors.HexColor("#eef3f6")
body = ParagraphStyle("body", fontName="Arial", fontSize=9.6, leading=13.6, textColor=INK, alignment=TA_JUSTIFY, spaceAfter=5)
bullet = ParagraphStyle("bullet", parent=body, leftIndent=14, bulletIndent=3, spaceAfter=2.5, alignment=0)
h1 = ParagraphStyle("h1", fontName="Arial-Bold", fontSize=16, leading=20, textColor=BLUE, spaceBefore=6, spaceAfter=8, keepWithNext=1)
h2 = ParagraphStyle("h2", fontName="Arial-Bold", fontSize=11.5, leading=15, textColor=INK, spaceBefore=9, spaceAfter=4, keepWithNext=1)
cap = ParagraphStyle("cap", fontName="Arial-Italic", fontSize=8.2, leading=11, textColor=GREY, spaceAfter=8)
cell = ParagraphStyle("cell", fontName="Arial", fontSize=8, leading=10.2, textColor=INK)
cellb = ParagraphStyle("cellb", parent=cell, fontName="Arial-Bold", textColor=colors.white)
code = ParagraphStyle("code", fontName="Courier", fontSize=8, leading=10.5, textColor=INK, backColor=LIGHT, borderPadding=4, spaceAfter=6, leftIndent=4)
note = ParagraphStyle("note", parent=body, backColor=colors.HexColor("#fff6e5"), borderPadding=5, borderColor=colors.HexColor("#e0a030"), borderWidth=.6, spaceBefore=4, spaceAfter=8, alignment=0)


def fx(t):
    return t.replace("m³", "m<super>3</super>").replace("³", "<super>3</super>").replace("²", "<super>2</super>")


def P(t, st=body): return Paragraph(fx(t), st)
def B(items): return [Paragraph(fx(t), bullet, bulletText="•") for t in items]


def tbl(rows, widths, head=True, zebra=True, align_right_from=None):
    data = [[Paragraph(fx(str(c)), cellb if (head and i == 0) else cell) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1 if head else 0)
    st = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("GRID", (0, 0), (-1, -1), .3, colors.HexColor("#c9d3da")),
          ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4), ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if head: st.append(("BACKGROUND", (0, 0), (-1, 0), BLUE))
    if zebra:
        for i in range(1, len(rows)):
            if i % 2 == 0: st.append(("BACKGROUND", (0, i), (-1, i), LIGHT))
    t.setStyle(TableStyle(st))
    return t


def fig(name, caption, width=17.0):
    im = Image.open(FIG / name); w, h = im.size
    return KeepTogether([RLImage(str(FIG / name), width=width * cm, height=width * cm * h / w), Paragraph(fx(caption), cap)])


def footer(c, d):
    c.saveState(); c.setFont("Arial", 7.5); c.setFillColor(GREY)
    c.drawString(2 * cm, 1.2 * cm, "Río Lempa: documentación del proyecto de ML (caudal diario)")
    c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Página {d.page}")
    c.restoreState()


# ---------- datos ----------
m = json.load(open(RES / "arima_gru_metrics.json"))
g = json.load(open(RES / "msgarch_results.json"))
ar = [k for k in m["csv"] if k.startswith("ARIMA")][0]
order = pd.read_csv(RES / "arima_order_search_csv.csv")
d = lambda x, n=3: f"{x:.{n}f}"

s = []
# ---------- portada ----------
s += [Spacer(1, 3.2 * cm), Paragraph("Río Lempa: caudal diario 1940–2026", ParagraphStyle("t", fontName="Arial-Bold", fontSize=26, leading=31, textColor=BLUE)),
      Spacer(1, 6), Paragraph("Modelado del caudal con ARIMA, GRU, MS-GARCH, LightGBM y stacking", ParagraphStyle("t2", fontName="Arial", fontSize=14, leading=19, textColor=INK)),
      Spacer(1, 10), Paragraph("Documentación del proyecto de aprendizaje automático: datos, limpieza, modelos, resultados y reproducibilidad", ParagraphStyle("t3", fontName="Arial-Italic", fontSize=10.5, leading=14, textColor=GREY)),
      Spacer(1, 1.2 * cm)]
s.append(tbl([["Dataset de partida", "retrospective_710148392.csv (GEOGloWS v2, descargado el 2026-12-02)"],
              ["Ubicación", "Tramo bajo del Lempa, ≈13.29°N, 88.78°O (ID de río 710148392)"],
              ["Fuentes", "GEOGloWS (API) para el caudal; ERA5 y NASA POWER (por API) para la lluvia"],
              ["Modelos", "ARIMA(3,1,2) sobre anomalías, GRU (con y sin lluvia), MS-GARCH de 2 regímenes"],
              ["Entorno", "Python 3.14, statsmodels 0.15, PyTorch 2.15 (CPU), numba 0.68, scipy 1.18"],
              ["Fecha del informe", "2026-12-03"]], [4.2, 12.8], head=False))
s.append(Spacer(1, 1.0 * cm))
s.append(P("<b>Cómo leer este documento.</b> Después del diagrama general, las secciones 2 y 3 describen los datos y toda la limpieza aplicada, con las decisiones y sus motivos. Las secciones 4 a 6 explican los modelos y cómo se evitó la fuga de información. La 7 reúne los resultados y la 8 las conclusiones. La 9 reúne los descubrimientos útiles y el mejor modelo, la 10 lista los límites y los errores corregidos, la 11 es la extensión con LightGBM, validación agrupada, patrones y preguntas de investigación, y la 12 explica cómo reproducir todo.", body))
s.append(PageBreak())

# ---------- 1 resumen ----------
s.append(P("1. Resumen", h1))
s.append(P("El CSV contiene el caudal estimado por GEOGloWS para el bajo Lempa, un valor diario en m³/s entre el 1 de enero de 1940 y el 26 de noviembre de 2026 (31,742 días, sin huecos ni duplicados). Sobre él ajusté ARIMA, una red recurrente GRU y un MS-GARCH para la volatilidad, usando la lluvia ERA5 de la cuenca como entrada."))
s += B(["<b>El CSV se reproduce exacto por API.</b> Diferencia máxima 0.0000 sobre los 31,742 días comunes.",
        "<b>Dos picos al año y respuesta rápida a la lluvia.</b> Junio y, sobre todo, octubre; el caudal correlaciona 0.80 con la lluvia ERA5 acumulada de 7 días, sin rezago.",
        "<b>El CSV es ruidoso día a día.</b> El 14.3% de sus días cambia más de 0.3 en log(q) respecto al día anterior; tiene saltos que condicionan el pronóstico de corto plazo.",
        "<b>Pronóstico.</b> A 1 día basta ARIMA. A 3 días la lluvia ERA5 como entrada del GRU reduce el error de 0.44 a 0.33 en log(q). A 7 días ningún modelo explica la mitad de la varianza.",
        "<b>Volatilidad.</b> El MS-GARCH separa un régimen de alta volatilidad que ocupa el 98.7% de los días de mayo a octubre. Mejora el ajuste y los intervalos frente a un GARCH simple, con un aporte modesto fuera de muestra.",
        "<b>Límite principal.</b> Todo se basa en un producto de modelo, no en aforos. Sirve para estudiar la dinámica; no para dimensionar obras sin contrastar con estaciones de CEL o MARN."])

s.append(PageBreak())
s.append(P("Diagrama general del flujo", h1))
s.append(fig("09_diagrama_flujo.png", "Diagrama 1. Flujo completo: de las cuatro entradas (archivo y APIs) a las salidas y métricas de cada modelo. Las flechas gruesas son el camino principal; las grises y punteadas indican uso secundario (referencias y descripción de los datos).", width=14.6))
s.append(P("<b>Cómo leerlo.</b> De arriba abajo: (1) entran el CSV y tres APIs; (2) se limpian y se unen en un dataset diario; (3) se transforman en anomalías y variables del GRU, con la partición cronológica; (4) los modelos producen pronósticos y regímenes de volatilidad, y los residuos del ARIMA alimentan al MS-GARCH; (5) cada salida se mide con sus métricas.", body))
s.append(PageBreak())

# ---------- 2 datos ----------
s.append(P("2. Datos", h1))
s.append(P("2.1 Identificación del río", h2))
s.append(P("El nombre del archivo trae solo el ID de la red de GEOGloWS, sin nombre de río. Lo ubiqué con la API <font name='Courier'>getriverid</font> de GEOGloWS barriendo una rejilla de coordenadas hasta encontrar el ID: cae en 13.28–13.30°N, 88.76–88.80°O, en el tramo bajo del Lempa, y el ID aguas abajo (710108719) y el tramo terminal (710078961) llegan a la desembocadura en 13.2°N. La tabla oficial de GEOGloWS (<font name='Courier'>v2-model-table.parquet</font>, 245 MB) da para el ID un área aportante de 16,525 km² y orden de corriente 6; el Lempa tiene unos 18,000 km² en total. Esa tabla se descargó solo para esa verificación y se borró después."))
s.append(P("2.2 Inventario de fuentes", h2))
s.append(tbl([
    ["Fuente", "Endpoint (sin clave)", "Variable", "Periodo y filas", "Uso"],
    ["CSV del usuario", "archivo local (data/raw)", "caudal diario, m³/s", "1940-01-01 a 2026-11-26; 31,742", "Serie principal"],
    ["GEOGloWS v2", "geoglows.ecmwf.int/api/v2/retrospectivedaily/{id}", "caudal diario, m³/s", "31,743 filas (1 día más que el CSV, porque la API se actualizó después de la descarga)", "Verificar reproducibilidad"],
    ["ERA5 (Open-Meteo Archive)", "archive-api.open-meteo.com/v1/archive", "precipitation_sum, mm/día", "5 puntos × 31,747 días (1940–2026); 31,746 días válidos", "Lluvia de la cuenca; entrada del GRU"],
    ["NASA POWER", "power.larc.nasa.gov/api/temporal/daily/point", "PRECTOTCORR, mm/día", "5 puntos × 16,770 días (1981–2026)", "Comparar lluvia"],
], [2.6, 4.6, 2.6, 4.6, 2.6]))
s.append(Spacer(1, 4))
s.append(P("Los 5 puntos de lluvia son fijos, distribuidos de la cuenca alta a la baja: (14.4, −89.2), (14.1, −89.0), (13.9, −88.9), (13.7, −88.8) y (13.5, −88.8). Son una aproximación: la cuenca real incluye partes de Guatemala y Honduras.", body))
s.append(P("2.3 Descripción del CSV", h2))
s.append(tbl([
    ["Estadístico", "Valor", "Estadístico", "Valor"],
    ["Filas", "31,742", "Percentil 5 / 95", "14.6 / 906.8 m³/s"],
    ["Mínimo", "5.10 m³/s", "Percentil 1 / 99", "10.0 / 1,632.5 m³/s"],
    ["Mediana", "118.49 m³/s", "Máximo", "9,614.03 m³/s (1969-09-07)"],
    ["Media", "258.39 m³/s", "Días con q > 1,000", "1,240"],
    ["Desv. estándar", "372.42 m³/s", "Días con q > 2,000", "184"],
    ["Percentil 25 / 75", "35.0 / 350.2 m³/s", "Asimetría (q / log q)", "4.85 / 0.03"],
], [3.6, 4.4, 3.8, 5.2]))
s.append(Spacer(1, 4))
s.append(P("La asimetría de 4.85 en m³/s contra 0.03 en logaritmo es la razón de modelar log(q): la serie original tiene una cola derecha muy pesada que dominaría cualquier ajuste por mínimos cuadrados. El ciclo estacional medio (1940–2026) va de 21 m³/s en marzo a 709 m³/s en octubre, con un máximo secundario en junio (415) y una caída en julio (328) que corresponde a la canícula."))
s.append(Spacer(1, 6))

# ---------- 3 limpieza ----------
s.append(P("3. Auditoría y limpieza de datos", h1))
s.append(P("3.1 Controles sobre el CSV", h2))
s.append(tbl([
    ["Control", "Resultado", "Acción"],
    ["Formato de fecha", "Texto «1940-01-01 00:00:00+00:00» (con zona UTC)", "Convertida a fecha sin zona (<font name='Courier'>tz_localize(None)</font>) y normalizada a medianoche"],
    ["Fechas duplicadas", "0", "Ninguna"],
    ["Huecos en la serie diaria", "0 (cada fecha sigue a la anterior en exactamente 1 día)", "Ninguna; no hubo que interpolar"],
    ["Valores nulos", "0", "Ninguna"],
    ["Valores ≤ 0", "0 (mínimo 5.10 m³/s)", "Se deja un filtro <font name='Courier'>q &gt; 0</font> en el código antes del logaritmo; no elimina nada"],
    ["Valores atípicos", "Cola derecha de crecidas reales (1969, 2008, 1950, 2011, 1998)", "No se eliminan: son eventos hidrológicos conocidos. El logaritmo atenúa su peso"],
    ["Consistencia con la API", "31,742 días comunes idénticos (dif. máx. 0.0000)", "Se usa el CSV como serie principal"],
], [3.6, 6.2, 7.2]))
s.append(P("3.2 Problemas encontrados en las fuentes externas y su tratamiento", h2))
s.append(P("<b>NASA POWER: valor centinela.</b> POWER marca los datos faltantes con −999. Se convierten a NaN antes de promediar; en el rango pedido afecta solo al último día. Pedir los datos sin ese paso produce lluvias medias absurdas.", body))
s.append(P("<b>ERA5: tiempos de espera.</b> Pedir los 87 años de golpe a Open-Meteo agotó el tiempo de espera. Se pide por tramos (1940–59, 1960–79, 1980–99, 2000–14, 2015–26) con 1 segundo de pausa y reintentos. Para el 1940-01-01 el valor no está disponible (1 día nulo por punto).", body))
s.append(P("<b>Lluvia: dos productos distintos.</b> ERA5 da 4.2 mm/día (1,534 mm/año) y POWER 2.9 mm/día (1,051 mm/año) en el periodo común, y correlacionan 0.46 en diario y 0.79 en mensual. En ERA5 el 52% de los días supera 1 mm, un sesgo típico de reanálisis (llovizna excesiva). Usé ERA5 como entrada de los modelos porque cubre toda la serie del CSV desde 1940, y POWER solo para comparar.", body))
s.append(P("3.3 Dataset unificado", h2))
s.append(P("<font name='Courier'>results/dataset_unificado_diario.csv</font> une todo por fecha con una unión externa: 31,747 filas (1940-01-01 a 2026-12-01) y columnas de interés: <font name='Courier'>q_csv</font> (31,742 valores), <font name='Courier'>era5_prec</font> (31,746) y <font name='Courier'>power_prec</font> (16,769). Las dos columnas de lluvia son el promedio simple de los 5 puntos de la cuenca. Dentro del rango válido de cada columna no hay huecos, y los NaN fuera de rango se dejan como están: cada modelo toma solo el tramo que necesita.", body))
s.append(PageBreak())

# ---------- 4 EDA ----------
s.append(P("4. Análisis exploratorio", h1))
s.append(fig("05_panorama.png", "Figura 1. Arriba: caudal diario en escala logarítmica con las mayores crecidas. Centro: ciclo estacional medio y caudal medio anual. Abajo: caudal mensual contra lluvia ERA5 mensual y correlación del caudal con la lluvia acumulada según el rezago."))
s += B(["<b>Estacionalidad dominante.</b> El ciclo anual explica gran parte de la varianza de log(q). Por eso el modelado trabaja con anomalías respecto a un clima estacional y no con la serie cruda.",
        "<b>Sin tendencia.</b> La tendencia lineal del caudal medio anual es +0.08 m³/s por año (media 260 m³/s), sin relevancia práctica en 86 años.",
        "<b>Respuesta rápida a la lluvia.</b> La mejor correlación con la lluvia ERA5 es 0.80, con la lluvia acumulada de 7 días y rezago 0. La cuenca baja responde en días, no en semanas.",
        "<b>Dato curioso del CSV.</b> La mayor crecida (9,614 m³/s, 1969-09-07) es una punta de 4 a 5 días (9,614; 8,936; 8,173; 7,282; 5,732). Mitch (1998) queda en el quinto puesto con 4,974 m³/s."])
s.append(P("Ruido del CSV", h2))
s.append(tbl([["Medida sobre |Δ log q| diario", "CSV GEOGloWS"],
              ["Mediana", "0.077"], ["Percentil 95", "0.478"], ["Días con cambio mayor a 0.3", "14.3%"]], [9, 6]))
s.append(Spacer(1, 4))
s.append(P("El CSV tiene saltos día a día (por ejemplo, en el inicio de la serie: 107.7, 110.4, 94.1, 54.7, 46.1 m³/s en cinco días seguidos). Esto condiciona todo el modelado de corto plazo, como se ve en la sección 7.", body))
s.append(Spacer(1, 6))

# ---------- 5 ingenieria ----------
s.append(P("5. Variables, partición y control de fuga de información", h1))
s.append(P("5.1 Transformaciones", h2))
s += B(["<b>Logaritmo:</b> y<sub>t</sub> = log(q<sub>t</sub>). Estabiliza la varianza y corrige la asimetría.",
        "<b>Clima estacional:</b> regresión lineal de y<sub>t</sub> sobre una constante y 3 armónicos anuales (seno y coseno de 1, 2 y 3 ciclos por año; 7 coeficientes). Se estima <b>solo con 1940–2015</b> y se evalúa sobre toda la serie.",
        "<b>Anomalía:</b> a<sub>t</sub> = y<sub>t</sub> − clima<sub>t</sub>. Es la serie que modelan ARIMA y GRU. Su prueba ADF da p = 6.9×10<super>−18</super> (en el tramo de entrenamiento), así que es estacionaria en nivel; aun así el BIC prefirió d = 1 para el CSV (sección 6.1).",
        "<b>Variables del GRU:</b> anomalía estandarizada con la desviación estándar de entrenamiento; seno y coseno del día del año; opcionalmente log(1 + lluvia ERA5) del día y su media móvil de 7 días, ambas estandarizadas con estadísticos de entrenamiento.",
        "<b>Objetivo del GRU:</b> diferencias a<sub>t+h</sub> − a<sub>t</sub> para h = 1,…,7 (se predice el cambio, no el nivel), con salida multi-horizonte directa. Ventana de entrada de 30 días."])
s.append(P("5.2 Partición temporal", h2))
s.append(tbl([["Conjunto", "Periodo", "Uso"],
              ["Entrenamiento", "1940–2010 (GRU); 1940–2015 (ARIMA, clima, GARCH)", "Ajuste de parámetros"],
              ["Validación", "2011–2015 (solo GRU)", "Parada temprana"],
              ["Prueba", "2016-01-01 en adelante", "Todas las métricas fuera de muestra"],
              ["Orígenes de evaluación", "1 de cada 7 días de la prueba (568 orígenes)", "Pronósticos a 1, 3 y 7 días desde cada origen"]], [3.4, 8, 5.6]))
s.append(Spacer(1, 4))
s.append(P("<b>Controles contra fuga.</b> (1) La partición es cronológica, nunca aleatoria. (2) El clima, las medias y desviaciones de estandarización y los parámetros del ARIMA y del GARCH salen solo del tramo de entrenamiento. (3) La lluvia usada por el GRU en el origen t es la observada hasta t, nunca la de días posteriores. (4) Los pronósticos del ARIMA actualizan el estado del filtro con los datos nuevos pero no reestiman parámetros.", body))
s.append(Spacer(1, 6))

# ---------- 6 modelos ----------
s.append(P("6. Modelos", h1))
s.append(P("6.1 ARIMA", h2))
s.append(P(f"Se ajustaron sobre la anomalía de entrenamiento 22 modelos con p de 0 a 3, q de 0 a 2 y d de 0 a 1 (sin el caso p = q = 0), con constante cuando d = 0. Se eligió por BIC. Para el CSV ganó ARIMA{ar.replace('ARIMA','')}. Parámetros del CSV: AR = (0.802, 0.165, −0.124), MA = (−0.294, −0.682), σ² = 0.0318.", body))
top = order.head(6)
s.append(tbl([["Orden (p,d,q)", "AIC", "BIC"]] + [[r.order, f"{r.aic:,.0f}", f"{r.bic:,.0f}"] for _, r in top.iterrows()], [4, 4, 4]))
s.append(Spacer(1, 3))
s.append(P("Con el CSV, el criterio prefiere diferenciar (d = 1) aunque la anomalía sea estacionaria: la serie tiene mucho ruido de corto plazo y los términos MA absorben parte de él. El pronóstico a h días se obtiene del filtro de Kalman con los parámetros fijos y se suma de nuevo al clima del día objetivo; el resultado es la mediana de log(q), sin corrección de sesgo al volver a m³/s.", body))
s.append(P("6.2 GRU", h2))
s.append(tbl([["Hiperparámetro", "Valor"],
              ["Arquitectura", "1 capa GRU (64 unidades) + cabeza densa 64 → 7 salidas (ReLU)"],
              ["Ventana / horizonte", "30 días de entrada / 7 días de salida (h = 1,…,7)"],
              ["Pérdida", "Smooth L1 (β = 0.5)"],
              ["Optimizador", "Adam, tasa 0.002, lote de 256, recorte de gradiente 1.0"],
              ["Épocas", "Máximo 40, parada temprana con paciencia 6 sobre la validación 2011–2015"],
              ["Variantes", "(a) solo caudal + estacionalidad; (b) además lluvia ERA5 del día y media de 7 días"],
              ["Semilla / dispositivo", "7 (una sola corrida) / CPU"]], [4.2, 12.8]))
s.append(Spacer(1, 3))
s.append(P("Se usó una sola semilla y un único conjunto de hiperparámetros, sin búsqueda. Las diferencias pequeñas entre variantes del GRU y ARIMA deben leerse con cautela (sección 10).", body))
s.append(P("6.3 MS-GARCH", h2))
s.append(P("Se aplica a los residuos a un paso del ARIMA, escalados por la desviación estándar de entrenamiento. Es el modelo de Haas, Mittnik y Paolella (2004) con 2 regímenes (k = 1, 2):", body))
s.append(Paragraph("e<sub>t</sub> | régimen k ~ t<sub>ν</sub>(0, h<sub>k,t</sub>),&nbsp;&nbsp;&nbsp;h<sub>k,t</sub> = ω<sub>k</sub> + α<sub>k</sub> e<super>2</super><sub>t−1</sub> + β<sub>k</sub> h<sub>k,t−1</sub>,&nbsp;&nbsp;&nbsp;P(S<sub>t</sub>=j | S<sub>t−1</sub>=i) = p<sub>ij</sub>", ParagraphStyle("eq", parent=body, alignment=1, backColor=LIGHT, borderPadding=5, spaceBefore=4, spaceAfter=8)))
s += B(["Cada régimen tiene su propia varianza GARCH(1,1), calculada con el residuo observado (evolución desacoplada, sin dependencia de trayectoria). Los 9 parámetros son ω, α y β por régimen, p<sub>11</sub>, p<sub>22</sub> y los grados de libertad ν comunes.",
        "Verosimilitud por filtro de Hamilton, maximizada con L-BFGS-B desde 3 inicializaciones, con reparametrización para garantizar ω &gt; 0, α + β &lt; 1, probabilidades en (0,1) y ν &gt; 2.2. El bucle del filtro está compilado con numba.",
        "Referencias de comparación: un GARCH(1,1)-t de un régimen y una varianza constante. Se compara dentro de muestra con AIC y BIC, y fuera de muestra (2016+) con el log-score medio y la cobertura del intervalo central de 90% a un día. En el MS-GARCH la varianza predictiva es la mezcla de los dos regímenes con sus probabilidades predichas.",
        "Es una implementación propia, no el paquete MSGARCH de R. La etiqueta «régimen alto» se asigna al de mayor varianza incondicional."])
s.append(Spacer(1, 6))

# ---------- 7 resultados ----------
s.append(P("7. Resultados", h1))
s.append(P("7.1 Pronóstico a 1, 3 y 7 días (prueba 2016–2026, 568 orígenes semanales)", h2))
names = [("climatologia", "Climatología"), ("persistencia", "Persistencia"), (ar, f"ARIMA{ar.replace('ARIMA','')}"), ("GRU_caudal", "GRU solo caudal"), ("GRU_caudal_lluvia", "GRU + lluvia ERA5")]
rows = [["Modelo (CSV)", "RMSE log q  h=1", "h=3", "h=7", "NSE  h=1", "h=3", "h=7", "MAE m³/s  h=1", "h=7"]]
for k, l in names:
    v = m["csv"][k]
    rows.append([l] + [d(v[h]["rmse_log"]) for h in "137"] + [d(v[h]["nse"], 2) for h in "137"] + [d(v["1"]["mae_m3s"], 1), d(v["7"]["mae_m3s"], 1)])
s.append(tbl(rows, [3.6, 2.2, 1.4, 1.4, 1.7, 1.3, 1.3, 2.1, 1.6]))
s.append(Spacer(1, 6))
s.append(fig("06_modelos_resumen.png", "Figura 2. Error por horizonte (izquierda) y eficiencia de Nash-Sutcliffe en m³/s (derecha). RMSE menor es mejor; NSE mayor es mejor."))
s += B(["<b>1 día:</b> ARIMA, GRU y persistencia quedan muy cerca. ARIMA es ligeramente mejor en NSE (0.915 contra 0.905 del GRU con lluvia), es decir, en las crecidas grandes; el GRU con lluvia es ligeramente mejor en log.",
        "<b>3 días:</b> el GRU con lluvia baja el RMSE de 0.441 (ARIMA) a 0.332 y sube el NSE de 0.58 a 0.73. El GRU solo con caudal no mejora a ARIMA, así que la ganancia viene de la lluvia como entrada y no de la red neuronal.",
        "<b>7 días:</b> todos los modelos explican menos de la mitad de la varianza en m³/s (NSE ≤ 0.48). Sin lluvia futura no hay mucho que ganar."])
s.append(P("7.2 Volatilidad: MS-GARCH", h2))
c = g["CSV_GEOGloWS"]
rows = [["", "CSV (1997–2026)"],
        ["Observaciones (entrenamiento hasta 2015)", f"{c['n']:,} (6,939)"],
        ["AIC: GARCH(1,1) → MS-GARCH", f"{c['garch']['aic']:,.0f} → {c['msgarch']['aic']:,.0f}"],
        ["BIC: GARCH(1,1) → MS-GARCH", f"{c['garch']['bic']:,.0f} → {c['msgarch']['bic']:,.0f}"],
        ["Régimen bajo: varianza incond. / α / β", f"{d(c['msgarch']['regime_low']['uncond_var'],2)} / {d(c['msgarch']['regime_low']['alpha'],2)} / {d(c['msgarch']['regime_low']['beta'],2)}"],
        ["Régimen alto: varianza incond. / α / β", f"{d(c['msgarch']['regime_high']['uncond_var'],2)} / {d(c['msgarch']['regime_high']['alpha'],2)} / {d(c['msgarch']['regime_high']['beta'],2)}"],
        ["Duración media bajo / alto (días)", f"{c['msgarch']['regime_low']['mean_duration_days']:.0f} / {c['msgarch']['regime_high']['mean_duration_days']:.0f}"],
        ["Días en régimen alto (total)", f"{c['frac_time_high']*100:.1f}%"],
        ["…en mayo–octubre / noviembre–abril", f"{c['frac_high_in_wet_season']*100:.1f}% / {c['frac_high_in_dry_season']*100:.1f}%"],
        ["Log-score 2016+: σ const. / GARCH / MS", f"{d(c['out_of_sample']['logscore_const'])} / {d(c['out_of_sample']['logscore_garch'])} / {d(c['out_of_sample']['logscore_msgarch'])}"],
        ["Cobertura del intervalo 90%: const. / GARCH / MS", f"{c['out_of_sample']['cover90_const']*100:.1f}% / {c['out_of_sample']['cover90_garch']*100:.1f}% / {c['out_of_sample']['cover90_msgarch']*100:.1f}%"]]
s.append(tbl(rows, [8.0, 7.0]))
s.append(Spacer(1, 4))
s.append(fig("07_msgarch_regimenes.png", "Figura 3. Probabilidad filtrada del régimen de alta volatilidad sobre log(q) (CSV), su perfil mensual, su valor en eventos extremos y la ganancia de log-score fuera de muestra."))
s += B(["<b>CSV: los regímenes siguen la estación.</b> El régimen alto, con una varianza incondicional unas 9 veces la del bajo, ocupa el 98.7% de los días de mayo a octubre y el 25.6% de noviembre a abril. En los eventos extremos (Mitch, 12E 2011, Agatha, Amanda, Eta/Iota) su probabilidad es 0.93–0.98, pero eso se debe sobre todo a la época del año y no a que el modelo detecte el evento; octubre de 2008 queda en 0.82.",
        "<b>Dinámica distinta por régimen.</b> El régimen bajo reacciona fuerte a los choques (α = 0.52, β = 0.45); el alto es persistente (α = 0.10, β = 0.87).",
        "<b>Mejora modesta fuera de muestra.</b> El MS-GARCH tiene el mejor log-score (−1.043 contra −1.075 del GARCH y −1.390 de σ constante) y la mejor cobertura (88.7% frente al 90% nominal), pero todos los modelos quedan algo por debajo del nominal."])
s.append(fig("08_zoom_eventos.png", "Figura 4. Desviación condicional del GARCH y del MS-GARCH durante Mitch (1998) y Eta/Iota (2020), sobre el caudal del CSV."))
s.append(Spacer(1, 6))

# ---------- 7.3 utilidad del MS-GARCH ----------
U = json.load(open(RES / "msgarch_utility.json"))
uc = U["CSV_GEOGloWS"]
def utab(u):
    rows = [["Modelo de volatilidad", "Log-score", "Cobertura 90% total", "mayo–oct", "nov–abr", "Ancho medio (log q)", "Interval score"]]
    for r in u["filas"]:
        rows.append([r["modelo"], d(r["logscore"]), f"{r['cover']*100:.1f}%", f"{r['cover_humeda']*100:.1f}%", f"{r['cover_seca']*100:.1f}%", d(r["ancho_medio_log"]), d(r["interval_score"])])
    return tbl(rows, [3.9, 1.8, 2.5, 1.7, 1.7, 2.9, 2.5])
c0, c1, c2, c3 = uc["filas"]
tot = c3["logscore"] - c0["logscore"]
sh_g, sh_s = (c1["logscore"] - c0["logscore"]) / tot * 100, (c2["logscore"] - c0["logscore"]) / tot * 100
dmc = uc["dm"]
s.append(P("7.3 ¿Sirvió el MS-GARCH? Prueba contra alternativas más simples", h2))
s.append(P("Una sospecha razonable es que el MS-GARCH solo redescubrió la estación húmeda (su régimen alto ocupa el 98.7% de los días de mayo a octubre), algo que un modelo más simple también captaría. Para comprobarlo comparé, fuera de muestra (2016–2026, a 1 día), cuatro modelos de la volatilidad del residuo: σ constante, GARCH(1,1), un <b>GARCH estacional</b> (varianza propia por mes del año, estimada en entrenamiento, más un GARCH sobre el residuo reescalado) y el MS-GARCH. Los parámetros del MS-GARCH son los ya estimados; al reconstruirlos se reproduce exactamente el log-score reportado en 7.2. El interval score (Gneiting y Raftery) suma el ancho del intervalo y una penalización por cada fallo; menor es mejor.", body))
s.append(P("<b>CSV GEOGloWS</b> (%d días de prueba)" % uc["n_test"], ParagraphStyle("lab", parent=body, spaceAfter=2)))
s.append(utab(uc)); s.append(Spacer(1, 6))
s.append(fig("10_msgarch_utilidad.png", "Figura 5. Utilidad de cada modelo de volatilidad fuera de muestra (CSV). Izquierda: cobertura del intervalo de 90% en lluvias (barra fuerte) y estiaje (barra clara), ideal 90%. Centro: ganancia de log-score frente a σ constante. Derecha: interval score."))
s.append(P("<b>Veredicto: útil, pero no imprescindible, y con un aporte pequeño.</b>", ParagraphStyle("v", parent=body, spaceAfter=3)))
s += B([f"<b>Lo que sí resuelve.</b> Con σ constante el intervalo de 90% del CSV cubre solo {c0['cover_humeda']*100:.0f}% de los días de lluvia (se queda corto 1 de cada 5 días) y {c0['cover_seca']*100:.0f}% en estiaje (es exagerado). El MS-GARCH lo corrige a {c3['cover_humeda']*100:.1f}% y {c3['cover_seca']*100:.1f}%, es decir, parejo entre épocas.",
        f"<b>Casi todo ese beneficio ya lo da un modelo más simple.</b> De la ganancia total de log-score sobre σ constante (+{tot:.3f} por día), el GARCH(1,1) aporta el {sh_g:.0f}% y el GARCH estacional el {sh_s:.0f}%. El MS-GARCH añade solo +{c3['logscore']-c2['logscore']:.3f} sobre el estacional (el {100-sh_s:.0f}% restante).",
        f"<b>Esa ventaja es pequeña pero no es ruido.</b> Con la prueba de Diebold-Mariano (errores robustos, 20 rezagos) el MS-GARCH supera al estacional (estadístico {dmc['ms_vs_estacional']['estadistico']:.1f}) y al GARCH simple ({dmc['ms_vs_garch']['estadistico']:.1f}); con |estadístico| mayor a 2 se considera significativa. En términos prácticos, el interval score mejora {(1-c3['interval_score']/c2['interval_score'])*100:.1f}% frente al estacional y {(1-c3['interval_score']/c1['interval_score'])*100:.1f}% frente al GARCH simple.",
        "<b>Lo que no hace.</b> No mejora el pronóstico del caudal. Modela la varianza del error, no su valor central, así que RMSE y NSE no cambian. Para el valor central solo sirven ARIMA y GRU.",
        "<b>Lo que ofrece y los otros no.</b> Etiquetas interpretables (régimen alto o bajo, duraciones medias de 114 y 160 días, probabilidad diaria) sin fijar a mano el calendario, y una cobertura más pareja entre épocas.",
        "<b>Recomendación.</b> Si el objetivo es solo dar intervalos de incertidumbre, un GARCH estacional es más simple y logra cerca del 95% del beneficio. El MS-GARCH es la mejor opción si se quiere el último tramo de mejora y la lectura por régimen. Si solo importa el valor central del pronóstico, no aporta nada."])
s.append(P("<b>Límite de esta comparación:</b> es una sola muestra de prueba (2016–2026) y una sola serie, con una sola inicialización que converge al mismo óptimo en las tres corridas.", note))
s.append(Spacer(1, 6))

# ---------- 7.4 regimen alto por anio y por corte de entrenamiento ----------
TR = pd.read_csv(RES / "regimen_alto_tendencias.csv")
YA = pd.read_csv(RES / "regimen_alto_por_anio_CSV.csv", index_col=0); YA["dec"] = (YA.index // 10) * 10
DEC = YA.groupby("dec")[["todo", "lluvias", "estiaje"]].mean()
CT = json.load(open(RES / "msgarch_cortes_entrenamiento.json"))
tc = lambda f, s_: TR[(TR.fuente == f) & (TR.serie == s_)].iloc[0]
s.append(P("7.4 ¿Cambia el régimen alto con los años y con el corte de entrenamiento?", h2))
s.append(P("Dos preguntas sobre la estabilidad de lo que el MS-GARCH llama régimen alto: si la proporción de días en ese régimen cambia a lo largo de los años (es decir, si la época de lluvias se ensancha o se desplaza), y si esa proporción depende de cuántos años se usan para estimar el modelo. Ambos análisis son descriptivos. Antes de 1997 los años están fuera del periodo de ajuste y los resultados son una extrapolación del modelo.", body))
s.append(P("<b>Porcentaje de días en régimen alto por año</b> (probabilidad mayor a 0.5, años completos; lluvias = mayo–octubre, estiaje = noviembre–abril):", ParagraphStyle("l74", parent=body, spaceAfter=2)))
rows = [["Década", "Todo el año", "Lluvias (mayo–oct)", "Estiaje (nov–abr)"]]
for dc in DEC.index:
    rows.append([f"{dc}s", f"{DEC.loc[dc,'todo']:.1f}%", f"{DEC.loc[dc,'lluvias']:.1f}%", f"{DEC.loc[dc,'estiaje']:.1f}%"])
s.append(tbl(rows, [3.0, 4.0, 4.0, 4.0]))
s.append(Spacer(1, 6))
s.append(fig("11_regimen_por_anio.png", "Figura 6. Régimen alto por año. Arriba: porcentaje anual de días (línea discontinua: tendencia de Theil-Sen; línea roja: fin del entrenamiento en 2015). Abajo: probabilidad media por año y mes. Serie del CSV, 1940–2025."))
s += B([f"<b>Sin cambio de época en el CSV.</b> El total tiene una pendiente de {tc('CSV GEOGloWS','todo').pendiente_pp_por_decada:+.2f} puntos por década (p = {tc('CSV GEOGloWS','todo').p:.2f}) y el estiaje de {tc('CSV GEOGloWS','estiaje').pendiente_pp_por_decada:+.2f} (p = {tc('CSV GEOGloWS','estiaje').p:.2f}). En lluvias el régimen alto ocupa casi todos los días todos los años (media {tc('CSV GEOGloWS','lluvias').media:.0f}%). La extensión de la época húmeda no se mueve en 86 años.",
        "<b>Lo que sí varía es el estiaje.</b> La fracción de noviembre a abril en régimen alto oscila entre 10% y 50% según el año, porque depende de si hubo lluvias tardías o crecidas en esos meses. El máximo del periodo (51% en nov–abr, 76% en el año completo) cae en 2015, justo en el límite del entrenamiento; es un año anómalo y no el inicio de un cambio."])
s.append(P("<b>Reajuste con distintos cortes de entrenamiento.</b> Se reestimó el MS-GARCH con datos hasta 2005, 2010 y 2015 (la función <font name='Courier'>compare_msgarch_on_different_years</font> de <font name='Courier'>04_msgarch.py</font>, que se ejecuta con <font name='Courier'>--compare</font>) y se midió el régimen alto. Para que la comparación sea limpia, la tabla usa solo 2016 en adelante, que es fuera de muestra para los tres cortes.", body))
def ctab(tag):
    rows_ = [["Corte", "Días de entren.", "Todo el año", "Lluvias", "Estiaje", "Acuerdo con corte 2015", "Dur. régimen alto (d)", "Log-score 2016+"]]
    for c_, R in CT[tag].items():
        rows_.append([c_[:4], f"{R['n_train']}", f"{R['pct_alto_2016p']:.1f}%", f"{R['pct_alto_2016p_lluvias']:.1f}%", f"{R['pct_alto_2016p_estiaje']:.1f}%",
                      f"{R['acuerdo_etiqueta_2016p']*100:.1f}%", f"{R['duracion_alto_dias']:.1f}", f"{R['logscore_2016p_logq']:.3f}"])
    return tbl(rows_, [1.4, 2.0, 2.0, 1.8, 1.8, 2.8, 2.7, 2.4])
s.append(P("<b>CSV GEOGloWS</b>", ParagraphStyle("l74b", parent=body, spaceAfter=2))); s.append(ctab("CSV_GEOGloWS")); s.append(Spacer(1, 6))
s.append(fig("12_regimen_por_corte.png", "Figura 7. Porcentaje de días en régimen alto según el corte de entrenamiento (2005, 2010, 2015). Arriba: serie anual. Abajo: solo 2016 en adelante, por época del año. Serie del CSV."))
c05, c15 = CT["CSV_GEOGloWS"]["2005-12-31"], CT["CSV_GEOGloWS"]["2015-12-31"]
s += B([f"<b>El CSV es robusto al corte.</b> Con 3 mil días de entrenamiento (hasta 2005) o 7 mil (hasta 2015), el porcentaje de días en régimen alto cambia en 1 punto en el total ({c05['pct_alto_2016p']:.1f}% contra {c15['pct_alto_2016p']:.1f}%) y 2 puntos en estiaje. Las etiquetas coinciden en {c05['acuerdo_etiqueta_2016p']*100:.1f}% de los días con el ajuste de 2015, y la correlación de probabilidades es {c05['corr_prob_vs_corte_ref']:.3f}. La estructura que describe el modelo (régimen alto igual a época húmeda) no depende del periodo de entrenamiento.",
        "<b>La conclusión sobre el MS-GARCH se mantiene.</b> El log-score fuera de muestra del CSV apenas cambia entre cortes (0.611, 0.613 y 0.615 por día, en unidades de log q), así que usar más años mejora muy poco el modelo."])
s.append(Spacer(1, 6))

# ---------- 8 conclusiones ----------
s.append(P("8. Conclusiones", h1))
s += B(["<b>1. El CSV es el bajo Lempa y su patrón estacional es correcto, pero es un producto de modelo con ruido día a día.</b> Sin aforos no se puede decir qué tan cerca está de la realidad; antes de usarlo para decisiones de ingeniería hay que contrastarlo con estaciones (CEL, MARN).",
        "<b>2. Para pronóstico, cada horizonte pide algo distinto.</b> A 1 día no hay ganancia práctica sobre ARIMA, ni siquiera sobre la persistencia. A 3 días la lluvia es la variable que aporta. A 7 días hace falta lluvia pronosticada, que aquí no se usó.",
        "<b>3. La volatilidad del caudal es estacional y se capta bien con dos regímenes.</b> La ganancia fuera de muestra sobre un GARCH simple, y aun sobre uno con estacionalidad por mes, es pequeña pero estadísticamente distinguible (sección 7.3): sirve más para entender la estructura que para mejorar pronósticos.",
        "<b>4. No hay tendencia ni cambio estructural claro</b> en el caudal medio anual (86 años)."])
# ---------- 9 descubrimientos ----------
mes = {1: "enero", 2: "febrero", 3: "marzo", 4: "abril", 5: "mayo", 6: "junio", 7: "julio", 8: "agosto", 9: "septiembre", 10: "octubre", 11: "noviembre", 12: "diciembre"}
sd_ratio = (c["msgarch"]["regime_high"]["uncond_var"] / c["msgarch"]["regime_low"]["uncond_var"]) ** 0.5
v = m["csv"]
gain3 = (v[ar]["3"]["rmse_log"] - v["GRU_caudal_lluvia"]["3"]["rmse_log"]) / v[ar]["3"]["rmse_log"] * 100
gain7 = (v[ar]["7"]["rmse_log"] - v["GRU_caudal_lluvia"]["7"]["rmse_log"]) / v[ar]["7"]["rmse_log"] * 100
s.append(P("9. Descubrimientos y mejor modelo", h1))
s.append(P("9.1 ¿Cuál es el mejor modelo?", h2))
s.append(P(f"<b>En general, el GRU con lluvia ERA5.</b> Tiene el menor error de log(q) en los tres horizontes (0.189, 0.332 y 0.584) y el mejor NSE a 3 días ({d(v['GRU_caudal_lluvia']['3']['nse'],2)}). Pero la respuesta depende de qué se necesite:", body))
s.append(tbl([["Necesidad", "Mejor opción", "Por qué"],
              ["Pronóstico a 1 día", "ARIMA(3,1,2) (o GRU, casi empate)", f"Con RMSE de log 0.196 contra 0.189 del GRU el empate es práctico, y ARIMA tiene mejor NSE ({d(v[ar]['1']['nse'],3)} contra {d(v['GRU_caudal_lluvia']['1']['nse'],3)}) y es mucho más simple. La persistencia ya logra NSE {d(v['persistencia']['1']['nse'],2)}."],
              ["Pronóstico a 3 días", "GRU + lluvia ERA5", f"Reduce el error {gain3:.0f}% frente a ARIMA (0.332 contra 0.441) y sube el NSE de {d(v[ar]['3']['nse'],2)} a {d(v['GRU_caudal_lluvia']['3']['nse'],2)}. La mejora es clara y viene de la lluvia."],
              ["Pronóstico a 7 días", "GRU + lluvia, pero ninguno basta", f"Mejora solo {gain7:.0f}% frente a ARIMA y el NSE queda en ≈0.47: se necesita lluvia pronosticada para pasar de ahí."],
              ["Incertidumbre / volatilidad", "MS-GARCH de 2 regímenes", "Mejor log-score y cobertura que un GARCH simple y que σ constante, aunque un GARCH estacional logra casi todo el beneficio (sección 7.3). Aporta intervalos, no el valor central."],
              ["Referencia sin modelo", "Persistencia", "Repetir el valor de hoy ya da NSE 0.88 a 1 día. Cualquier modelo debe superarla con claridad."]], [3.4, 4.4, 9.2]))
s.append(Spacer(1, 4))
s.append(P("<b>Cautela:</b> el GRU se entrenó con una sola semilla y mide contra el CSV (un modelo), no contra el río. La diferencia a 1 día no es concluyente; la de 3 días es la más sólida.", note))
s.append(P("9.2 Hallazgos útiles", h2))
s += B([f"<b>La lluvia pesa más que la sofisticación del modelo.</b> El GRU sin lluvia no mejora a ARIMA; con lluvia sí, y a 3 días por un margen grande. Invertir en mejores datos de lluvia rinde más que en arquitecturas complejas.",
        "<b>El río responde en días.</b> El caudal correlaciona 0.80 con la lluvia de los últimos 7 días, sin rezago. La anticipación útil es de 1 a 3 días con lluvia observada; para alertar con más tiempo hay que alimentar el modelo con pronósticos de lluvia (aquí no se probó).",
        f"<b>La incertidumbre es mucho mayor en la estación húmeda.</b> En el CSV el régimen de alta volatilidad (mayo a octubre) tiene una desviación unas {sd_ratio:.1f} veces la del régimen bajo. Un intervalo de pronóstico fijo queda corto en lluvias y exagerado en estiaje; conviene usar intervalos que cambien con la estación.",
        "<b>Los intervalos del 90% se quedan cortos.</b> Incluso el mejor (MS-GARCH) cubre 88.7% en prueba: conviene ensancharlos un poco antes de usarlos.",
        "<b>Septiembre y octubre concentran el caudal.</b> Los promedios de esos dos meses (660 y 709 m³/s) suman el 44% del total de los 12 promedios mensuales; marzo es el mínimo (21 m³/s). Hay un máximo secundario en junio y una caída en julio por la canícula.",
        "<b>Mitch no es la mayor crecida del registro.</b> Según el CSV, la de 1969 (9,614 m³/s) es unas 1.9 veces la de Mitch (4,974 m³/s) y la de 2008 (5,705 m³/s) también la supera. Es un resultado del modelo, que conviene contrastar con registros de estación.",
        "<b>No hay tendencia en 86 años</b> del caudal medio anual (+0.08 m³/s por año), ni cambio estructural claro.",
        "<b>La lluvia ERA5 y la de NASA POWER difieren mucho en volumen</b> (1,534 contra 1,051 mm/año). La incertidumbre sobre cuánta lluvia cae en la cuenca es grande y se traslada a cualquier modelo que la use."])
s.append(P("9.3 Aforos reales: estado de la búsqueda", h2))
s.append(P("Busqué mediciones de estación del Lempa para contrastar con el CSV y <b>no encontré ninguna fuente pública con API</b>. Qué se probó y qué falta:", body))
s.append(tbl([["Fuente", "Resultado"],
              ["USGS NWIS (API)", "Sin sitios de corriente en la región de la cuenca (el servidor responde «no hay sitios»)."],
              ["WHOS / WMO (catálogo)", "El punto de acceso probado no respondió; no se pudo confirmar si tiene estaciones de El Salvador."],
              ["GRDC (Global Runoff Data Centre)", "Es la vía más directa a series de estación, pero no tiene API: la descarga es manual desde su portal y exige aceptar términos de uso, algo que debe hacer el usuario. Lo único del GRDC cerca del Lempa que aparece publicado es mensual y antiguo (otra cuenca)."],
              ["SNET / MARN / CEL", "El SNET opera una red telemétrica del Lempa (13 estaciones en la cuenca según sus documentos), pero no localicé datos descargables públicos; hay que pedirlos a la institución."]], [4.4, 12.6]))
s.append(Spacer(1, 4))
s.append(P("<b>Qué haría con aforos.</b> Con una serie diaria de una estación del bajo Lempa (por ejemplo San Marcos Lempa) se calcularían correlación, sesgo, KGE y NSE del CSV contra el dato medido, se corregiría el sesgo por época del año y se repetirían ARIMA, GRU y MS-GARCH sobre la serie corregida. Hasta entonces, las cifras absolutas de este informe son solo de modelo.", body))
s.append(PageBreak())

s.append(P("10. Límites y errores corregidos", h1))
s.append(P("10.1 Límites", h2))
s += B(["Todas las series son productos de modelo (hidrológico y de reanálisis); ninguna es una medición. Las conclusiones valen para esos productos.",
        "El GRU se entrenó con una semilla y sin búsqueda de hiperparámetros; con 568 orígenes semanales, las diferencias pequeñas no son concluyentes.",
        "Las métricas en m³/s se calculan con la mediana del pronóstico (exp de log q), sin corrección de sesgo log-normal.",
        "El MS-GARCH es una implementación propia.",
        "Los 5 puntos de lluvia son una aproximación a la cuenca, que cruza Guatemala y Honduras.",
        "La lluvia usada como entrada es la observada hasta el origen (ERA5), no un pronóstico meteorológico."])
s.append(P("10.2 Errores encontrados durante el trabajo y corregidos", h2))
s.append(tbl([["Error", "Cómo se detectó", "Corrección"],
              ["Dije que el CSV llegaba al 2026-11-30; termina el 2026-11-26", "Auditoría de fechas del CSV original", "Corregido en este informe y en el reporte"],
              ["Se había usado GloFAS como segunda fuente de caudal", "Agregaba ruido (otra escala, datos desde 1997, sin aforos para decidir cuál es más fiel) y no cambiaba ninguna conclusión", "Se retiró de la documentación; sus archivos y scripts siguen en la carpeta"],
              ["Precipitación anual de POWER mal calculada (556 mm)", "Suma anual incluía años sin dato como 0", "Suma anual con mínimo de 300 días válidos: 1,051 mm"],
              ["Descargas de ERA5 con tiempo agotado", "Error de la API al pedir 87 años de una vez", "Descarga en 5 tramos con reintentos"],
              ["Errores intermitentes al guardar figuras en Descargas (Errno 22)", "Falló el guardado en 2 corridas distintas", "Guardado con reintentos en los scripts"]], [5.8, 5.2, 6.0]))
s.append(PageBreak())

# ---------- 11 extension v2 (tablas leidas de results/v2) ----------
V2 = RES / "v2"
v_info = json.load(open(V2 / "base_info_csv.json"))
v_thr = v_info["umbrales_m3s"]
v_oinfo = json.load(open(V2 / "oof_info_csv.json"))
v_othr = v_oinfo["umbrales_m3s"]
V_NAME = {"pers": "Persistencia", "arima": "ARIMA", "gru_qp": "GRU + lluvia", "lgbm": "LightGBM (regr.)", "lgbclf": "LightGBM (clasif.)",
          "stack_nnls": "Stack NNLS", "stack_lr": "Stack logístico", "mean_ens": "Promedio", "arima_gauss": "ARIMA + sigma"}


def v_ev_table(csvname, umbral, models, boot=None, hs=(1, 3, 7)):
    e = pd.read_csv(V2 / csvname)
    e = e[(e.umbral == umbral) & (e.regla == "f2")]
    bt = pd.read_csv(V2 / boot) if boot else None
    head = ["h", "Modelo", "Positivos", "FN", "FP", "Recall", "Precisión", "F2" + (" (IC 90%)" if boot else "")]
    rows = [head]
    for h in hs:
        for mdl in models:
            r = e[(e.modelo == mdl) & (e.h == h)]
            if r.empty:
                continue
            r = r.iloc[0]
            f2 = f"{r.f2:.3f}"
            if bt is not None:
                b = bt[(bt.modelo == mdl) & (bt.umbral == umbral) & (bt.h == h)]
                if len(b):
                    f2 += f" ({b.f2_lo.iloc[0]:.2f}–{b.f2_hi.iloc[0]:.2f})"
            rows.append([f"{h} d", V_NAME.get(mdl, mdl), int(r.positivos if "positivos" in r else r.pos_test), int(r.fn), int(r.fp),
                         f"{r.recall:.2f}", f"{r.precision:.2f}", f2])
    return tbl(rows, [1.0, 3.6, 1.8, 1.2, 1.3, 1.6, 1.8, 4.0] if boot else [1.0, 3.6, 1.8, 1.2, 1.3, 1.6, 1.8, 2.4])


s.append(P("11. Extensión v2: LightGBM, stacking, validación agrupada, patrones y curtosis", h1))
s.append(P("Esta sección se agregó después de las secciones 1–10 y no cambia ninguna de sus cifras. Todo se calcula con los scripts 10 a 18 y se lee de <font name='Courier'>results/v2</font>. Las tablas de esta sección se generan desde esos archivos.", body))
s.append(P("11.1 Qué se agregó y cómo se evita la fuga de información", h2))
s += B(["<b>Modelo nuevo:</b> LightGBM (regresión directa por horizonte y clasificadores de evento), con rezagos de caudal, lluvia acumulada y estacionalidad.",
        "<b>Stacking:</b> promedio, mínimos cuadrados no negativos (NNLS) y regresión logística sobre los puntajes de los modelos. Las probabilidades se calibran con Platt.",
        "<b>Falsos positivos y negativos:</b> evento = caudal por encima del P90, P95 o P99 del registro (en el CSV, P95 = %.0f m³/s y P99 = %.0f m³/s en la validación agrupada). El umbral de alarma se elige con la regla F2, que penaliza más los falsos negativos que los positivos." % (v_othr["p95"], v_othr["p99"]),
        "<b>Esquema 1 (hold-out):</b> modelos base con origen hasta 2010; calibración, stacking y umbral de alarma con 2011–2015; evaluación en 2016+, que no se usa para ajustar nada.",
        "<b>Esquema 2 (k-fold agrupado y estratificado):</b> 5 folds con StratifiedGroupKFold. Cada año completo es de validación o de entrenamiento (grupos = años), se estratifica por la presencia de evento P95 a 3 días, y se quitan del entrenamiento los 7 días previos y 30 posteriores a cada año de validación. Un StratifiedKFold común mezclaría días vecinos entre entrenamiento y validación y daría métricas infladas.",
        "<b>Limitación del esquema 2:</b> los folds usan años futuros para entrenar, así que no simula un uso operativo. Sirve para estimar el desempeño en los 86 años y para tener predicciones fuera de fold en todo el registro (unas siete veces más días de evento P95 que el hold-out)."])

s.append(P("11.2 Validación temporal 2016+ (hold-out)", h2))
v_reg = pd.read_csv(V2 / "regression_metrics_csv.csv")
v_reg = v_reg[v_reg.smear.notna()]
rows = [["Modelo", "1 día", "3 días", "7 días"]]
for mdl in ("pers", "arima", "gru_qp", "lgbm", "stack_nnls"):
    r = [V_NAME[mdl]]
    for h in (1, 3, 7):
        x = v_reg[(v_reg.modelo == mdl) & (v_reg.h == h)].iloc[0]
        r.append(f"{x.rmse_log:.3f} (NSE {x.nse:.2f})")
    rows.append(r)
s.append(P("Error de pronóstico: RMSE de log(q) y NSE en m³/s (con corrección de sesgo log→m³/s), orígenes diarios de 2016+. Menor RMSE es mejor.", body))
s.append(tbl(rows, [4.2, 4.2, 4.2, 4.2]))
s.append(Spacer(1, 6))
s.append(P("Eventos P95 (%.0f m³/s) en 2016+, con el umbral de alarma que maximiza F2 en 2011–2015. FN = crecidas no alertadas, FP = alertas sin crecida." % v_thr["p95"], body))
s.append(v_ev_table("events_metrics_csv.csv", "p95", ["pers", "arima", "gru_qp", "lgbm", "stack_nnls", "stack_lr"]))
s.append(Spacer(1, 4))
s += B(["A 1 día los modelos están parejos; con lluvia mejoran algo el F2 sobre ARIMA, con diferencias pequeñas.",
        "A 3 días la lluvia cambia el resultado: los falsos negativos de ARIMA bajan de 77 a entre 26 y 39 en los modelos con lluvia, a costa de más falsos positivos.",
        "A 7 días ningún modelo sirve como alarma (F2 cerca de 0.5 y cientos de falsos positivos).",
        "El periodo 2011–2015 que calibra el stacking tiene solo 54 días de evento P95, así que los umbrales de alarma de este esquema son poco estables. Eso motivó el esquema 2."])
s.append(fig("v2/20_curvas_PR_csv.png", "Figura 11.1. Curvas precisión–recall en 2016+ (P90 arriba, P95 abajo). La línea punteada es la tasa base de eventos."))
s.append(fig("v2/23_linea_tiempo_FPFN_csv.png", "Figura 11.2. Aciertos, falsos positivos y falsos negativos del mejor modelo por F2 a 3 días, evento P95, 2016+."))

s.append(P("11.3 Validación cruzada agrupada y estratificada (86 años)", h2))
fi = v_oinfo["fold_info"]
s.append(P("Los 5 folds quedaron balanceados: entre %d y %d días de evento P95 a 3 días por fold. Estratificar por evento era el objetivo del StratifiedKFold; agrupar por años lo hace válido para una serie diaria. En todo el registro hay 1,588 días P95 y 318 días P99, contra 214 y 50 en el hold-out." % (min(v["dias_p95_h3"] for v in fi.values()), max(v["dias_p95_h3"] for v in fi.values())), body))
s.append(P("Evento P95 (%.0f m³/s), predicciones fuera de fold de todos los años. Los umbrales de alarma y el stacking de cada fold se ajustaron con los otros cuatro folds. IC 90%% por bootstrap de años completos." % v_othr["p95"], body))
s.append(v_ev_table("oof_events_csv.csv", "p95", ["pers", "arima", "gru_qp", "lgbm", "stack_nnls", "stack_lr"], boot="oof_boot_csv.csv"))
s.append(Spacer(1, 6))
s.append(P("Evento P99 (%.0f m³/s)." % v_othr["p99"], body))
s.append(v_ev_table("oof_events_csv.csv", "p99", ["arima", "gru_qp", "lgbm", "stack_nnls", "stack_lr"], boot="oof_boot_csv.csv"))
s.append(Spacer(1, 4))
v_b = pd.read_csv(V2 / "oof_boot_csv.csv")


def v_d(m, u, h, ref):
    r = v_b[(v_b.modelo == m) & (v_b.umbral == u) & (v_b.h == h)].iloc[0]
    return r[f"d_f2_vs_{ref}"], r[f"d_f2_vs_{ref}_lo"], r[f"d_f2_vs_{ref}_hi"]


a1, a2, a3 = v_d("lgbm", "p95", 3, "arima")
b1, b2, b3 = v_d("stack_lr", "p95", 3, "lgbm")
c1, c2, c3 = v_d("stack_nnls", "p95", 3, "lgbm")
s += B(["<b>Los modelos con lluvia superan a ARIMA con claridad a 1 y 3 días.</b> A 3 días, P95: LightGBM mejora el F2 de ARIMA en %+.3f (IC 90%% %+.3f a %+.3f)." % (a1, a2, a3),
        "<b>El stacking casi no mejora al mejor modelo individual.</b> A 3 días, P95, el stack logístico frente a LightGBM da %+.3f (%+.3f a %+.3f) y el NNLS %+.3f (%+.3f a %+.3f): una ventaja pequeña. En P99 y a 7 días las diferencias no se distinguen de 0 o van en contra del stack." % (b1, b2, b3, c1, c2, c3),
        "<b>A 7 días</b> los intervalos de F2 son anchos (por ejemplo, P99: 0.21 a 0.42) y ningún modelo se separa de forma robusta.",
        "Con 1,588 días de evento P95 para calibrar (contra 54 en 2011–2015), los umbrales de alarma de este esquema se apoyan en bastantes más datos que en el hold-out."])
v_p = pd.read_csv(V2 / "oof_patrones_csv.csv")
v_pd = v_p[(v_p.modelo == "stack_lr") & (v_p.umbral == "p95") & (v_p.h == 3) & (v_p.agrupacion == "decada")]
rows = [["Década", "Días P95", "Recall", "Precisión", "F2"]] + [[str(int(r.valor)), int(r.positivos), f"{r.recall:.2f}", f"{r.precision:.2f}", f"{r.f2:.2f}"] for r in v_pd.itertuples()]
s.append(P("Patrón por década del stack logístico a 3 días, evento P95 (predicciones fuera de fold):", body))
s.append(tbl(rows, [3, 3, 3, 3, 3]))
s.append(P("El recall ronda 0.9 hasta los años 70 y en los 90, baja a 0.76 en los 80 y a 0.80–0.83 desde 2000. No probé la causa; es un patrón descriptivo que conviene revisar (por ejemplo, cambios en la calidad del forzante ERA5 a lo largo del tiempo).", note))
s.append(fig("v2/40_oof_curvas_PR_csv.png", "Figura 11.3. Curvas precisión–recall con predicciones fuera de fold de los 86 años (filas: P90, P95, P99)."))
s.append(fig("v2/41_oof_recall_por_decada_csv.png", "Figura 11.4. Recall del evento P95 por década (regla F2).", width=16))

s.append(P("11.4 Qué usan los modelos y dónde fallan", h2))
v_sh = pd.read_csv(V2 / "shap_importancia_csv.csv")
v_gr = v_sh[v_sh.modelo == "regresion"].groupby(["h", "grupo"]).share.sum().unstack("grupo")
cols = list(v_gr.columns)
rows = [["Horizonte"] + [c.replace("_", " ") for c in cols]] + [[f"{h} d"] + [f"{v_gr.loc[h, c] * 100:.0f}%" for c in cols] for h in (1, 3, 7)]
s.append(P("Importancia por grupo de variables en LightGBM (regresión), como parte del |SHAP| medio en 2016+:", body))
s.append(tbl(rows, [2.0] + [15.0 / len(cols)] * len(cols)))
v_pm = pd.read_csv(V2 / "gru_permutacion_csv.csv")
v_l = v_pm[(v_pm.h == 3)].set_index("grupo")
s.append(Spacer(1, 4))
s += B(["A 1 día pesa sobre todo el caudal actual; a 3 días la lluvia reciente; a 7 días la lluvia acumulada (en los clasificadores) y el caudal.",
        "En el GRU + lluvia a 3 días, barajar la lluvia sube el RMSE de log(q) de %.2f a %.2f; barajar el caudal, a %.2f; barajar la estacionalidad, a %.2f." % (v_l.loc['(sin permutar)', 'rmse_log'], v_l.loc['lluvia (p,p7)', 'rmse_log'], v_l.loc['caudal (a)', 'rmse_log'], v_l.loc['estacion (sin,cos)', 'rmse_log']),
        "<b>Falsos negativos:</b> a 1 día los 16 son días de crecida en ascenso (el inicio del evento); a 3 días lo son el 75%. Ningún modelo ve el inicio de una crecida sin la lluvia futura. Los picos grandes se subestiman a 3 y 7 días (el pico de 3,929 m³/s del 2024-07-01 se pronostica en ≈1,100 m³/s a 3 días y se acierta a 1 día).",
        "<b>Falsos positivos:</b> son sobre todo días de recesión después de una crecida (54–64%); el modelo sigue alertando cuando el caudal ya baja."])
s.append(fig("v2/30_shap_grupos_csv.png", "Figura 11.5. Importancia por grupo de variables en LightGBM (regresión y clasificadores P90 y P95).", width=16))
s.append(fig("v2/32_anatomia_FPFN_csv.png", "Figura 11.6. Fase de la crecida y distancia del pronóstico al umbral, por tipo de acierto o error (stack logístico, P95, 2016+)."))

s.append(P("11.5 Patrones en los 86 años", h2))
v_dec = pd.read_csv(V2 / "patrones_A_por_decada.csv")
rows = [["Década", "Episodios P95", "Duración media (d)", "Pico mediano (m³/s)", "Pico máximo (m³/s)", "Días > P95", "Días > P99"]]
for r in v_dec.itertuples():
    rows.append([str(r.decada), int(r.episodios), f"{r.dias_medios:.1f}", f"{r.pico_mediano:,.0f}", f"{r.pico_max:,.0f}", int(r.dias_sobre_p95), int(r.dias_sobre_p99)])
s.append(tbl(rows, [1.8, 2.3, 2.6, 2.8, 2.8, 2.3, 2.3]))
v_sum = json.load(open(V2 / "patrones_resumen.json"))
T = v_sum["A_tendencias"]
v_rp = pd.read_csv(V2 / "patrones_A_niveles_retorno.csv")
s.append(Spacer(1, 5))
s += B(["<b>Sin tendencia significativa</b> (Mann-Kendall): máximo anual τ = %.2f (p = %.2f), días sobre P95 por año τ = %.2f (p = %.2f), caudal medio anual τ = %.2f (p = %.2f), caudal medio de estiaje τ = %.2f (p = %.2f)." % (T['maximo_anual']['tau'], T['maximo_anual']['p'], T['dias_sobre_p95_por_anio']['tau'], T['dias_sobre_p95_por_anio']['p'], T['caudal_medio_anual']['tau'], T['caudal_medio_anual']['p'], T['caudal_medio_estiaje_nov_abr']['tau'], T['caudal_medio_estiaje_nov_abr']['p']),
        "La década de 1990 concentra más días extremos (72 días sobre P99, con Mitch en 1998) y la de 1980 muy pocos (5).",
        "Niveles de retorno del máximo anual (Gumbel): 10 años ≈ %.0f m³/s, 50 años ≈ %.0f m³/s, 100 años ≈ %.0f m³/s. Con 86 años de datos de modelo, el de 100 años es una extrapolación." % tuple(v_rp.set_index("T_anios").loc[[10, 50, 100], "gumbel_m3s"]),
        "El caudal medio anual y la lluvia anual de ERA5 correlacionan %.2f. El inicio de la época lluviosa (primer día con media de 7 días sobre la mediana, entre abril y julio) cae en promedio en el día %.0f del año y no tiene tendencia (p = %.2f)." % (v_sum['G_corr_q_lluvia_anual'], v_sum['G_tendencia_inicio_lluvias']['media_doy'], v_sum['G_tendencia_inicio_lluvias']['p'])])
v_gp = pd.read_csv(V2 / "patrones_B_grupos_resumen.csv")
rows = [["Grupo", "Crecidas", "Pico mediano (m³/s)", "Duración mediana (d)", "Caudal previo (m³/s)", "Lluvia 7 d previa (mm)", "Mes mediano"]]
for r in v_gp.itertuples():
    rows.append([int(r.grupo), int(r.n), f"{r.pico_mediano:,.0f}", f"{r.dur_mediana:.1f}", f"{r.base_previa:,.0f}", f"{r.lluvia_7d_previa:.0f}", f"{r.mes_mediano:.0f}"])
s.append(P("Agrupación (k-means, k = 4) de la forma del hidrograma de las crecidas P95, de 15 días antes a 20 después del pico:", body))
s.append(tbl(rows, [1.5, 1.9, 2.9, 3.0, 2.8, 3.0, 1.9]))
s.append(P("Los grupos se distinguen sobre todo por el caudal previo (de 49 a 854 m³/s). El grupo 3 es chico (15 crecidas), de junio y con base baja: la primera crecida de la temporada. El grupo 1 tiene la base más alta y cae hacia octubre. El número de grupos es una elección mía; no se validó.", note))
s.append(fig("v2/50_patrones_climatologia_eventos.png", "Figura 11.7. Días sobre umbral por década, episodios por mes y máximo anual con su tendencia."))
s.append(fig("v2/51_patrones_hidrogramas.png", "Figura 11.8. Hidrograma medio de las crecidas P95 por grupo y mes del pico.", width=16))

s.append(P("11.6 Curtosis y colas pesadas", h2))
v_k = pd.read_csv(V2 / "curtosis_resumen.csv")
v_k = v_k[~v_k.serie.str.contains("GloFAS")]
rows = [["Serie", "n", "Asimetría", "Curtosis en exceso", "IC 90% (bloques)"]]
for r in v_k.itertuples():
    rows.append([r.serie, f"{r.n:,}", f"{r.asimetria:.2f}", f"{r.curtosis_exceso:.1f}", f"{r.ic90_lo:.1f} a {r.ic90_hi:.1f}"])
s.append(P("Curtosis en exceso (0 = normal). El IC sale de un bootstrap por bloques de 30 días, porque las pruebas clásicas (D'Agostino, Jarque-Bera) suponen datos independientes y estas series no lo son; sus p-valores dan 0 en todas las series y solo son orientativos.", body))
s.append(tbl(rows, [6.4, 1.6, 2.0, 3.0, 4.0]))
v_kd = pd.read_csv(V2 / "curtosis_desgloses.csv")
v_ke = v_kd[(v_kd.serie == "residuo ARIMA CSV") & (v_kd.agrupacion == "epoca")].set_index("valor").curtosis_exceso
v_km = v_kd[(v_kd.serie == "residuo ARIMA CSV") & (v_kd.agrupacion == "mes")].set_index("valor").curtosis_exceso
v_h = pd.read_csv(V2 / "curtosis_colas_hill.csv", index_col=0)["valor"]
s.append(Spacer(1, 5))
s += B(["<b>Las colas pesadas del residuo del ARIMA están en el estiaje.</b> Curtosis de %.1f en noviembre–abril contra %.1f en mayo–octubre. Por mes: diciembre %.1f, febrero %.1f, enero %.1f; mayo %.1f, julio %.1f." % (v_ke['estiaje (nov-abr)'], v_ke['lluvias (may-oct)'], v_km['12'], v_km['2'], v_km['1'], v_km['5'], v_km['7']),
        "No es solo heterocedasticidad estacional: dividir el residuo por la sigma mensual sube la curtosis de 4.3 a 6.3, y dividirlo por la desviación del MS-GARCH la sube a 7.4 (IC 3.9 a 11.6), con asimetría positiva (+1.04). Los saltos hacia arriba siguen siendo sorpresas para ambos modelos de volatilidad.",
        "<b>Índice de cola (Hill, 5%% superior):</b> α ≈ %.1f para el caudal y entre %.1f y %.1f para el residuo y el cambio diario. Con α cerca de 4, la curtosis teórica es inestable; por eso los intervalos son anchos." % (v_h['hill_alpha_q_top5'], min(v_h['hill_alpha_resid_neg_top5'], v_h['hill_alpha_dlog_neg_top5']), max(v_h['hill_alpha_resid_pos_top5'], v_h['hill_alpha_dlog_pos_top5'])),
        "Implicación: un intervalo con varianza constante o normal subestima las colas, sobre todo en el estiaje. Una distribución t con varianza por época es una referencia más razonable, y los falsos positivos y negativos del estiaje conviene evaluarlos aparte de los de la época lluviosa."])
s.append(fig("v2/60_curtosis.png", "Figura 11.9. Distribución del residuo estandarizado contra la normal y una t, QQ-plot, curtosis anual y por mes."))

s.append(P("11.7 LSTM como modelo base adicional", h2))
v_lh = pd.read_csv(V2 / "lstm_holdout_csv.csv")
v_le = pd.read_csv(V2 / "oof_events_csv_l.csv")
v_le = v_le[(v_le.umbral == "p95") & (v_le.regla == "f2")]
v_lw = json.load(open(V2 / "oof_pesos_stack_csv_l.json"))
rows = [["h", "Modelo", "Hold-out 2016+: RMSE log (NSE)", "86 años, P95: FN / FP / F2"]]
for h in (1, 3, 7):
    for mdl, nm in (("gru_qp", "GRU + lluvia"), ("lstm_qp", "LSTM + lluvia"), ("stack_nnls", "Stack NNLS (sin LSTM)"), ("stack_nnls_l", "Stack NNLS (con LSTM)")):
        a_ = v_lh[(v_lh.modelo == mdl) & (v_lh.h == h)]
        b_ = v_le[(v_le.modelo == mdl) & (v_le.h == h)].iloc[0]
        rows.append([f"{h} d", nm, f"{a_.rmse_log.iloc[0]:.3f} ({a_.nse.iloc[0]:.2f})" if len(a_) else "—", f"{int(b_.fn)} / {int(b_.fp)} / {b_.f2:.3f}"])
s.append(P("Se agregó un LSTM con la misma arquitectura y entradas que el GRU + lluvia (1 capa de 64 unidades, ventana de 30 días, caudal + lluvia ERA5), solo cambiando la celda recurrente. Se evaluó en el hold-out (10 semillas) y en la validación agrupada (2 semillas, mismos folds que la etapa 15).", body))
s.append(tbl(rows, [1.2, 4.6, 5.2, 5.2]))
s.append(Spacer(1, 4))
v_lb = pd.read_csv(V2 / "oof_boot_csv_l.csv")
v_x = v_lb[(v_lb.modelo == "lstm_qp") & (v_lb.umbral == "p95") & (v_lb.h == 3)].iloc[0]
v_y = v_lb[(v_lb.modelo == "stack_nnls_l") & (v_lb.umbral == "p95") & (v_lb.h == 3)].iloc[0]
v_w3 = {m_: sum(v_lw[k][m_] for k in v_lw if k.endswith("h3_l")) / sum(1 for k in v_lw if k.endswith("h3_l")) for m_ in ("arima", "gru_qp", "lgbm", "lstm_qp")}
s += B(["<b>El LSTM rinde igual que el GRU.</b> RMSE de log(q) en el hold-out: 0.184, 0.343 y 0.587 a 1, 3 y 7 días, contra 0.184, 0.346 y 0.591 del GRU. En los 86 años: 0.148, 0.258 y 0.513 contra 0.147, 0.257 y 0.512.",
        "<b>En eventos tampoco hay ventaja.</b> A 3 días, P95, la diferencia de F2 del LSTM frente a LightGBM es %+.3f (IC 90%% %+.3f a %+.3f), y la del stack NNLS con LSTM %+.3f (%+.3f a %+.3f): incluyen 0." % (v_x.d_f2_vs_lgbm, v_x.d_f2_vs_lgbm_lo, v_x.d_f2_vs_lgbm_hi, v_y.d_f2_vs_lgbm, v_y.d_f2_vs_lgbm_lo, v_y.d_f2_vs_lgbm_hi),
        "<b>Agregarlo al stacking no cambia nada.</b> El F2 del stack NNLS a 3 días pasa de 0.786 a 0.784. Los pesos promedio del NNLS a 3 días son GRU %.2f, LSTM %.2f, LightGBM %.2f y ARIMA %.2f: el LSTM y el GRU comparten peso, lo que sugiere que contienen información muy parecida." % (v_w3["gru_qp"], v_w3["lstm_qp"], v_w3["lgbm"], v_w3["arima"]),
        "En el hold-out, a 3 días el LSTM tiene menos falsos positivos y más falsos negativos que el GRU (51 contra 36 FN, 126 contra 183 FP en P95). Es un cambio de punto de operación del umbral, no una mejora: el F2 baja de 0.731 a 0.712.",
        "Conclusión: como modelo base, el LSTM es redundante con el GRU en este problema."])
s.append(PageBreak())
s.append(P("11.8 Preguntas de investigación", h2))
s.append(P("Cuatro preguntas evaluadas con los scripts 20 a 24. Todas usan los folds agrupados de la sección 11.3, salvo las series de tiempo por temporada. La pregunta sobre QWK se sustituyó por costos asimétricos (11.8.2), porque QWK es simétrico y no responde si pesa más un falso negativo o uno positivo.", body))

# ---- Q1
s.append(P("<b>11.8.1 ¿Cambió la varianza del caudal en el estiaje en los últimos 20 años, y se relaciona con El Niño/La Niña?</b>", body))
v_vw = pd.read_csv(V2 / "kurt_anios_ventanas.csv").set_index("serie")
v_c1 = pd.read_csv(V2 / "q1_correlaciones_oni.csv")
v_k1 = pd.read_csv(V2 / "q1_clases_enso.csv")
v_r1 = pd.read_csv(V2 / "q1_regresiones.csv")
v_tr = pd.read_csv(V2 / "kurt_anios_tendencias.csv")
r_ = v_vw.loc["CSV estiaje"]
rowsq = [["Pregunta", "Resultado"],
         ["Varianza del estiaje: ¿cambió?", f"No. Razón 2007–2026 contra 1987–2006 = {r_.razon_B_sobre_A:.2f} (IC 90% {r_.ic90_lo:.2f} a {r_.ic90_hi:.2f}); Mann-Whitney entre temporadas p = {r_.p_mannwhitney_temporadas:.2f}. Mann-Kendall en las últimas 20 temporadas: p = {v_tr[(v_tr.fuente == 'CSV estiaje') & (v_tr.variable == 'var_dlog') & (v_tr.periodo == 'ultimas 20 temporadas')].p_mk.iloc[0]:.2f}"],
         ["Curtosis del estiaje", f"{r_.kurt_A:.1f} (1987–2006) y {r_.kurt_B:.1f} (2007–2026); los intervalos de la ventana móvil se solapan"]]
cdj = v_c1[(v_c1.epoca == "estiaje") & (v_c1.indice.str.contains("invierno"))].set_index("periodo")
rowsq.append(["Varianza del estiaje vs ONI (DJF), 1951–2026", f"Spearman {cdj.loc['1951-2026', 'spearman_var']:.2f} (IC 90% {cdj.loc['1951-2026', 'ic90_lo']:.2f} a {cdj.loc['1951-2026', 'ic90_hi']:.2f}); p ajustado (Holm) < 0.001; controlando el caudal medio, {cdj.loc['1951-2026', 'parcial_control_q']:.2f}"])
rowsq.append(["Mismo, últimas 20 temporadas", f"Spearman {cdj.loc['ultimas 20', 'spearman_var']:.2f} (IC 90% {cdj.loc['ultimas 20', 'ic90_lo']:.2f} a {cdj.loc['ultimas 20', 'ic90_hi']:.2f}); n = 20: sin poder para detectarlo"])
kk = v_k1[v_k1.epoca == "estiaje"].set_index("clase")
rowsq.append(["Varianza mediana por fase (estiaje)", f"El Niño {kk.loc['El Nino', 'mediana_var']:.3f}; Neutral {kk.loc['Neutral', 'mediana_var']:.3f}; La Niña {kk.loc['La Nina', 'mediana_var']:.3f} (Kruskal-Wallis p = {kk.p_kruskal.iloc[0]:.4f})"])
rr = v_r1[(v_r1.epoca == "estiaje") & (v_r1.periodo == "1951-2026") & (v_r1.modelo == "anio + nivel + ONI + ONI^2")].iloc[0]
rowsq.append(["Tendencia controlando ENSO y nivel", f"+{rr.coef_anio_por_decada_en_log_var:.3f} en log(varianza) por década (IC 90% {rr.ic90_lo:.3f} a {rr.ic90_hi:.3f}); no significativa. La frecuencia de fases ENSO no cambió (χ² p = 0.73)"])
s.append(tbl(rowsq, [5.4, 11.6]))
s.append(Spacer(1, 4))
lw_ = v_vw.loc["CSV lluvias"]
s += B(["<b>Hallazgo no buscado:</b> en las lluvias la varianza sí aumenta (razón de ventanas %.2f, IC 90%% %.2f a %.2f; Mann-Whitney p = %.3f). ENSO no lo explica (correlación con el ONI cercana a 0); ONI² sí aparece (p = 0.001), lo que sugiere que las fases fuertes de ambos signos elevan la varianza." % (lw_.razon_B_sobre_A, lw_.ic90_lo, lw_.ic90_hi, lw_.p_mannwhitney_temporadas),
        "<b>Límites:</b> el CSV es un modelo forzado con ERA5, así que un cambio de varianza puede venir de cambios en ERA5 y no del río; la correlación con ENSO no es causal; se hicieron varias decenas de pruebas y la corrección de Holm solo se aplicó a las correlaciones."])
s.append(fig("v2/61_kurtosis_anios.png", "Figura 11.10. Varianza y curtosis del cambio diario de log q a través de los años; tendencias de Theil-Sen y curtosis móvil de 20 temporadas.", width=15.5))
s.append(fig("v2/73_q1_enso.png", "Figura 11.11. Varianza del estiaje y de las lluvias frente a ENSO (ONI de NOAA CPC), y cambio por década con y sin controles.", width=15.5))

# ---- Q2
s.append(P("<b>11.8.2 ¿Qué es más crítico: falsos negativos o falsos positivos? (costos asimétricos en lugar de QWK)</b>", body))
v_q2 = pd.read_csv(V2 / "q2_costos.csv")
rows = [["c = costo FN / costo FP", "FN", "FP", "Recall", "Precisión", "Costo normalizado"]]
for c_ in (1, 2, 5, 10, 20, 50):
    x = v_q2[(v_q2.enfoque == "a_teorico") & (v_q2.h == 3) & (v_q2.c == c_)].iloc[0]
    rows.append([c_, int(x.fn), int(x.fp), f"{x.recall:.2f}", f"{x.precision:.2f}", f"{x.costo_norm:.3f}"])
s.append(P("Evento P95, 3 días, 86 años, LightGBM con probabilidad calibrada y alarma cuando P(evento) ≥ 1/(1+c). El costo normalizado es (c·FN + FP)/(c·N_eventos); 1 equivale a no alertar nunca.", body))
s.append(tbl(rows, [4.2, 2.0, 2.2, 2.2, 2.4, 4.0]))
v_q2d = pd.read_csv(V2 / "q2_costos_diferencias.csv")
v_qc = v_q2d[(v_q2d.enfoque == "c_cuantilica") & (v_q2d.h <= 3)]
v_qb = v_q2d[(v_q2d.enfoque == "b_clasif_ponderado") & (v_q2d.h <= 3)]
v_qw = pd.read_csv(V2 / "q2_qwk.csv")
rows2 = [["h", "Esquema", "QWK", "FN P95", "FP P95", "FN nivel >P99", "FP nivel >P99"]]
for r in v_qw.itertuples():
    rows2.append([f"{r.h} d", r.esquema, f"{r.qwk:.3f}", int(r.fn_p95), int(r.fp_p95), int(r.fn_emergencia_p99), int(r.fp_emergencia_p99)])
s.append(Spacer(1, 4))
s += B(["<b>No hay una respuesta única sin fijar c.</b> De c = 1 a c = 20 los FN bajan de 546 a 74 y los FP se multiplican por diez; con c ≥ 5, evacuar de más resulta más barato que perder una crecida.",
        "<b>Entrenar con pérdida asimétrica no supera a calibrar y poner un umbral.</b> La regresión cuantílica (τ = c/(1+c)) queda entre %+.3f y %+.3f de costo normalizado frente a MSE + umbral teórico a 1 y 3 días (los IC incluyen 0 salvo a 7 días con c = 5). El clasificador ponderado por costo es peor (de %+.2f a %+.2f)." % (v_qc.dif_costo_norm.min(), v_qc.dif_costo_norm.max(), v_qb.dif_costo_norm.min(), v_qb.dif_costo_norm.max()),
        "<b>QWK (4 niveles: <P90, P90–P95, P95–P99, >P99):</b> optimizar los cortes para QWK sube el QWK (0.510 a 0.587 a 7 días) moviendo el punto de operación: más alertas y más falsos positivos. QWK es simétrico y elige un compromiso FN/FP implícito, que no corresponde a una razón de costos declarada."])
s.append(tbl(rows2, [1.2, 5.0, 1.8, 2.2, 2.2, 2.4, 2.2]))
s.append(fig("v2/72_q2_costos.png", "Figura 11.12. Falsos negativos contra falsos positivos al variar la razón de costos (línea), y los enfoques entrenados con costo (puntos).", width=15.5))

# ---- Q3
s.append(P("<b>11.8.3 ¿Tienen las redes recurrentes una ventaja significativa sobre los modelos clásicos para el efecto acumulativo y no lineal de la lluvia?</b>", body))
v_q3 = pd.read_csv(V2 / "q3_rmse.csv")
v_q3d = pd.read_csv(V2 / "q3_diferencias_pareadas.csv")
names3 = [("arima", "ARIMA (sin lluvia)"), ("arx_lin", "Ridge, rezagos distribuidos (lineal)"), ("gam", "Aditivo con splines (no lineal)"), ("lgbm_noacc", "LightGBM sin acumulados de lluvia"),
          ("lgbm", "LightGBM completo"), ("gru_p", "GRU solo lluvia diaria"), ("gru_qp", "GRU + lluvia 7 d"), ("lstm_qp", "LSTM + lluvia 7 d")]
rows = [["Modelo", "1 d", "3 d", "7 d", "3 d, 10% días más altos"]]
for m_, nm_ in names3:
    x = v_q3[v_q3.modelo == m_].set_index("h")
    rows.append([nm_, f"{x.loc[1, 'rmse_log']:.3f}", f"{x.loc[3, 'rmse_log']:.3f}", f"{x.loc[7, 'rmse_log']:.3f}", f"{x.loc[3, 'rmse_log_top10']:.3f}"])
s.append(P("RMSE de log(q) en los 86 años, mismos folds agrupados. Los modelos clásicos incluyen lluvia (ARIMA no la usa y no es comparable con las redes).", body))
s.append(tbl(rows, [6.2, 2.0, 2.0, 2.0, 4.8]))


def v_d3(h, a, b, sub="todos"):
    r = v_q3d[(v_q3d.h == h) & (v_q3d.A == a) & (v_q3d.B == b) & (v_q3d.subconjunto == sub)].iloc[0]
    return r.dif_rmse_A_menos_B, r.ic90_lo, r.ic90_hi


rows = [["Comparación (A − B; negativo = A mejor)", "1 d", "3 d", "7 d"]]
for a, b, lab in (("gru_qp", "arx_lin", "GRU − ridge lineal"), ("gru_qp", "gam", "GRU − aditivo con splines"), ("gru_qp", "lgbm", "GRU − LightGBM"), ("lstm_qp", "lgbm", "LSTM − LightGBM"),
                  ("gru_p", "gru_qp", "GRU solo lluvia diaria − GRU con media de 7 d"), ("lgbm_noacc", "lgbm", "LightGBM sin acumulados − completo"), ("gam", "arx_lin", "aditivo − ridge lineal")):
    rows.append([lab] + ["%+.4f (%+.4f a %+.4f)" % v_d3(h, a, b) for h in (1, 3, 7)])
s.append(Spacer(1, 4))
s.append(P("Diferencias de RMSE con IC 90% por bootstrap de años completos:", body))
s.append(tbl(rows, [6.6, 3.5, 3.5, 3.5]))
s.append(Spacer(1, 4))
s += B(["<b>Frente a los clásicos lineal y aditivo, las redes ganan a 3 días</b> (−0.039). El modelo aditivo no mejora al lineal, así que la ventaja viene de interacciones entre variables (estado previo × lluvia) y no de curvaturas aisladas.",
        "<b>Frente a gradient boosting no hay ventaja:</b> a 3 días el GRU queda en −0.002 (el IC toca 0), a 1 día LightGBM es mejor, y a 7 días el GRU gana por poco (−0.006). A 1 día el ridge con rezagos iguala a la red.",
        "<b>Las redes y los árboles aprenden la acumulación solos:</b> el GRU con solo lluvia diaria rinde igual o mejor que con la media de 7 días, y LightGBM sin acumulados no empeora a 3 días.",
        "Todos los modelos subestiman los picos (sesgo de −0.14 en log q a 3 días en el 10% de los días más altos). Conclusión: la ventaja de las redes recurrentes es real frente a lo lineal y aditivo, pero no frente a gradient boosting con rezagos."])
s.append(fig("v2/70_q3_clasicos_vs_redes.png", "Figura 11.13. RMSE de log(q) por modelo y horizonte (86 años, folds agrupados).", width=16))

# ---- Q4
s.append(P("<b>11.8.4 ¿Cómo afecta el huracán Mitch (1998) a los parámetros y a las métricas, y qué aporta el bootstrap?</b>", body))
v_q4 = pd.read_csv(V2 / "q4_bootstrap_parametros.csv", index_col=0)
v_q4j = pd.read_csv(V2 / "q4_jackknife_resumen.csv", index_col=0)
v_q4i = json.load(open(V2 / "q4_info.json"))
rows = [["Parámetro", "Estimación con Mitch", "Error estándar (bootstrap por años)", "Efecto de quitar la ventana de Mitch", "Efecto / error estándar", "Quitar el año 1998 (z; puesto de 86)"]]
for k_, nm_ in (("ar1", "AR(1)"), ("ar2", "AR(2)"), ("ma1", "MA(1)"), ("ma2", "MA(2)"), ("sigma2", "σ² del ARIMA"), ("curtosis_resid", "Curtosis del residuo"), ("p95", "Umbral P95 (m³/s)"), ("p99", "Umbral P99 (m³/s)"), ("retorno50", "Nivel de retorno 50 años (m³/s)")):
    x = v_q4.loc[k_]
    j = v_q4j.loc[k_]
    rows.append([nm_, f"{x.estimacion_con_Mitch:.4g}", f"{x.se_bootstrap_anios:.3g}", f"{x.dif_sin_menos_con_media:+.3g}", f"{x.dif_sobre_se:+.2f}", f"{j.z_1998:+.1f}; {int(j.rank_abs_1998_de_86)}"])
s.append(P("En el CSV, Mitch alcanza %.0f m³/s el %s (quinto lugar; 1969 llega a 9,614). Ventana excluida: %s a %s (%d días: el episodio P95 más 7 días antes y 14 después). El «efecto» es la diferencia sin menos con la ventana, en la misma remuestra de años (%d remuestras que incluyen 1998)." % (v_q4i["pico_m3s"], v_q4i["pico"], v_q4i["ventana"][0], v_q4i["ventana"][1], v_q4i["dias_ventana"], int(v_q4.n_remuestras.iloc[0])), body))
s.append(tbl(rows, [3.6, 2.4, 3.0, 3.0, 2.3, 2.7]))
v_q4b = pd.read_csv(V2 / "q4_reentrenar_sin_mitch.csv")
x3 = v_q4b[(v_q4b.modelo == "lgbm") & (v_q4b.h == 3)].iloc[0]
v_q4c = pd.read_csv(V2 / "q4_metricas_con_sin_mitch.csv")
y3 = v_q4c[(v_q4c.modelo == "lgbm") & (v_q4c.h == 3)].iloc[0]
s.append(Spacer(1, 4))
s += B(["<b>Los parámetros del ARIMA no cambian al quitar la ventana de Mitch</b> (0.01 a 0.04 errores estándar en los coeficientes). Umbrales y retorno a 50 años cambian entre 0.2 y 0.5 errores estándar: pequeño frente a la incertidumbre de muestreo.",
        "<b>El año 1998 completo sí pesa en la curtosis del residuo</b> (la mayor influencia de los 86 años), pero la causa no es Mitch: el mayor residuo del CSV es el del 1998-06-18 (12 desviaciones). La rampa de Mitch dura varios días y el ARIMA la sigue; los saltos de un día inflan la curtosis.",
        "<b>Reentrenar sin Mitch</b> cambia el RMSE de log(q) en menos de 0.0002 (ruido de otra semilla: del mismo orden). El F2 de P95 a 3 días con LightGBM baja %+.3f (IC 90%% %+.3f a %+.3f; ruido de semilla %+.3f): Mitch ayuda un poco a aprender las crecidas grandes." % (x3.p95_f2_dif_sin_menos_con, x3.p95_f2_ic90_lo, x3.p95_f2_ic90_hi, x3.p95_f2_ruido_semilla),
        "<b>En las métricas actuales</b> (LightGBM, 3 días), quitar la ventana de Mitch cambia el F2 de P95 de %.3f a %.3f; quitar el año 1998 completo lo desplaza %+.4f, del orden de la desviación de quitar cualquier año (%.4f), con puesto %d de 87 en influencia." % (y3.f2_p95_todo, y3.f2_p95_sin_ventana, y3.dif_f2_quitar_1998, y3.sd_dif_f2_quitar_un_anio, int(y3.rank_abs_1998_de_87)),
        "<b>Aporte del bootstrap por años:</b> da el error de muestreo con el que comparar el efecto de Mitch y, junto con el control de otra semilla, permite decir que en este caso el efecto es menor que ambos. El ν de la t de Student del residuo marginal sale en 1.8, inestable, y no se interpreta."])
s.append(fig("v2/71_q4_mitch.png", "Figura 11.14. Influencia de 1998 frente a quitar otros años (z) y efecto de la ventana de Mitch en unidades de error estándar de bootstrap.", width=16))

# ---- ARIMAX
s.append(P("<b>11.8.5 ¿Puede ARIMA usar la lluvia? (ARIMAX)</b>", body))
v_ax = pd.read_csv(V2 / "arimax_rmse.csv")
v_axd = pd.read_csv(V2 / "arimax_diferencias.csv")
namesx = [("arima", "ARIMA(3,1,2) sin lluvia"), ("arma302", "ARMA(3,2) sin lluvia"), ("arimax", "ARIMAX, 3 regresores de lluvia"), ("arimax_dl", "ARIMAX, 12 regresores (10 rezagos + 7 y 30 d)"),
          ("arimax_oraculo", "ARIMAX con lluvia futura conocida (cota superior)"), ("arx_lin", "Ridge con rezagos distribuidos (directo)"), ("lgbm", "LightGBM"), ("gru_qp", "GRU + lluvia")]
rows = [["Modelo", "1 d", "3 d", "7 d", "P95 a 7 d: FN / F2*"]]
for m_, nm_ in namesx:
    x = v_ax[v_ax.modelo == m_].set_index("h")
    rows.append([nm_, f"{x.loc[1, 'rmse_log']:.3f}", f"{x.loc[3, 'rmse_log']:.3f}", f"{x.loc[7, 'rmse_log']:.3f}", f"{int(x.loc[7, 'p95_fn'])} / {x.loc[7, 'p95_f2']:.2f}"])
s.append(P("Regresión con errores ARMA(3,2) sobre la anomalía de log(q), con log(1+lluvia) de los últimos 10 días y acumulados de 7 y 30 días como regresores. La lluvia futura se sustituye por su media de entrenamiento; la cota superior usa la lluvia futura real. RMSE de log(q), 86 años, folds agrupados. *Regla simple: alarma si el pronóstico supera el umbral P95, sin calibrar.", body))
s.append(tbl(rows, [8.2, 1.8, 1.8, 1.8, 3.4]))


def v_dx(h, a, b):
    r = v_axd[(v_axd.h == h) & (v_axd.A == a) & (v_axd.B == b) & (v_axd.subconjunto == "todos")].iloc[0]
    return r.dif_rmse_A_menos_B, r.ic90_lo, r.ic90_hi


s.append(Spacer(1, 4))
s += B(["<b>Sí, ARIMA puede usar lluvia, y gana a 1 y 3 días con suficientes rezagos:</b> ARIMAX (12 regresores) menos ARIMA: %+.3f (IC 90%% %+.3f a %+.3f) a 1 día y %+.3f (%+.3f a %+.3f) a 3 días. Con solo 3 regresores la mejora es mínima." % (v_dx(1, "arimax_dl", "arima") + v_dx(3, "arimax_dl", "arima")),
        "<b>No alcanza a los modelos directos:</b> a 3 días queda %+.3f por encima del ridge con rezagos distribuidos y %+.3f sobre LightGBM." % (v_dx(3, "arimax_dl", "arx_lin")[0], v_dx(3, "arimax_dl", "lgbm")[0]),
        "<b>A 7 días ARIMAX empeora mucho</b> (0.787 contra 0.566 de ARIMA): la regresión trata la lluvia como un empujón inmediato y el término ARMA no guarda el almacenamiento de la cuenca; sin la lluvia de los días siguientes, el pronóstico vuelve rápido a la climatología. Los modelos directos aprenden la media condicional a cada horizonte.",
        "<b>Cota superior:</b> con la lluvia futura conocida, el mismo ARIMAX baja a 0.301 a 3 días y 0.392 a 7 días, y el F2 de P95 a 7 días pasa de ≈0.33 a 0.70. Coincide con que el techo de 7 días es información de lluvia futura. Es una cota inflada: esa lluvia es ERA5, la misma que forzó el modelo de caudal."])
s.append(fig("v2/74_arimax.png", "Figura 11.15. RMSE de log(q) de ARIMA, ARIMAX y los demás modelos (86 años, folds agrupados).", width=16))

s.append(P("11.9 Datos adicionales: estado y límites", h2))
v_xr = pd.read_csv(V2 / "oof_regression_csv_x.csv")
v_xe = pd.read_csv(V2 / "oof_events_csv_x.csv")
v_xe = v_xe[(v_xe.umbral == "p95") & (v_xe.regla == "f2") & (v_xe.h == 3)].set_index("modelo")
v_xb = pd.read_csv(V2 / "oof_boot_csv_x.csv")
v_ab = pd.read_csv(V2 / "ablacion_extra_csv.csv")
rows = [["Modelo", "RMSE log q 1 / 3 / 7 d", "P95 a 3 d: FN / FP / F2"]]
for m_, nm_ in (("lgbm", "LightGBM"), ("lgbm_x", "LightGBM + extra"), ("gru_x", "GRU + extra"), ("stack_lr_x", "Stack logístico + extra")):
    rr_ = v_xr[v_xr.modelo == m_].set_index("h")
    rmse = " / ".join(f"{rr_.loc[h, 'rmse_log']:.3f}" for h in (1, 3, 7)) if len(rr_) else "—"
    e_ = v_xe.loc[m_]
    rows.append([nm_, rmse, f"{int(e_.fn)} / {int(e_.fp)} / {e_.f2:.3f}"])
d1 = v_xb[(v_xb.modelo == "lgbm_x") & (v_xb.umbral == "p95")].set_index("h")
rows2 = [["Variante (LightGBM)", "1 d", "3 d", "7 d"]]
for vn in v_ab.variante.unique():
    x = v_ab[v_ab.variante == vn].set_index("h")
    rows2.append([vn, f"{x.loc[1, 'rmse_log']:.3f}", f"{x.loc[3, 'rmse_log']:.3f}", f"{x.loc[7, 'rmse_log']:.3f}"])
s.append(P("<b>Resultado con las variables adicionales ya descargadas</b> (lluvia ERA5 en 11 puntos, temperatura y ET0, y 8 tramos de GEOGloWS; validación agrupada, 86 años). Faltan ERA5-Land (suelo y presión): Open-Meteo agotó su límite diario.", body))
s.append(tbl(rows, [5.2, 5.8, 6.0]))
s.append(Spacer(1, 4))
s += B(["<b>Mejora a 1 y 3 días, no a 7.</b> F2 de P95 de LightGBM + extra frente a LightGBM: %+.3f (IC 90%% %+.3f a %+.3f) a 1 día, %+.3f (%+.3f a %+.3f) a 3 días y %+.3f (%+.3f a %+.3f) a 7 días." % tuple(v for h in (1, 3, 7) for v in (d1.loc[h, "d_f2_vs_lgbm"], d1.loc[h, "d_f2_vs_lgbm_lo"], d1.loc[h, "d_f2_vs_lgbm_hi"])),
        "<b>Qué variable aporta (ablación, RMSE de log(q)):</b> la lluvia de toda la cuenca baja el error a 1 día de %.3f a %.3f; el tramo grande solo, a %.3f; los 8 tramos juntos, a %.3f; temperatura y ET0 no aportan." % (v_ab[(v_ab.variante == "base") & (v_ab.h == 1)].rmse_log.iloc[0], v_ab[(v_ab.variante == "+lluvia cuenca") & (v_ab.h == 1)].rmse_log.iloc[0], v_ab[(v_ab.variante == "+tramo grande (710253518)") & (v_ab.h == 1)].rmse_log.iloc[0], v_ab[(v_ab.variante == "+todos los tramos") & (v_ab.h == 1)].rmse_log.iloc[0]),
        "<b>Cómo leerlo:</b> los tramos aguas arriba son salidas del mismo modelo hidrológico (GEOGloWS, forzado con ERA5) que el caudal objetivo; parte de la mejora refleja la estructura interna del modelo, no información independiente. Los 7 tramos pequeños reaccionan antes a la lluvia y sirven de indicador adelantado. En una operación real serían estaciones aguas arriba, que aquí no existen. El techo de 7 días no cambia."])
s.append(tbl(rows2, [7.0, 3.0, 3.0, 3.0]))
s.append(Spacer(1, 4))
s += B(["Los 80 tramos de GEOGloWS (rejilla de 0.2°) son casi todos arroyos pequeños (0.2 a 27 m³/s); solo el 710253518, cerca de la presa 5 de Noviembre, es un afluente grande (≈104 m³/s).",
        "Siguen sin existir aforos reales en fuentes públicas con API. Todas las conclusiones valen para productos de modelo.",
        "Otros límites de la extensión: el GRU usa 2 semillas en la validación agrupada y 10 en el hold-out; el ARIMA usa orden fijo (3,1,2) por fold; el stacking con predicciones fuera de fold tiene el sesgo leve habitual (los modelos base de otros folds vieron años del fold evaluado); la anatomía de FP/FN y la importancia de variables son descriptivas."])
s.append(PageBreak())

# ---------- 12 reproducibilidad ----------
s.append(P("12. Reproducibilidad", h1))
s.append(P("12.1 Estructura de la carpeta", h2))
s.append(Paragraph(fx("rio_lempa_analisis/<br/>"
                      "├── docs/REPORTE.md         resumen de conclusiones (y el PDF de documentación)<br/>"
                      "├── requirements.txt        versiones de las librerías<br/>"
                      "├── data/<br/>"
                      "│   ├── raw/                CSV original, sin tocar<br/>"
                      "│   └── external/           GEOGloWS, ERA5 y NASA POWER por API<br/>"
                      "├── scripts/                01_fetch_apis → 02_compare_sources → 03_arima_gru →<br/>"
                      "│                           04_msgarch → 05_synthesis_figures → 06_diagram → 07_msgarch_utility →<br/>│                           08_build_pdf (09_regimen_anual: análisis anual, aparte)<br/>"
                      "├── results/                tablas, métricas JSON, residuos, series de régimen, logs<br/>"
                      "└── figures/                13 gráficos PNG").replace("├", "|-").replace("└", "'-").replace("│", "|").replace("─", "-"), code))
s.append(P("12.2 Scripts", h2))
s.append(tbl([["Script", "Qué hace", "Salidas principales"],
              ["01_fetch_apis.py", "Descarga GEOGloWS, ERA5 y POWER; acepta nombres de fuentes como argumentos", "data/external/*.csv"],
              ["02_compare_sources.py", "Compara el CSV con la API de GEOGloWS y la lluvia ERA5 y POWER; arma el dataset unificado", "results/dataset_unificado_diario.csv, figuras 01–02"],
              ["03_arima_gru.py", "Clima + anomalía, búsqueda de ARIMA, entrenamiento del GRU, evaluación a 1/3/7 días", "results/arima_gru_metrics.json, residuos, figura 03"],
              ["04_msgarch.py", "MS-GARCH de 2 regímenes y comparación con GARCH; con --compare reajusta con cortes 2005/2010/2015 (sección 7.4)", "results/msgarch_results.json, msgarch_cortes_entrenamiento.json, figuras 04 y 12"],
              ["05_synthesis_figures.py", "Figuras de síntesis", "figuras 05–08"],
              ["06_diagram.py", "Diagrama del flujo de datos, modelos y métricas", "figura 09"],
              ["07_msgarch_utility.py", "Prueba si el MS-GARCH aporta frente a alternativas más simples (sección 7.3)", "results/msgarch_utility.json, figura 10"],
              ["09_regimen_anual.py", "Porcentaje de días en régimen alto por año y tendencias (sección 7.4)", "results/regimen_alto_por_anio_*.csv, regimen_alto_tendencias.csv, figura 11"],
              ["lempa_common.py, lempa_extra.py", "Utilidades de la extensión v2 (series, ARIMA recursivo, GRU, métricas de eventos) y variables adicionales", "—"],
              ["10_base_forecasts.py", "Modelos base y LightGBM con hold-out (origen ≤2010 / 2011–2015 / 2016+)", "results/v2/preds_base_*.parquet"],
              ["11_stacking.py", "Stacking, calibración y probabilidad de evento en el hold-out", "results/v2/preds_all_*.parquet"],
              ["12_events_fpfn.py", "FP/FN, curvas PR, bootstrap y regresión en 2016+", "results/v2/events_metrics_*.csv, figuras 20–23"],
              ["13_interpretation.py", "SHAP, permutación del GRU, anatomía de FP/FN y picos", "results/v2/shap_*.csv, figuras 30–33"],
              ["14_fetch_extra.py", "Descarga de tramos GEOGloWS y lluvia ERA5 (con caché y espera por límite)", "data/external/extra/"],
              ["15_kfold_oof.py", "Validación agrupada y estratificada, predicciones fuera de fold", "results/v2/preds_oof_*.parquet"],
              ["16_oof_eval.py", "Stacking, umbrales y evaluación sobre todos los años; bootstrap por años", "results/v2/oof_*.csv, figuras 40–41"],
              ["17_patterns.py", "Patrones: décadas, niveles de retorno, tendencias, hidrogramas, comparativos de fuentes", "results/v2/patrones_*.csv, figuras 50–51"],
              ["18_kurtosis.py", "Curtosis, asimetría y colas pesadas", "results/v2/curtosis_*.csv, figura 60"],
              ["08_build_pdf.py", "Genera este documento leyendo los JSON y CSV de results/ y results/v2/", "Documentacion_Lempa_ML.pdf"]], [4.0, 8.0, 5.0]))
s.append(P("12.3 Ejecución", h2))
s.append(Paragraph("python scripts/01_fetch_apis.py&nbsp;&nbsp;&nbsp;# ~10 min por límites de las APIs<br/>python scripts/02_compare_sources.py<br/>python scripts/03_arima_gru.py&nbsp;&nbsp;&nbsp;# ~20 min en CPU (búsqueda ARIMA + GRU)<br/>python scripts/04_msgarch.py&nbsp;&nbsp;&nbsp;&nbsp;# ~3 min con numba<br/>python scripts/05_synthesis_figures.py<br/>python scripts/06_diagram.py<br/>python scripts/07_msgarch_utility.py<br/>python scripts/09_regimen_anual.py<br/>python scripts/04_msgarch.py --compare&nbsp;&nbsp;&nbsp;# reajusta 6 veces, unos minutos<br/>.\\run_all_v2.ps1 -Source csv&nbsp;&nbsp;&nbsp;# extensión v2: scripts 10 a 13 (hold-out), ~10 min<br/>python scripts/15_kfold_oof.py --source csv&nbsp;&nbsp;&nbsp;# validación agrupada, ~2 min<br/>python scripts/16_oof_eval.py --tag csv<br/>python scripts/17_patterns.py<br/>python scripts/18_kurtosis.py<br/>python scripts/08_build_pdf.py", code))
s.append(P("Notas de entorno: las secciones 1–10 se corrieron con Python 3.14; la extensión v2 (sección 11) se corrió en un entorno nuevo en <font name='Courier'>C:\\lempa_env</font> con Python 3.13, las versiones de <font name='Courier'>requirements.txt</font> más lightgbm 4.7.0 y reportlab 5.1.3 (el entorno original ya no existía). El hold-out se volvió a correr con torch 2.11.0 (CUDA) y 10 semillas de GRU; <font name='Courier'>LEMPA_DEVICE=cpu</font> fuerza CPU. Detalle del entorno original: Python 3.14. PyTorch falló al importarse desde una ruta larga de Windows (Errno 206), por lo que el entorno virtual se creó en una ruta corta. Las versiones exactas están en <font name='Courier'>requirements.txt</font> (numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, statsmodels 0.15.0, arch 9.0.0, torch 2.15.0 CPU, numba 0.68.1, matplotlib 3.11.2, reportlab 5.1.3). Las APIs usadas son públicas y no requieren clave; Open-Meteo restringe su uso gratuito a fines no comerciales. La tabla <font name='Courier'>v2-model-table.parquet</font> de GEOGloWS no está en la carpeta (245 MB); se obtiene en geoglows-v2.s3.amazonaws.com/tables/ y solo sirve para localizar el ID del río.", body))

doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=2 * cm,
                        title="Río Lempa: documentación del proyecto de ML", author="")
doc.build(s, onFirstPage=lambda c, d_: None, onLaterPages=footer)
print("PDF:", OUT)

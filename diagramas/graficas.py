"""
Gráficas de la memoria: forma de las funciones de pertenencia, conjuntos de M1, ejemplo de centroide, compuerta y mapa de incendios.
Los conjuntos, la compuerta y el ejemplo salen de los objetos del modelo; el mapa, de datos/cuenca_incendios.json.
"""
import json
import math
import os

import numpy as np

from esquema import inferencia
from estilo import Ejes, Lienzo, ancho_texto, num
from fuentes import ESTACIONES

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
F = dict(t=20, s=18, p=16)


def vertices(var, termino):
    """Abscisas en las que cambia la pendiente de la función de pertenencia (sus parámetros)."""
    x, y = var.universe.astype(float), var[termino].mf.astype(float)
    d = np.diff(y) / np.diff(x)
    return [round(float(x[i]), 3) for i in range(1, len(x) - 1) if abs(d[i] - d[i - 1]) > 1e-6]


def titulo_panel(L, x, y, letra, titulo, unidad="", tam=None):
    L.tramos(x, y, [(letra + ")  ", 700, None), (titulo, 600, None), (unidad, 400, L.t["tinta2"])], tam=tam or F["s"])


def rotulo_termino(L, x, y, color, texto, ancla="middle", tam=None):
    """Nombre de un conjunto con un punto de su color delante."""
    tam = tam or F["p"]
    w = ancho_texto(texto, tam) + 15
    x0 = x - (w / 2 if ancla == "middle" else w if ancla == "end" else 0)
    L.circulo(x0 + 5, y - tam * 0.33, 5, fill=color)
    L.texto(x0 + 15, y, texto, tam=tam)


# ------------------------------------------------------------------ Figura 4.2
def formas(c, tema="claro"):
    L = Lienzo(1000, 346, tema)
    vl, _, vq, _, _ = c.variables
    casos = ((vl, "moderada", (0.0, 9.0), 2.0, "a", "Triangular: «lluvia moderada»", "  (mm/h)", "abc"),
             (vq, "medio", (0.0, 46.0), 33.0, "b", "Trapezoidal: «caudal medio»", "  (m³/s)", "abcd"))
    for k, (var, termino, xlim, x0, letra, titulo, unidad, nombres) in enumerate(casos):
        x = 62 + k * 500
        titulo_panel(L, x - 30, 30, letra, titulo, unidad)
        e = Ejes(L, x, 76, 400, 200, xlim)
        e.marcas_y([0, 1], tam=F["p"])
        L.texto(x - 7, 62, "μ", tam=F["s"], color=L.t["tinta2"], ancla="end")
        mf = var[termino].mf
        e.area(var.universe, mf, L.t["difuso"], opacidad=0.13)
        e.base()
        e.curva(var.universe, mf, L.t["difuso"], sw=3, sin_ceros=True)
        for nombre, v in zip(nombres, vertices(var, termino)):
            mu = float(np.interp(v, var.universe, mf))
            if mu > 0:
                L.linea(e.X(v), e.Y(mu), e.X(v), e.Y(0), L.t["eje"], 1.4)
            L.linea(e.X(v), e.Y(0), e.X(v), e.Y(0) + 6, L.t["tinta3"], 1.6)
            L.texto(e.X(v), e.Y(0) + 28, nombre, tam=F["s"], peso=700, ancla="middle")
            L.texto(e.X(v), e.Y(0) + 50, num(v), tam=F["p"], color=L.t["tinta2"], ancla="middle")
        mu0 = float(np.interp(x0, var.universe, mf))
        punteado = 'stroke-dasharray="3 4"'
        L.linea(e.X(x0), e.Y(0), e.X(x0), e.Y(mu0), L.t["tinta"], 1.6, extra=punteado)
        L.linea(e.x, e.Y(mu0), e.X(x0), e.Y(mu0), L.t["tinta"], 1.6, extra=punteado)
        L.circulo(e.X(x0), e.Y(mu0), 6, fill=L.t["tinta"], stroke=L.t["fondo"], sw=2)
        dx, dy, ancla = (-10, -10, "end") if k == 0 else (14, -4, "start")      # al lado del punto en el que no pasa la función
        L.tramos(e.X(x0) + dx, e.Y(mu0) + dy, [(f"μ({num(x0)}) = ", 400, L.t["tinta2"]), (num(mu0, 2), 700, None)], tam=F["p"], ancla=ancla)
    return L


# ------------------------------------------------------------------ Figura 4.3
PANELES = (  # (índice de la variable, título, unidad, universo mostrado, marcas, universo real, [(término, nombre, x del rótulo, ancla)])
    (0, "Intensidad de lluvia", "  (mm/h)", (0, 12), [0, 2, 4, 6, 8, 10, 12], "0 a 30",
     [("debil", "débil", 0.0, "start"), ("moderada", "moderada", 4.0, "middle"), ("fuerte", "fuerte", 10.0, "middle")]),
    (1, "Lluvia previa, 72 h", "  (mm)", (0, 45), [0, 10, 20, 30, 40], "0 a 200",
     [("seca", "seca", 0.0, "start"), ("humeda", "húmeda", 14.0, "middle"), ("saturada", "saturada", 36.0, "middle")]),
    (2, "Caudal previo", "  (m³/s)", (0, 60), [0, 10, 20, 30, 40, 50, 60], "0 a 500",
     [("bajo", "bajo", 0.0, "start"), ("medio", "medio", 18.5, "middle"), ("alto", "alto", 50.0, "middle")]),
    (3, "Tendencia en 24 h", "  (%)", (-25, 25), [-20, -10, 0, 10, 20], "−60 a 150",
     [("bajando", "bajando", -17.0, "middle"), ("estable", "estable", 0.0, "middle"), ("subiendo", "subiendo", 17.0, "middle")]),
    (4, "Salida: coeficiente de escorrentía C", "", (0, 1), [0, 0.2, 0.4, 0.6, 0.8, 1], "0 a 1",
     [("bajo", "bajo", 0.0, "start"), ("medio", "medio", 0.3, "middle"), ("alto", "alto", 0.55, "middle"), ("muy_alto", "muy alto", 0.9, "middle")]),
)


def panel_conjuntos(c, L, x, y, w, h, k, letra, tam_marcas):
    indice, titulo, unidad, xlim, marcas, universo, terminos = PANELES[k]
    var = c.variables[indice]
    titulo_panel(L, x - 26, y, letra, titulo, unidad)
    e = Ejes(L, x, y + 40, w, h, xlim)
    e.marcas_y([0, 1], tam=tam_marcas)
    colores = L.t["terminos"] if indice < 4 else L.t["ordinal"]
    e.base()
    for (termino, nombre, xr, ancla), color in zip(terminos, colores):
        e.curva(var.universe, var[termino].mf, color, sw=3, sin_ceros=True)
        rotulo_termino(L, e.X(xr), y + 32, color, nombre, ancla=ancla, tam=tam_marcas)
    textos = [("+" if v > 0 and indice == 3 else "") + num(v) for v in marcas]
    e.marcas_x(marcas, tam=tam_marcas, textos=textos)
    if indice < 4:      # el eje está recortado: se dice hasta dónde llega el universo
        L.texto(x + w, y, f"universo {universo} · eje recortado", tam=tam_marcas - 2, color=L.t["tinta2"], ancla="end")


def conjuntos(c, tema="claro", movil=False):
    if movil:
        L = Lienzo(600, 1180, tema)
        for k in range(5):
            panel_conjuntos(c, L, 46, 28 + k * 232, 532, 118, k, "abcde"[k], 17)
        return L
    L = Lienzo(1000, 662, tema)
    for k in range(4):
        panel_conjuntos(c, L, 56 + (k % 2) * 500, 26 + (k // 2) * 216, 420, 112, k, "abcd"[k], F["p"])
    panel_conjuntos(c, L, 56, 458, 920, 132, 4, "e", F["p"])
    return L


# ------------------------------------------------------------------ Figura 4.4
def centroide(c, tema="claro"):
    """El ejemplo del texto: 6 mm/h, 14 mm de lluvia previa, 18 m³/s y río estable."""
    niveles, agregado, centro = inferencia(c.variables, 6.0, 14.0, 18.0, 0.0)
    activos = {n: w for n, w in niveles.items() if w > 1e-6}
    assert sorted(activos) == ["alto", "medio"] and abs(centro - 0.43) < 0.006, (activos, centro)
    vC = c.variables[4]
    L = Lienzo(1000, 396, tema)
    gris = L.t["tinta2"]
    paneles = (("a", "Primera regla", "medio", L.t["ordinal"][1]), ("b", "Segunda regla", "alto", L.t["ordinal"][2]), ("c", "Unión y centroide", None, L.t["difuso"]))
    textos = ((("SI la lluvia es moderada (", "0,33", ")"), "ENTONCES escorrentía media"),
              (("SI la lluvia es fuerte (", "0,33", ")"), "ENTONCES escorrentía alta"),
              (("Máximo de los dos recortes;", "", ""), "su centro de gravedad es C"))
    for k, (letra, titulo, nivel, color) in enumerate(paneles):
        x = 48 + k * 330
        titulo_panel(L, x - 26, 28, letra, titulo)
        e = Ejes(L, x, 66, 276, 190, (0, 1))
        if k == 0:
            e.marcas_y([0, 1], tam=F["p"])
        if nivel:
            recorte = np.minimum(activos[nivel], vC[nivel].mf)
            e.area(vC.universe, recorte, color, opacidad=0.32)
            e.base()
            e.curva(vC.universe, vC[nivel].mf, color, sw=1.4, extra='stroke-opacity="0.55"', sin_ceros=True)
            e.curva(vC.universe, recorte, color, sw=2.8, sin_ceros=True)
            L.linea(x, e.Y(activos[nivel]), x + 276, e.Y(activos[nivel]), L.t["tinta"], 1.2, extra='stroke-dasharray="3 4"')
            L.texto(x + 276, e.Y(activos[nivel]) - 30, "activación", tam=F["p"], color=gris, ancla="end")
            L.texto(x + 276, e.Y(activos[nivel]) - 10, num(activos[nivel], 2), tam=F["p"], peso=700, ancla="end")
        else:
            e.area(vC.universe, agregado, color, opacidad=0.32)
            e.base()
            e.curva(vC.universe, agregado, color, sw=2.8, sin_ceros=True)
            L.linea(e.X(centro), e.Y(0.72), e.X(centro), e.Y(0), L.t["tinta"], 2.4)
            L.circulo(e.X(centro), e.Y(0), 5, fill=L.t["tinta"], stroke=L.t["fondo"], sw=2)
            L.tramos(e.X(centro), e.Y(0.72) - 12, [("C = ", 400, gris), (num(centro, 2), 700, None)], tam=F["t"] + 2, ancla="middle")
        e.marcas_x([0, 0.5, 1], tam=F["p"])
        (si, valor, fin), entonces = textos[k]
        L.tramos(x - 26, 330, [(si, 400, gris), (valor, 700, None), (fin, 400, gris)], tam=F["p"])
        L.texto(x - 26, 354, entonces, tam=F["p"], peso=600)
    L.texto(22, 384, "En las dos reglas, las otras tres entradas (lluvia previa «húmeda», caudal «medio», río «estable») pertenecen con grado 1.",
            tam=F["p"], color=gris)
    return L


# ------------------------------------------------------------------ Figura 4.5
def compuerta(c, tema="claro", movil=False):
    m = c.m
    ancho_l, alto_l, tam = (600, 516, 18) if movil else (1000, 430, F["p"])
    L = Lienzo(ancho_l, alto_l, tema)
    gris = L.t["tinta2"]
    xmax = 140
    casos = ((20.0, L.t["terminos"][2], "caudal no bajo (10 m³/s o más)"),
             (7.5, L.t["terminos"][1], "caudal intermedio (7,5 m³/s)"),
             (2.0, L.t["terminos"][0], "caudal bajo (5 m³/s o menos)"))
    if movil:       # la clave va encima: dentro no cabe sin tapar las curvas
        e = Ejes(L, 52, 134, 530, 300, (0, xmax), (0, 1.04))
        L.texto(12, 24, "G, grado de «cuenca recargada»", tam=tam, color=gris)
        clave = [(52, 54 + k * 26) for k in range(3)]
    else:
        e = Ejes(L, 66, 40, 910, 320, (0, xmax), (0, 1.04))
        L.texto(22, 22, "G, grado de «cuenca recargada»", tam=tam, color=gris)
        clave = [(92, e.Y(0.935) + k * 23) for k in range(3)]
    e.marcas_y([0, 0.25, 0.5, 0.75, 1], tam=tam - 1 if movil else tam)
    ws = np.arange(0, xmax + 0.25, 0.25)
    for caudal, color, _ in casos:
        e.curva(ws, [m.grado_recarga(v, caudal) for v in ws], color, sw=3.2)
    e.base()
    a_h, a_s, ancho, g0 = m.hum_a_humeda, m.hum_a_seca, m.hum_ancho, m.hum_g0
    e.marcas_x([0, 80, 100, 120, 140] if movil else [0, 20, 60, 80, 100, 120, 140], tam=tam)
    for v in (a_h, a_s):
        L.linea(e.X(v), e.Y(g0), e.X(v), e.Y(0) + 7, L.t["tinta"], 1.6)
        L.texto(e.X(v), e.Y(0) + 7 + tam, num(v, 0), tam=tam, peso=700, ancla="middle")
    L.texto(e.x + e.w / 2, alto_l - 14, "humedad acumulada W (mm, memoria de 10 días)", tam=tam, color=gris, ancla="middle")
    for (x, y), (_, color, texto) in zip(clave, casos):
        L.linea(x, y - 5, x + 28, y - 5, color, 4)
        L.texto(x + 36, y, texto, tam=tam)
    L.texto(e.X(2), e.Y(g0) - 10, ("" if movil else "mínimo ") + f"g₀ = {num(g0, 2)}", tam=tam, color=gris)
    # anchura de la transición, medida sobre el caso de caudal bajo
    y = e.Y(0.13)
    L.flecha([(e.X(a_s + ancho / 2), y), (e.X(a_s) + 2, y)], color=L.t["tinta3"], sw=1.4)
    L.flecha([(e.X(a_s + ancho / 2), y), (e.X(a_s + ancho) - 2, y)], color=L.t["tinta3"], sw=1.4)
    L.texto(e.X(a_s + ancho / 2), y - 9, f"{num(ancho, 0)} mm" + ("" if movil else " de transición"), tam=tam, color=gris, ancla="middle", halo=L.t["fondo"])
    for v in (a_s, a_s + ancho):
        L.linea(e.X(v), y - 7, e.X(v), y + 7, L.t["tinta3"], 1.4)
    return L


# ------------------------------------------------------------------ Figura 6.1 (memoria): el episodio del 22-29 de febrero de 2024
def nieve_episodio(c=None):
    """Lluvia, caudal y balance de agua del episodio de febrero de 2024. Los datos salen de estudios/estudio_nieve_episodios.py."""
    import pandas as pd
    ruta = os.path.join(RAIZ, "resultados", "nieve", "episodio_2024-02-22.csv")
    d = pd.read_csv(ruta, index_col=0, parse_dates=True)
    resumen = json.load(open(os.path.join(RAIZ, "resultados", "nieve", "resumen.json"), encoding="utf-8"))["episodio_2024_02_22"]
    fases = resumen["fases"]
    L = Lienzo(1000, 700)
    t, gris, tam = L.t, L.t["tinta2"], F["p"]
    n = len(d)                                              # 169 horas: de las 10:00 del 22 a las 10:00 del 29
    h = np.arange(n)
    x0, w = 78, 750
    corte = [int(round((pd.Timestamp(f["inicio"]) - d.index[0]).total_seconds() / 3600)) for f in fases] + [n - 1]
    ey = Ejes(L, x0, 150, w, 190, (0, n - 1), (0, 175))       # caudal
    eb = Ejes(L, x0, 428, w, 200, (0, n - 1), (0, 100))       # acumulados
    # franjas de las tres fases y su rótulo
    for k, f in enumerate(fases):
        nombre, a, b = f["fase"], corte[k], corte[k + 1]
        if k == 1:
            L.rect(ey.X(a), 56, ey.X(b) - ey.X(a), eb.y + eb.h - 56, fill=t["tinte_datos"])
        centro = (ey.X(a) + ey.X(b)) / 2
        cabeza, detalle = nombre.split(": ")[0], nombre.split(": ")[1]
        L.texto(centro, 80, cabeza, tam=tam, color=gris, ancla="middle")
        L.texto(centro, 104, f"{num(f['lluvia_mm'], 1)} → {num(f['escorrentia_obs_mm'], 1)} mm", tam=tam + 3, peso=700, ancla="middle")
    L.texto(22, 36, "En cada tramo, milímetros de lluvia → milímetros que salen por el río:", tam=tam, color=gris)
    for k in (1, 2):
        for e in (ey, eb):
            L.linea(ey.X(corte[k]), e.y, ey.X(corte[k]), e.y + e.h, t["eje"], 1.2, extra='stroke-dasharray="4 4"')
    # días
    dias = [(int(i), (d.index[0] + pd.Timedelta(hours=int(i))).strftime("%-d feb")) for i in range(n) if (d.index[0] + pd.Timedelta(hours=int(i))).hour == 0]
    # a) lluvia (barras colgadas) y caudal
    titulo_panel(L, 22, 130, "a", "Lluvia sobre la cuenca (mm/h) y caudal en Parada", " (m³/s)")
    ancho_b = w / (n - 1)

    def muestra(x, y, color, trazos, largo=26):
        L.linea(x, y, x + largo, y, color, 3, extra='stroke-dasharray="7 4"' if trazos else "")
    for i in range(n):
        v = float(d.lluvia.iloc[i])
        if v > 0:
            L.rect(ey.X(i) - ancho_b / 2 + 0.4, ey.y, ancho_b - 0.8, min(v, 12) / 12 * 34, fill=t["datos"], extra='fill-opacity="0.7"')
    ey.marcas_y([0, 50, 100, 150], tam=tam - 1)
    ey.curva(h, d.q_obs.values, t["tinta"], sw=3)
    ey.curva(h, d.q_sim.values, t["difuso"], sw=3, extra='stroke-dasharray="9 5"')
    ey.base()
    muestra(ey.X(115), ey.Y(150), t["tinta"], False)
    L.texto(ey.X(115) + 34, ey.Y(150) + 5, f"río, pico de {num(resumen['pico_obs'], 0)} m³/s", tam=tam, peso=700)
    muestra(ey.X(115), ey.Y(125), t["difuso"], True)
    L.texto(ey.X(115) + 34, ey.Y(125) + 5, f"modelo, pico de {num(resumen['pico_sim'], 0)} m³/s", tam=tam, color=gris)
    L.linea(x0 + w + 16, ey.y, x0 + w + 16, ey.y + 5 / 12 * 34, t["tinta3"], 1.6)           # escala de las barras de lluvia
    L.texto(x0 + w + 24, ey.y + 5 / 12 * 34 - 1, "5 mm/h", tam=tam - 1, color=gris)
    # b) balance acumulado
    titulo_panel(L, 22, 408, "b", "Agua acumulada desde el inicio del episodio", " (mm)")
    eb.marcas_y([0, 25, 50, 75, 100], tam=tam - 1)
    eb.curva(h, d.lluvia_acum.values, t["datos"], sw=3.4)
    eb.curva(h, d.esc_obs_acum.values, t["tinta"], sw=3)
    eb.curva(h, d.esc_sim_acum.values, t["difuso"], sw=3, extra='stroke-dasharray="9 5"')
    eb.base()
    for v, color, texto, trazos in ((resumen["lluvia_mm"], t["datos"], "lluvia", False), (resumen["escorrentia_obs_mm"], t["tinta"], "río", False), (resumen["escorrentia_sim_mm"], t["difuso"], "modelo", True)):
        muestra(x0 + w + 8, eb.Y(v), color, trazos, largo=20)
        L.texto(x0 + w + 34, eb.Y(v) + 5, f"{texto} {num(v, 1)} mm", tam=tam, peso=700 if texto == "río" else 400, color=None if texto == "río" else gris)
    # lo que aún no ha salido al terminar la primera fase
    i1 = corte[1] - 1                                       # última hora de la primera fase
    lluvia1, rio1 = float(d.lluvia_acum.iloc[i1]), float(d.esc_obs_acum.iloc[i1])
    xb = eb.X(i1) - 9
    L.linea(xb, eb.Y(lluvia1), xb, eb.Y(rio1), t["tinta3"], 1.6)
    for v in (lluvia1, rio1):
        L.linea(xb - 5, eb.Y(v), xb + 5, eb.Y(v), t["tinta3"], 1.6)
    L.texto(xb - 10, eb.Y((lluvia1 + rio1) / 2) - 2, f"{num(lluvia1 - rio1, 1)} mm", tam=tam, peso=700, ancla="end", halo=t["fondo"])
    L.texto(xb - 10, eb.Y((lluvia1 + rio1) / 2) + 17, "sin salir por el río", tam=tam, color=gris, ancla="end", halo=t["fondo"])
    eb.marcas_x([i for i, _ in dias], tam=tam - 1, textos=[x for _, x in dias])
    L.texto(x0 + w / 2, 692, "hora local, de las 10:00 del 22 de febrero de 2024 a las 10:00 del 29", tam=tam, color=gris, ancla="middle")
    # clave de las líneas del panel a
    return L


# ------------------------------------------------------------------ M3 (README)
def m3(c, tema="claro", movil=False):
    """Los tres conjuntos de r = pico previsto / nivel y la probabilidad que resulta de ellos."""
    al = c.alerta
    cons = al.cfg["consecuentes_corto"]
    rmax = 1.7
    rs = np.linspace(0, rmax, 681)
    mus = {n: [al.pertenencias(r)[n] for r in rs] for n in al.conjuntos}
    ps = [al.grado(r) for r in rs]
    if movil:
        L, tam = Lienzo(600, 640, tema), 18
        cajas = ((62, 74, 520, 130), (62, 358, 520, 210))
        titulos = ((12, 26), (12, 308))
    else:
        L, tam = Lienzo(1000, 372, tema), F["p"]
        cajas = ((52, 82, 400, 220), (560, 82, 416, 220))
        titulos = ((22, 30), (512, 30))
    gris = L.t["tinta2"]
    titulo_panel(L, *titulos[0], "a", "¿A qué distancia está el pico?", tam=tam + 2)
    e = Ejes(L, *cajas[0], (0, rmax))
    e.marcas_y([0, 1], tam=tam)
    e.base()
    for (nombre, color, x_rotulo) in zip(("lejos", "cerca", "superado"), L.t["terminos"], (0.3, 0.9, 1.45)):
        e.curva(rs, mus[nombre], color, sw=3, sin_ceros=True)
        rotulo_termino(L, e.X(x_rotulo), e.y - 10, color, nombre, tam=tam)
    textos = [num(v) for v in (0, 0.5, 1, 1.5)]
    e.marcas_x([0, 0.5, 1, 1.5], tam=tam, textos=textos)
    L.texto(e.x + e.w / 2, e.y + e.h + 2 * tam + 14, "r = pico previsto ÷ nivel", tam=tam, color=gris, ancla="middle")

    titulo_panel(L, *titulos[1], "b", "Probabilidad de cruzar el nivel", tam=tam + 2)
    e = Ejes(L, *cajas[1], (0, rmax))
    e.marcas_y([0, 0.5, 1], tam=tam, textos=["0 %", "50 %", "100 %"])
    e.base()
    e.area(rs, ps, L.t["difuso"], opacidad=0.14)
    e.curva(rs, ps, L.t["difuso"], sw=3)
    e.marcas_x([0, 0.5, 1, 1.5], tam=tam, textos=textos)
    L.texto(e.x + e.w / 2, e.y + e.h + 2 * tam + 14, "r = pico previsto ÷ nivel", tam=tam, color=gris, ancla="middle")
    for r, nombre, dx, dy, ancla in ((0.3, "lejos", 0, -12, "middle"), (0.925, "cerca", 0, -14, "middle"), (1.45, "superado", 0, -12, "middle")):
        p = al.grado(r)
        L.circulo(e.X(r), e.Y(p), 5.5, fill=L.t["difuso"], stroke=L.t["fondo"], sw=2)
        assert abs(p - cons[nombre]) < 1e-9, (r, p, cons[nombre])
        L.texto(e.X(r) + dx, e.Y(p) + dy, f"{num(100 * p, 1 if p < 0.01 else 0)} %", tam=tam, peso=700, ancla=ancla, halo=L.t["fondo"])
    return L


# ------------------------------------------------------------------ capturas de la aplicación (README)
PANTALLAS = (("app_ahora", "Ahora", "estado del río, previsión y seguimiento", 0),        # el último número: fila del original donde se recorta
             ("app_simulador", "Simulador", "inventa una tormenta y mira qué pasa", 0),
             ("app_difuso", "El difuso por dentro", "pertenencias, reglas activadas y centroide", 302),
             ("app_validacion", "Validación", "todos los resultados, también los que no favorecen", 0))


def capturas():
    """Rutas de las capturas de docs/, o None si falta alguna."""
    rutas = [os.path.join(RAIZ, "docs", p[0] + ".png") for p in PANTALLAS]
    return rutas if all(os.path.exists(r) for r in rutas) else None


def pantallas(c, tema="claro", movil=False):
    """Las cuatro capturas en una sola imagen: rejilla de 2 × 2, o en columna para el móvil."""
    ancho_l = 600 if movil else 1000
    w = ancho_l - 2 if movil else 486
    h = round(w * 1800 / 2480)
    cabecera = 64 if movil else 56
    paso = cabecera + h + 30
    L = Lienzo(ancho_l, paso * (4 if movil else 2) - 28, tema)
    for k, (ruta, (_, titulo, nota, desde)) in enumerate(zip(capturas(), PANTALLAS)):
        x = 1 if movil else 1 + (k % 2) * (ancho_l - 2 - w)
        y = k * paso if movil else (k // 2) * paso
        L.texto(x + 2, y + (24 if movil else 21), titulo, tam=22 if movil else 19, peso=700)
        L.texto(x + 2, y + (50 if movil else 43), nota, tam=18 if movil else 15, color=L.t["tinta2"])
        L.imagen(x, y + cabecera, w, h, ruta, desde=desde)
    return L


# ------------------------------------------------------------------ Figura 3.1
def mapa(c, tema="claro"):
    ruta = os.path.join(RAIZ, "datos", "cuenca_incendios.json")
    with open(ruta, encoding="utf-8") as f:
        d = json.load(f)
    L = Lienzo(1000, 748, tema)
    t, gris = L.t, L.t["tinta2"]
    lon0, lon1, lat0, lat1 = -7.412, -6.998, 42.428, 42.752
    km_grado = 111.2
    cos = math.cos(math.radians((lat0 + lat1) / 2))
    ancho_km, alto_km = (lon1 - lon0) * km_grado * cos, (lat1 - lat0) * km_grado
    esc = min(676 / ancho_km, 700 / alto_km)
    ox, oy = 66, 14
    W, H = ancho_km * esc, alto_km * esc

    def P(lon, lat):
        return ox + (lon - lon0) * km_grado * cos * esc, oy + (lat1 - lat) * km_grado * esc

    def camino(anillos):
        return " ".join("M" + " L".join("{:.1f},{:.1f}".format(*P(*p[:2])) for p in a) + " Z" for a in anillos)

    cuenca = camino(d["cuenca"]["coordinates"])
    L.partes.append(f'<clipPath id="marco"><rect x="{ox}" y="{oy}" width="{W:.1f}" height="{H:.1f}"/></clipPath>')
    L.partes.append(f'<clipPath id="cuenca"><path d="{cuenca}"/></clipPath>')
    L.trazo(cuenca, fill=t["tinte_datos"])
    anios = sorted(int(a) for a in d["por_anio"])
    color = dict(zip(anios, t["fuego"]))
    geometrias = []
    for fuego in sorted(d["fuegos"], key=lambda f: f["anio"]):
        g = fuego["geom"]
        poligonos = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        geometrias.append((fuego["anio"], " ".join(camino(p) for p in poligonos)))
    for anio, camino_f in geometrias:            # fuera de la cuenca, atenuado
        L.trazo(camino_f, fill=color[anio], extra='fill-opacity="0.22" fill-rule="evenodd" clip-path="url(#marco)"')
    for anio, camino_f in geometrias:            # dentro de la cuenca, pleno
        L.trazo(camino_f, fill=color[anio], extra='fill-rule="evenodd" clip-path="url(#cuenca)"')
    L.trazo(cuenca, stroke=t["tinta"], sw=2.4)

    # coordenadas en el borde, discretas
    L.rect(ox, oy, W, H, stroke=t["borde"], sw=1.2)
    for lon in (-7.3, -7.2, -7.1):
        x = P(lon, lat0)[0]
        L.linea(x, oy + H, x, oy + H + 5, t["eje"], 1)
        L.texto(x, oy + H + 21, f"{num(abs(lon), 1)}° O", tam=14, color=gris, ancla="middle")
    for lat in (42.5, 42.6, 42.7):
        y = P(lon0, lat)[1]
        L.linea(ox - 5, y, ox, y, t["eje"], 1)
        L.texto(ox - 8, y + 5, f"{num(lat, 1)}° N", tam=14, color=gris, ancla="end")

    # estaciones
    altitud = {"P018": "1.147 m", "M035": "633 m", "A031": "231 m · aforo"}
    nombre = {"P018": "Vega de Brañas", "M035": "Folgoso do Courel", "A031": "Parada"}
    lado = {"P018": (-20, -54, "end"), "M035": (150, -20, "start"), "A031": (30, -6, "start")}    # dónde va el rótulo de cada una, fuera del contorno
    for est in ESTACIONES:
        x, y = P(est.lon, est.lat)
        dx, dy, ancla = lado[est.codigo]
        linea2 = f"{est.codigo} · {altitud[est.codigo]}"
        w = max(ancho_texto(nombre[est.codigo], 18, 700), ancho_texto(linea2, 15)) + 18
        xc = x + dx - (w if ancla == "end" else 0)
        L.linea(x, y, xc + (w - 6 if ancla == "end" else 6), y + dy + 38 if dy < -30 else y, t["tinta"], 1.4)
        L.rect(xc, y + dy, w, 46, fill=t["fondo"], stroke=t["borde"], sw=1.2, r=7)
        L.texto(xc + 9, y + dy + 20, nombre[est.codigo], tam=18, peso=700)
        L.texto(xc + 9, y + dy + 38, linea2, tam=15, color=gris)
        L.circulo(x, y, 8, fill=t["tinta"], stroke=t["fondo"], sw=3)

    # escala gráfica y norte
    largo = 5 * esc
    xe, ye = ox + W - largo - 22, oy + H - 22
    for k in range(5):
        L.rect(xe + k * largo / 5, ye, largo / 5, 7, fill=t["tinta"] if k % 2 == 0 else t["fondo"], stroke=t["tinta"], sw=1)
    L.texto(xe, ye - 7, "0", tam=14, ancla="middle")
    L.texto(xe + largo, ye - 7, "5 km", tam=14, ancla="middle")
    xn, yn = ox + 30, oy + 52
    L.poligono([(xn, yn - 30), (xn - 9, yn - 6), (xn, yn - 12), (xn + 9, yn - 6)], fill=t["tinta"])
    L.texto(xn, yn + 12, "N", tam=16, peso=700, ancla="middle")

    # leyenda
    xl = ox + W + 30
    L.texto(xl, 34, "Superficie quemada", tam=19, peso=700)
    L.texto(xl, 57, "dentro de la cuenca", tam=16, color=gris)
    area_ha = d["area_km2"] * 100
    for k, anio in enumerate(anios):
        y = 92 + k * 34
        ha = d["por_anio"][str(anio)]
        L.rect(xl, y - 14, 18, 18, fill=color[anio], r=4)
        L.texto(xl + 28, y, str(anio), tam=17, peso=600)
        L.texto(xl + 155, y, f"{num(ha, 0)} ha".replace(".", "\u202f"), tam=16, ancla="end")     # millares como en la Tabla 3.2
        L.texto(990, y, f"{num(100 * ha / area_ha, 1)} %", tam=16, color=gris, ancla="end")
    y = 92 + len(anios) * 34
    L.rect(xl, y - 13, 18, 16, fill=color[2022], r=4, extra='fill-opacity="0.22"')
    L.texto(xl + 28, y, "parte fuera de la cuenca", tam=16, color=gris)
    y += 54
    L.circulo(xl + 9, y - 6, 7, fill=t["tinta"])
    L.texto(xl + 28, y, "pluviómetro del SAIH", tam=16)
    y += 34
    L.rect(xl, y - 14, 18, 18, fill=t["tinte_datos"], stroke=t["tinta"], sw=2.2, r=4)
    L.texto(xl + 28, y, f"cuenca en Parada, {num(c.m.area, 0)} km²", tam=16)
    for k, texto in enumerate(("Contorno: Mghydro", "Incendios: Copernicus EFFIS", "Estaciones: SAIH (CHMS)")):
        L.texto(xl, oy + H - 44 + k * 20, texto, tam=14, color=gris)
    L.alto = int(oy + H + 34)
    return L

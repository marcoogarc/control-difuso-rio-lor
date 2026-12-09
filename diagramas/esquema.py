"""
Esquema del sistema de principio a fin, recorrido con un ejemplo que calcula el propio modelo.
Se genera con diagramas/generar.py.
"""
import math

import numpy as np
import skfuzzy as fuzz

from alerta import AlertaDifusa
from estilo import Ejes, Lienzo, ancho_texto, num
from selectores import ModeloCaudal, UMBRALES, construir_sistema_difuso, tabla_reglas

# ------------------------------------------------------------------ EJEMPLO que recorre el esquema (calculado por el modelo)
EJEMPLO = dict(mm=26.0, horas=16, q0=15.0, W0=70.0, dias=(10.0, 8.0, 5.0, 0.0, 0.0))


def ejemplo(m):
    h = EJEMPLO["horas"]
    t = np.arange(h)
    forma = np.exp(-0.5 * ((t - (h - 1) / 2) / (h / 5)) ** 2)
    lluvia = np.concatenate([np.zeros(2), np.round(forma / forma.sum() * EJEMPLO["mm"], 1)])
    q0, dias = EJEMPLO["q0"], list(EJEMPLO["dias"])
    areal, q, coefs = m.simular_zonas(np.vstack([lluvia] * 3), q0, dias, q_hace_24h=q0, humedad_mm=EJEMPLO["W0"], horas_extra=48 - len(lluvia))
    # estado en la hora de más lluvia: el mismo avance que hace simular_zonas hasta esa hora
    i = int(np.argmax(lluvia))
    previa, W = m.lluvia_previa_ponderada(dias), EJEMPLO["W0"]
    e_w = math.exp(-1.0 / (24.0 * m.hum_tau))
    for k in range(i):
        previa, W = m.beta * previa + lluvia[k], W * e_w + lluvia[k]
    G = m.grado_recarga(W, q0)
    q_m1, t_m1 = m.entradas_caudal(q, q0, q0)                 # caudal y tendencia que ve M1 en esa hora (con realimentación, simulados)
    C = m.coef_escorrentia(lluvia[i], previa, q_m1[i], t_m1[i], W, caudal_compuerta=q0)
    assert abs(C - coefs[i]) < 1e-9, "el estado reconstruido no coincide con el de la simulación"
    evaluacion = AlertaDifusa(m.alerta_cfg).evaluar(q, q0)
    return dict(lluvia=areal, q=q, i=i, i_max=float(lluvia[i]), total=float(lluvia.sum()), previa=previa, W=W, G=G, C=C,
                CM1=C / (m.escala_c * G), q0=q0, caudal=float(q_m1[i]), tendencia=float(t_m1[i]), pico=float(q.max()), niveles=evaluacion["niveles"])


def inferencia(variables, lluvia_mmh, previa_mm, caudal, tendencia):
    """Activación de cada nivel de C, conjunto agregado y centroide de M1 (para dibujarlos)."""
    vl, vp, vq, vt, vC = variables

    def mu(var, termino, x):
        return float(np.interp(x, var.universe, var[termino].mf))

    niveles = {n: 0.0 for n in ("bajo", "medio", "alto", "muy_alto")}
    for nq, npv, nl, nt, nivel in tabla_reglas():
        w = min(mu(vq, nq, caudal), mu(vp, npv, previa_mm), mu(vl, nl, lluvia_mmh), mu(vt, nt, tendencia))
        niveles[nivel] = max(niveles[nivel], w)
    agregado = np.zeros_like(vC.universe)
    for n, w in niveles.items():
        agregado = np.maximum(agregado, np.minimum(w, vC[n].mf))
    return niveles, agregado, float(fuzz.defuzz(vC.universe, agregado, "centroid"))


class Contexto:
    def __init__(self):
        self.m = ModeloCaudal()
        _, self.variables = construir_sistema_difuso()
        self.ej = ejemplo(self.m)
        self.alerta = AlertaDifusa(self.m.alerta_cfg)


def pct(g):
    v = 100 * g
    return f"{num(v, 1)} %" if v < 1 else f"{num(v, 0)} %"


# ------------------------------------------------------------------ PIEZAS DEL ESQUEMA
def cabecera(L, x, y, w, titulo, F, sub=None, tipo=None):
    L.texto(x + 22, y + F["t"] + 11, titulo, tam=F["t"], peso=700)
    if tipo and ancho_texto(titulo, F["t"], 700) + ancho_texto(tipo, F["p"]) + 56 < w:
        L.texto(x + w - 16, y + F["t"] + 11, tipo, tam=F["p"], color=L.t["tinta2"], ancla="end")
    if sub:
        L.texto(x + 22, y + F["t"] + 11 + F["s"] + 8, sub, tam=F["s"], color=L.t["tinta2"])


def mini_hietograma(L, x, y, w, h, lluvia, color):
    maximo = max(lluvia) or 1
    paso = w / len(lluvia)
    for k, v in enumerate(lluvia):
        alto = h * v / maximo
        if alto > 0.5:
            L.rect(x + k * paso, y + h - alto, paso - 1.6, alto, fill=color, r=1.5)
    L.linea(x, y + h, x + w, y + h, L.t["eje"], 1)


def nodo_prevista(L, x, y, w, h, F, c, hie_w=150):
    L.tarjeta(x, y, w, h, "datos")
    cabecera(L, x, y, w, "Lluvia prevista", F, sub="ICON-EU, 5 días, corregida por estación", tipo="datos")
    base = y + h - 16
    L.tramos(x + 22, base, [("Ejemplo: ", 400, L.t["tinta2"]), (f"{num(c.ej['total'], 0)} mm en {EJEMPLO['horas']} h", 600, None)], tam=F["s"])
    mini_hietograma(L, x + w - hie_w - 18, base - 30, hie_w, 30, c.ej["lluvia"][:24], L.t["tinta3"])


def nodo_observados(L, x, y, w, h, F, c):
    L.tarjeta(x, y, w, h, "datos")
    cabecera(L, x, y, w, "Datos observados", F, sub="SAIH: caudal en Parada y 3 pluviómetros", tipo="datos")
    base = y + h - 16
    L.tramos(x + 22, base, [("Ejemplo: ", 400, L.t["tinta2"]), (f"río a {num(c.ej['q0'], 0)} m³/s y estable", 600, None)], tam=F["s"])


def nodo_estado(L, x, y, w, h, F, c, columnas=4, titulo="Estado de la cuenca en la hora de más lluvia"):
    L.tarjeta(x, y, w, h, "fisico")
    cabecera(L, x, y, w, titulo, F, tipo="cálculo")
    ej = c.ej
    datos = [("caudal simulado", f"{num(ej['caudal'], 0)} m³/s"), ("cambio en 24 h", f"{num(ej['tendencia'], 0)} %"),
             ("lluvia previa (72 h)", f"{num(ej['previa'], 0)} mm"), ("humedad (10 días)", f"{num(ej['W'], 0)} mm")]
    filas = math.ceil(len(datos) / columnas)
    ancho_col = (w - 30) / columnas
    alto_fila = (h - F["t"] - 22) / filas
    for k, (rotulo, valor) in enumerate(datos):
        cx = x + 22 + (k % columnas) * ancho_col
        cy = y + F["t"] + 22 + (k // columnas) * alto_fila
        if k % columnas:
            L.linea(cx - 14, cy + 6, cx - 14, cy + alto_fila - 10, L.t["rejilla"], 1.2)
        L.texto(cx, cy + F["p"] + 4, rotulo, tam=F["p"], color=L.t["tinta2"])
        L.texto(cx, cy + F["p"] + F["t"] + 10, valor, tam=F["t"] + 1, peso=600)


def mini_pertenencia(L, x, y, w, h, var, xlim, valor, rotulo, texto_valor, F):
    L.tramos(x, y - 8, [(rotulo + " ", 400, L.t["tinta2"]), (texto_valor, 600, None)], tam=F["p"])
    e = Ejes(L, x, y, w, h, xlim)
    e.base()
    for nombre, termino in var.terms.items():
        e.curva(var.universe, termino.mf, L.t["difuso"], sw=1.5, extra='stroke-opacity="0.75"', sin_ceros=True)
    v = float(np.clip(valor, *xlim))
    L.linea(e.X(v), y - 2, e.X(v), y + h, L.t["tinta"], 1.6)
    for termino in var.terms.values():
        mu = float(np.interp(v, var.universe, termino.mf))
        if mu > 0.02:
            L.circulo(e.X(v), e.Y(mu), 3.6, fill=L.t["difuso"], stroke=L.t["tarjeta"], sw=1.5)


def salida_c(L, x, y, w, h, c, F, rotulo=True):
    """Conjuntos de salida de M1, agregado de la hora de más lluvia y su centroide."""
    vC = c.variables[4]
    ej = c.ej
    _, agregado, centro = inferencia(c.variables, ej["i_max"], ej["previa"], ej["caudal"], ej["tendencia"])
    assert abs(centro - ej["CM1"]) < 0.01, (centro, ej["CM1"])
    e = Ejes(L, x, y, w, h, (0, 1))
    e.area(vC.universe, agregado, L.t["difuso"], opacidad=0.28)
    e.base()
    for termino in vC.terms.values():
        e.curva(vC.universe, termino.mf, L.t["difuso"], sw=1.1, extra='stroke-opacity="0.45"', sin_ceros=True)
    e.curva(vC.universe, agregado, L.t["difuso"], sw=2.2, sin_ceros=True)
    e.marcas_x([0, 0.5, 1], tam=F["p"] - 1)
    L.linea(e.X(centro), y - 2, e.X(centro), y + h, L.t["tinta"], 2)
    if rotulo:
        L.tramos(e.X(centro), y - 10, [("C = ", 400, L.t["tinta2"]), (num(ej["CM1"], 2), 700, None)], tam=F["t"] - 1, ancla="middle")


def nodo_m1(L, x, y, w, h, F, c, apilado=False):
    L.tarjeta(x, y, w, h, "difuso")
    cabecera(L, x, y, w, "M1 · ¿Qué parte de la lluvia escurre?", F, sub="Mamdani: 81 reglas y centroide", tipo="difuso")
    ej = c.ej
    vl, vp, vq, vt, _ = c.variables
    entradas = [(vl, (0, 12), ej["i_max"], "lluvia", f"{num(ej['i_max'])} mm/h"),
                (vp, (0, 45), ej["previa"], "lluvia previa", f"{num(ej['previa'], 0)} mm"),
                (vq, (0, 60), ej["caudal"], "caudal", f"{num(ej['caudal'], 0)} m³/s"),
                (vt, (-25, 25), ej["tendencia"], "tendencia", f"{num(ej['tendencia'], 0)} %")]
    y0 = y + F["t"] + F["s"] + 30
    if apilado:
        ancho = (w - 66) / 2
        alto = 48
        for k, (var, xlim, valor, rotulo, tv) in enumerate(entradas):
            mini_pertenencia(L, x + 22 + (k % 2) * (ancho + 22), y0 + 30 + (k // 2) * (alto + 40), ancho, alto, var, xlim, valor, rotulo, tv, F)
        yf = y0 + 2 * (alto + 40) + 12
        L.flecha([(x + w / 2, yf - 8), (x + w / 2, yf + 20)])
        L.texto(x + w / 2 + 12, yf + 10, "81 reglas", tam=F["p"], color=L.t["tinta2"])
        salida_c(L, x + 60, yf + 54, w - 120, h - (yf + 54 - y) - 34, c, F)
        return
    ancho, alto = 142, 44
    for k, (var, xlim, valor, rotulo, tv) in enumerate(entradas):
        mini_pertenencia(L, x + 22 + (k % 2) * (ancho + 24), y0 + 22 + (k // 2) * (alto + 38), ancho, alto, var, xlim, valor, rotulo, tv, F)
    xa = x + 22 + 2 * ancho + 24 + 12
    ym = y0 + 22 + alto + 18
    L.flecha([(xa, ym), (xa + 44, ym)])
    L.texto(xa + 22, ym - 9, "81", tam=F["s"], peso=600, ancla="middle")
    L.texto(xa + 22, ym + F["p"] + 6, "reglas", tam=F["p"], color=L.t["tinta2"], ancla="middle")
    xs = xa + 62
    salida_c(L, xs, y0 + 34, x + w - 22 - xs, h - (y0 + 34 - y) - 34, c, F)


def grafica_compuerta(L, x, y, w, h, c, F, xmax=140):
    m, ej = c.m, c.ej
    e = Ejes(L, x, y, w, h, (0, xmax))
    e.marcas_y([0, 0.5, 1], tam=F["p"] - 1)
    e.base()
    e.marcas_x([0, 50, 100], tam=F["p"] - 1)
    ws = np.arange(0, xmax + 0.5, 0.5)
    bajo, no_bajo = L.t["terminos"][1], L.t["terminos"][2]
    for caudal, color in ((2.0, bajo), (20.0, no_bajo)):
        e.curva(ws, [m.grado_recarga(v, caudal) for v in ws], color, sw=2.6)
    L.circulo(e.X(ej["W"]), e.Y(ej["G"]), 5.5, fill=no_bajo, stroke=L.t["tarjeta"], sw=2)
    # rótulos pegados a su curva
    L.texto(e.X(37), e.Y(m.grado_recarga(37, 20)) - 14, "río no bajo", tam=F["p"], ancla="end", halo=L.t["tarjeta"])
    L.texto(e.X(86), e.Y(m.grado_recarga(86, 2)) + F["p"] + 6, "río bajo", tam=F["p"], halo=L.t["tarjeta"])
    L.tramos(e.X(ej["W"]) - 10, e.Y(ej["G"]) - 10, [("G = ", 400, L.t["tinta2"]), (num(ej["G"], 2), 700, None)], tam=F["t"] - 1, ancla="end")
    return e


def nodo_compuerta(L, x, y, w, h, F, c):
    L.tarjeta(x, y, w, h, "difuso")
    cabecera(L, x, y, w, "Compuerta de humedad", F, sub="¿Está la cuenca recargada?", tipo="difuso")
    y0 = y + F["t"] + F["s"] + 40
    alto = h - (y0 - y) - 2 * F["p"] - 24
    e = grafica_compuerta(L, x + 50, y0, w - 74, alto, c, F)
    L.texto(e.x + e.w / 2, y + h - 12, "humedad acumulada W (mm)", tam=F["p"], color=L.t["tinta2"], ancla="middle")


def nodo_efectivo(L, x, y, w, h, F, c, apilado=False):
    L.tarjeta(x, y, w, h, "fisico", relleno=L.t["tinte_fisico"])
    ej, m = c.ej, c.m
    factores = [("escala", num(m.escala_c, 3)), ("C", num(ej["CM1"], 2)), ("G", num(ej["G"], 2))]
    gris = L.t["tinta2"]
    if apilado:
        L.texto(x + 22, y + F["t"] + 11, "Coeficiente efectivo", tam=F["t"], peso=700)
        trozos = []
        for k, (nombre, valor) in enumerate(factores):
            trozos += [("  ×  " if k else "", 400, gris), (nombre + " ", 400, gris), (valor, 700, None)]
        L.tramos(x + 22, y + F["t"] + F["s"] + 28, trozos + [("  =  ", 400, gris), (num(ej["C"], 2), 700, None)], tam=F["s"] + 2)
        L.texto(x + 22, y + h - 14, f"El {num(100 * ej['C'], 0)} % de esa lluvia llega rápido al río", tam=F["s"], color=gris)
        L.insignia(x + w - 26, y + 22, 1)
        return
    base = y + h / 2 + 7
    L.texto(x + 22, base, "Coeficiente efectivo", tam=F["t"] - 1, peso=700)
    cursor = x + 22 + ancho_texto("Coeficiente efectivo", F["t"] - 1, 700) + 34
    for k, (nombre, valor) in enumerate(factores):
        if k:
            L.texto(cursor, base, "×", tam=F["t"], color=gris)
            cursor += 26
        cursor += L.tramos(cursor, base, [(nombre + " ", 400, gris), (valor, 700, None)], tam=F["t"] - 1) + 14
        if k == 0:
            L.insignia(cursor + 4, base - 7, 1, r=10, tam=13)
            cursor += 30
    L.texto(cursor, base, "=", tam=F["t"], color=gris)
    cursor += 24
    L.texto(cursor, base + 1, num(ej["C"], 2), tam=F["t"] + 7, peso=700)
    L.texto(x + w - 18, base, f"→ el {num(100 * ej['C'], 0)} % llega rápido", tam=F["s"], color=gris, ancla="end")


def deposito(L, x, y, w, h, nivel, curvo=False):
    """Dibujo de un embalse: paredes, agua y desagüe."""
    t = L.t
    if curvo:
        fondo = f"M{x},{y} L{x},{y + h * .55} Q{x},{y + h} {x + w * .5},{y + h} Q{x + w},{y + h} {x + w},{y + h * .55} L{x + w},{y}"
        ya = y + h * (1 - nivel)
        L.trazo(f"M{x},{ya} L{x},{y + h * .55} Q{x},{y + h} {x + w * .5},{y + h} Q{x + w},{y + h} {x + w},{y + h * .55} L{x + w},{ya} Z", fill=t["fisico"], extra='fill-opacity="0.35"')
        L.linea(x, ya, x + w, ya, t["fisico"], 2)
        L.trazo(fondo, stroke=t["tinta3"], sw=1.8)
    else:
        ya = y + h * (1 - nivel)
        L.rect(x, ya, w, y + h - ya, fill=t["fisico"], extra='fill-opacity="0.35"')
        L.linea(x, ya, x + w, ya, t["fisico"], 2)
        L.trazo(f"M{x},{y} L{x},{y + h} L{x + w},{y + h} L{x + w},{y}", stroke=t["tinta3"], sw=1.8)


def grafica_hidrograma(L, x, y, w, h, c, F, alto_lluvia=34):
    """Lluvia (arriba) y caudal simulado (abajo) del ejemplo, en dos paneles con el mismo eje de horas."""
    ej = c.ej
    q, lluvia = ej["q"], ej["lluvia"]
    n = len(q)
    L.texto(x, y + F["p"] - 2, "lluvia (mm/h)", tam=F["p"], color=L.t["tinta2"])
    yl = y + F["p"] + 4
    e_l = Ejes(L, x, yl, w, alto_lluvia, (0, n), (0, max(lluvia) * 1.05))
    paso = w / n
    for k, v in enumerate(lluvia):
        if v > 0:
            L.rect(x + k * paso + .6, e_l.Y(v), paso - 1.2, yl + alto_lluvia - e_l.Y(v), fill=L.t["tinta3"], r=1.2)
    e_l.base()
    L.texto(x + w, y + F["p"] - 2, f"máximo {num(ej['i_max'])}", tam=F["p"], color=L.t["tinta2"], ancla="end")
    yq = yl + alto_lluvia + F["p"] + 14
    L.texto(x, yq - 6, "caudal en Parada (m³/s)", tam=F["p"], color=L.t["tinta2"])
    alto = y + h - yq - F["p"] - 8
    e = Ejes(L, x, yq, w, alto, (0, n), (0, 52))
    for nivel, rotulo in zip(c.m.alerta_cfg["niveles"][:2], ("nivel I · 27", "nivel II · 42")):
        L.linea(x, e.Y(nivel["caudal"]), x + w, e.Y(nivel["caudal"]), L.t["eje"], 1.4)
        L.texto(x + w, e.Y(nivel["caudal"]) - 5, rotulo, tam=F["p"] - 1, color=L.t["tinta2"], ancla="end")
    e.area(np.arange(n), q, L.t["fisico"], opacidad=0.16)
    e.curva(np.arange(n), q, L.t["fisico"], sw=2.8)
    e.base()
    e.marcas_x([0, 12, 24, 36, 48], tam=F["p"] - 1, textos=["0 h", "12", "24", "36", "48 h"])
    k = int(np.argmax(q))
    L.circulo(e.X(k), e.Y(q[k]), 5, fill=L.t["fisico"], stroke=L.t["tarjeta"], sw=2)
    rotulo = [("pico ", 400, L.t["tinta2"]), (num(ej["pico"], 1), 700, None)]
    encima = [e.Y(n_["caudal"]) for n_ in c.m.alerta_cfg["niveles"][:2] if n_["caudal"] > q[k]]
    if encima and e.Y(q[k]) - max(encima) < F["s"] + 12:        # la línea del nivel cruzaría el texto: se rotula por encima de ella
        L.tramos(e.X(k), max(encima) - 6, rotulo, tam=F["s"], ancla="middle")
    else:
        L.tramos(e.X(k) + 8, e.Y(q[k]) - 9, rotulo, tam=F["s"])


def zonas(L, x, y, w, h, F, c, horizontal=False):
    nombres = (("Cabecera", c.m.retardos[0]), ("Tramo medio", c.m.retardos[1]), ("Final", c.m.retardos[2]))
    for k, (nombre, lag) in enumerate(nombres):
        bx, by, bw, bh = (x + k * (w + 10), y, w, h) if horizontal else (x, y + k * (h + 10), w, h)
        L.rect(bx, by, bw, bh, fill=L.t["tinte_fisico"], r=8)
        L.texto(bx + 12, by + F["p"] + 6, nombre, tam=F["p"], peso=600)
        L.texto(bx + 12, by + 2 * F["p"] + 11, f"llega en {lag} h", tam=F["p"], color=L.t["tinta2"])


def caminos(L, x, y, F, c, w=180):
    """Los dos caminos del agua con sus depósitos. Devuelve la altura media de cada uno."""
    gris = L.t["tinta2"]
    L.texto(x, y + F["p"], "Camino rápido", tam=F["s"], peso=600)
    deposito(L, x, y + F["p"] + 14, 38, 36, 0.7)
    L.flecha([(x + 42, y + F["p"] + 40), (x + 66, y + F["p"] + 40)])
    deposito(L, x + 70, y + F["p"] + 14, 38, 36, 0.5)
    L.texto(x + 118, y + F["p"] + 28, "2 en serie", tam=F["p"], color=gris)
    L.texto(x + 118, y + F["p"] + 28 + F["p"] + 5, f"K = {num(c.m.k_rapido, 1)} h", tam=F["p"], color=gris)
    L.insignia(x + ancho_texto("Camino rápido", F["s"], 600) + 18, y + F["p"] - 6, 1, r=10, tam=13)
    y2 = y + F["p"] + 82
    L.texto(x, y2 + F["p"], "Camino lento", tam=F["s"], peso=600)
    deposito(L, x, y2 + F["p"] + 14, 108, 40, 0.55, curvo=True)
    L.texto(x + 118, y2 + F["p"] + 28, "lo infiltrado", tam=F["p"], color=gris)
    L.texto(x + 118, y2 + F["p"] + 28 + F["p"] + 5, "no lineal", tam=F["p"], color=gris)
    L.insignia(x + ancho_texto("Camino lento", F["s"], 600) + 18, y2 + F["p"] - 6, 2, r=10, tam=13)
    return y + F["p"] + 32, y2 + F["p"] + 34


def nodo_hidrologia(L, x, y, w, h, F, c, apilado=False):
    L.tarjeta(x, y, w, h, "fisico")
    cabecera(L, x, y, w, "Cálculo hidrológico, hora a hora", F, sub=f"{num(c.m.area, 0)} km² en tres zonas; dos caminos para el agua", tipo="cálculo físico")
    y0 = y + F["t"] + F["s"] + 38
    if apilado:
        ancho = (w - 64) / 3
        zonas(L, x + 22, y0, ancho, 2 * F["p"] + 22, F, c, horizontal=True)
        L.flecha([(x + w / 2, y0 + 2 * F["p"] + 24), (x + w / 2, y0 + 2 * F["p"] + 50)])
        yc = y0 + 2 * F["p"] + 60
        caminos(L, x + (w - 240) / 2, yc, F, c)
        yg = yc + 178
        L.flecha([(x + w / 2, yg - 14), (x + w / 2, yg + 6)])
        grafica_hidrograma(L, x + 22, yg + 14, w - 44, h - (yg + 14 - y) - 6, c, F, alto_lluvia=40)
        return
    zonas(L, x + 22, y0 + 6, 126, 2 * F["p"] + 22, F, c)
    xc = x + 192
    ym1, ym2 = caminos(L, xc, y0 + 4, F, c)
    alto_z = 2 * F["p"] + 22
    xr = x + 170
    for k in range(3):
        L.linea(x + 148, y0 + 6 + k * (alto_z + 10) + alto_z / 2, xr, y0 + 6 + k * (alto_z + 10) + alto_z / 2, L.t["conector"], 1.8)
    L.linea(xr, y0 + 6 + alto_z / 2, xr, y0 + 6 + 2 * (alto_z + 10) + alto_z / 2, L.t["conector"], 1.8)
    L.flecha([(xr, ym1), (xc - 6, ym1)])
    L.flecha([(xr, ym2), (xc - 6, ym2)])
    xs = xc + 232
    yc = (ym1 + ym2) / 2
    L.flecha([(xc + 196, ym1), (xs, ym1), (xs, yc - 14)])
    L.flecha([(xc + 196, ym2), (xs, ym2), (xs, yc + 14)])
    L.circulo(xs, yc, 12, fill=L.t["tarjeta"], stroke=L.t["conector"], sw=1.8)
    L.linea(xs - 6, yc, xs + 6, yc, L.t["tinta"], 2)
    L.linea(xs, yc - 6, xs, yc + 6, L.t["tinta"], 2)
    xg = xs + 34
    L.flecha([(xs + 12, yc), (xg - 6, yc)])
    grafica_hidrograma(L, xg, y + F["t"] + 24 + F["s"], x + w - 20 - xg, h - (F["t"] + 24 + F["s"]) - 8, c, F)


def grafica_m3(L, x, y, w, h, c, F, rmax=1.7, rotulos=True):
    e = Ejes(L, x, y, w, h, (0, rmax))
    rs = np.linspace(0, rmax, 400)
    e.marcas_y([0, 0.5, 1], tam=F["p"] - 1, textos=["0 %", "50 %", "100 %"])
    e.base()
    e.marcas_x([0, 0.5, 1, 1.5], tam=F["p"] - 1)
    ps = [c.alerta.grado(r) for r in rs]
    e.area(rs, ps, L.t["difuso"], opacidad=0.14)
    e.curva(rs, ps, L.t["difuso"], sw=2.6)
    if rotulos:
        for r, nombre in ((0.3, "lejos"), (0.85, "cerca"), (1.42, "superado")):
            L.texto(e.X(r), y - 7, nombre, tam=F["p"], color=L.t["tinta2"], ancla="middle")
    for k, nivel in enumerate(c.ej["niveles"]):
        r, g = nivel["r_corto"], nivel["grado_corto"]
        L.circulo(e.X(min(r, rmax)), e.Y(g), 5.5, fill=L.t["difuso"], stroke=L.t["tarjeta"], sw=2)
        dx, dy, ancla = ((0, F["s"] + 8, "middle"), (-9, -8, "end"), (0, -11, "middle"))[k]
        L.texto(e.X(min(r, rmax)) + dx, e.Y(g) + dy, ("I", "II", "III")[k], tam=F["s"], peso=700, ancla=ancla, halo=L.t["tarjeta"])
    return e


def reglas_m3(L, x, y, F, c, paso=26):
    cons = c.m.alerta_cfg["consecuentes_corto"]
    for k, (si, termino) in enumerate((("si queda lejos", "lejos"), ("si queda cerca", "cerca"), ("si lo supera", "superado"))):
        L.tramos(x, y + k * paso, [(si + "  → ", 400, L.t["tinta2"]), (pct(cons[termino]), 700, None)], tam=F["s"])


def nodo_m3(L, x, y, w, h, F, c, apilado=False):
    L.tarjeta(x, y, w, h, "difuso")
    cabecera(L, x, y, w, "M3 · ¿Cruzará un nivel de referencia?", F, sub="pico previsto ÷ nivel → probabilidad", tipo="difuso")
    L.insignia(x + w - 4, y + 4, 3)
    y0 = y + F["t"] + F["s"] + F["p"] + 38
    if apilado:
        e = grafica_m3(L, x + 66, y0, w - 90, h - (y0 - y) - 150, c, F)
        L.texto(e.x + e.w / 2, e.y + e.h + 2 * F["p"] + 8, "pico previsto ÷ nivel", tam=F["p"], color=L.t["tinta2"], ancla="middle")
        reglas_m3(L, x + 22, e.y + e.h + 2 * F["p"] + 40, F, c, paso=F["s"] + 8)
        return
    e = grafica_m3(L, x + 66, y0, 262, h - (y0 - y) - 2 * F["p"] - 20, c, F)
    L.texto(e.x + e.w / 2, y + h - 10, "pico previsto ÷ nivel", tam=F["p"], color=L.t["tinta2"], ancla="middle")
    reglas_m3(L, x + 354, y0 + 18, F, c, paso=30)
    L.texto(x + 354, y0 + 18 + 3 * 30 + 6, "defuzzificación", tam=F["p"], color=L.t["tinta2"])
    L.texto(x + 354, y0 + 18 + 3 * 30 + 6 + F["p"] + 5, "por altura", tam=F["p"], color=L.t["tinta2"])


def nodo_salida(L, x, y, w, h, F, c):
    L.tarjeta(x, y, w, h, "datos")
    cabecera(L, x, y, w, "Seguimiento", F, sub="niveles propios, no oficiales", tipo="salida")
    y0 = y + F["t"] + F["s"] + 40
    paso = F["s"] + 20
    color = {"probable": L.t["serio"], "posible": L.t["aviso"], "improbable": "none"}
    for k, nivel in enumerate(c.ej["niveles"]):
        base = y0 + 12 + k * paso
        L.texto(x + 22, base, ("I", "II", "III")[k], tam=F["s"], peso=700)
        L.texto(x + 54, base, f"{num(nivel['caudal'])} m³/s", tam=F["s"], color=L.t["tinta2"])
        L.texto(x + w - 140, base, pct(nivel["grado_corto"]), tam=F["s"] + 2, peso=700, ancla="end")
        L.circulo(x + w - 126, base - F["s"] * 0.33, 5.5, fill=color[nivel["cat"]], stroke=L.t["tinta3"] if nivel["cat"] == "improbable" else "none", sw=1.6)
        L.texto(x + w - 114, base, nivel["cat"], tam=F["s"])
        if k < 2:
            L.linea(x + 22, base + paso / 2 - 4, x + w - 18, base + paso / 2 - 4, L.t["rejilla"], 1)
    oficiales = " · ".join(num(v) for v, _ in UMBRALES.values())
    L.linea(x + 22, y + h - 2 * F["p"] - 24, x + w - 18, y + h - 2 * F["p"] - 24, L.t["borde"], 1.2)
    L.texto(x + 22, y + h - F["p"] - 16, "Umbrales oficiales de la CHMS (aparte):", tam=F["p"], color=L.t["tinta2"])
    L.texto(x + 22, y + h - 12, f"{oficiales} m³/s", tam=F["p"], peso=600)


PASOS_CALIBRACION = (
    ("8 parámetros por", "evolución diferencial", "sobre 448 episodios:", "escala, K, compuerta…"),
    ("Ley de recesión:", "ajuste directo a", "237 recesiones", "sin lluvia"),
    ("Salida de M3:", "mínimos cuadrados", "con 1.023 días de", "previsiones reales"),
)


def nodo_calibracion(L, x, y, w, h, F, apilado=False):
    L.tarjeta(x, y, w, h, "calib", discontinua=True)
    L.texto(x + 22, y + F["t"] + 11, "Antes: calibración con los datos de 2016-2026", tam=F["t"], peso=700)
    y0 = y + F["t"] + 28
    gris = L.t["tinta2"]
    if apilado:
        for k, lineas in enumerate(PASOS_CALIBRACION):
            yk = y0 + 14 + k * (2 * F["s"] + 22)
            L.insignia(x + 34, yk + 2, k + 1, r=12, tam=15)
            L.texto(x + 56, yk + 8, " ".join(lineas[:2]), tam=F["s"], peso=600)
            L.texto(x + 56, yk + 8 + F["s"] + 7, " ".join(lineas[2:]), tam=F["s"], color=gris)
        yv = y0 + 14 + 3 * (2 * F["s"] + 22) + 4
        L.linea(x + 22, yv - 12, x + w - 18, yv - 12, L.t["borde"], 1.2)
        for k, (texto, peso, color) in enumerate((("Prueba con 2023-2026: NSE 0,89", 700, None),
                                                  ("Además: años alternos, ablación y backtest.", 400, gris),
                                                  ("Los conjuntos difusos no se optimizan:", 400, gris),
                                                  ("salen de los datos y del criterio hidrológico.", 400, gris))):
            L.texto(x + 22, yv + 12 + k * (F["s"] + 8), texto, tam=F["s"], peso=peso, color=color)
        return
    ancho = (w - 40) / 4
    for k, lineas in enumerate(PASOS_CALIBRACION):
        xk = x + 22 + k * ancho
        L.insignia(xk + 11, y0 + 18, k + 1, r=11, tam=14)
        for j, texto in enumerate(lineas):
            L.texto(xk + 32, y0 + 23 + j * (F["p"] + 5), texto, tam=F["p"], peso=600 if j < 2 else 400, color=None if j < 2 else gris)
    xv = x + 22 + 3 * ancho
    L.linea(xv - 14, y0 + 6, xv - 14, y + h - 14, L.t["borde"], 1.2)
    for j, (texto, peso, color) in enumerate((("Prueba 2023-2026", 600, None), ("NSE 0,89; además,", 400, gris),
                                              ("años alternos, ablación", 400, gris), ("y backtest", 400, gris))):
        L.texto(xv, y0 + 23 + j * (F["p"] + 5), texto, tam=F["p"], peso=peso, color=color)


def leyenda(L, x, y, F, filas):
    """filas: lista de listas de (rol, texto). rol 'insignia' dibuja el número de calibración."""
    for i, fila in enumerate(filas):
        cx = x
        yy = y + i * (F["p"] + 14)
        for rol, texto in fila:
            if rol == "insignia":
                L.insignia(cx + 8, yy - 5, 1, r=9, tam=12)
            else:
                L.rect(cx + 1, yy - 12, 14, 14, fill=L.t[rol], r=3.5)
            L.texto(cx + 23, yy, texto, tam=F["p"])
            cx += 23 + ancho_texto(texto, F["p"]) + 26


def lazo(L, x_caja, x_canal, y_desde, y_hasta, F, texto, y_texto):
    """Realimentación: el caudal simulado vuelve a las entradas de M1. Sale de la hidrología y sube por el margen derecho."""
    color = L.t["fisico"]
    L.flecha([(x_caja, y_desde), (x_canal, y_desde), (x_canal, y_hasta), (x_caja, y_hasta)], color=color, sw=2.4, extra='stroke-dasharray="7 5"')
    xt = x_canal + F["p"] + 3
    L.texto(xt, y_texto, texto, tam=F["p"], peso=600, color=color, ancla="middle", extra=f'transform="rotate(-90 {xt:.1f} {y_texto:.1f})"')


# ------------------------------------------------------------------ ESQUEMA COMPLETO
def arquitectura(c, tema="claro", titulo=True):
    """Esquema ancho (documento y README de escritorio)."""
    F = dict(t=20, s=16, p=14.5)
    W = 1000
    cab = 112 if titulo else 4
    alto = cab + 1430
    L = Lienzo(W, alto, tema)
    if titulo:
        L.texto(24, 44, "De la lluvia prevista a la probabilidad de crecida", tam=29, peso=700)
        L.texto(24, 76, "Río Lor en Parada. El esquema sigue un ejemplo calculado por el propio modelo, de arriba abajo.", tam=17, color=L.t["tinta2"])
    leyenda(L, 24, cab + 22, F, [[("datos", "Datos y salidas"), ("difuso", "Lógica difusa"), ("fisico", "Cálculo físico"), ("calib", "Calibración"),
                                  ("insignia", "valor fijado en ese paso de la calibración")]])
    X0, X1 = 82, 950
    y = cab + 40
    nodo_prevista(L, 24, y, 458, 100, F, c)
    nodo_observados(L, 500, y, X1 - 500, 100, F, c)
    y_prev_fin = y + 100
    y = y_prev_fin + 28
    L.flecha([(740, y_prev_fin), (740, y)])
    nodo_estado(L, X0, y, X1 - X0, 102, F, c)
    y_estado_medio = y + 62
    y_estado_fin = y + 102
    y = y_estado_fin + 32
    xm1, xg = X0, 668
    L.flecha([(372, y_estado_fin), (372, y)])
    L.flecha([(766, y_estado_fin), (766, y)])
    L.texto(384, y_estado_fin + 21, "caudal, tendencia y lluvia previa", tam=F["p"], color=L.t["tinta2"])
    L.texto(778, y_estado_fin + 21, "humedad y caudal inicial", tam=F["p"], color=L.t["tinta2"])
    nodo_m1(L, xm1, y, 570, 250, F, c)
    nodo_compuerta(L, xg, y, X1 - xg, 250, F, c)
    L.insignia(X1 - 4, y + 4, 1)
    y_m1_medio = y + 144
    y_m1_fin = y + 250
    y = y_m1_fin + 30
    L.flecha([(372, y_m1_fin), (372, y)])
    L.flecha([(766, y_m1_fin), (766, y)])
    L.texto(384, y_m1_fin + 20, "C", tam=F["s"], peso=700)
    L.texto(778, y_m1_fin + 20, "G", tam=F["s"], peso=700)
    nodo_efectivo(L, X0, y, X1 - X0, 56, F, c)
    y_ef_fin = y + 56
    y = y_ef_fin + 30
    L.flecha([(516, y_ef_fin), (516, y)])
    L.texto(528, y_ef_fin + 20, "reparte la lluvia de cada hora", tam=F["p"], color=L.t["tinta2"])
    nodo_hidrologia(L, X0, y, X1 - X0, 270, F, c)
    y_hid_medio = y + 146
    y_hid_fin = y + 270
    # la lluvia prevista entra en M1 (intensidad) y en el cálculo físico (volumen)
    L.flecha([(40, y_prev_fin), (40, y_m1_medio), (X0, y_m1_medio)])
    L.flecha([(40, y_m1_medio), (40, y_hid_medio), (X0, y_hid_medio)])
    L.circulo(40, y_m1_medio, 4, fill=L.t["conector"])
    for yy in (y_m1_medio, y_hid_medio):
        L.texto(45, yy - 8, "lluvia", tam=F["p"] - 1.5, color=L.t["tinta2"])
    y = y_hid_fin + 32
    L.flecha([(352, y_hid_fin), (352, y)])
    L.tramos(364, y_hid_fin + 21, [("pico previsto: ", 400, L.t["tinta2"]), (f"{num(c.ej['pico'], 1)} m³/s", 600, None)], tam=F["p"])
    nodo_m3(L, X0, y, 544, 240, F, c)
    nodo_salida(L, 648, y, X1 - 648, 240, F, c)
    L.flecha([(X0 + 544, y + 120), (648, y + 120)])
    lazo(L, X1, 976, y_hid_medio, y_estado_medio, F, "el caudal simulado vuelve a M1 cada hora", (y_estado_medio + y_hid_medio) / 2)
    y = y + 240 + 20
    nodo_calibracion(L, 24, y, X1 - 24, 146, F)
    L.alto = int(y + 146 + 10)
    return L


def arquitectura_movil(c, tema="claro"):
    """Esquema en una columna, con el texto grande, para pantallas estrechas."""
    F = dict(t=23, s=19, p=17)
    W = 600
    L = Lienzo(W, 100, tema)
    X, w = 20, 536
    L.texto(X, 46, "De la lluvia prevista a la", tam=33, peso=700)
    L.texto(X, 84, "probabilidad de crecida", tam=33, peso=700)
    L.texto(X, 118, "Río Lor en Parada, con un ejemplo calculado.", tam=19, color=L.t["tinta2"])
    leyenda(L, X, 158, F, [[("datos", "Datos y salidas"), ("difuso", "Lógica difusa"), ("fisico", "Cálculo físico")],
                           [("calib", "Calibración"), ("insignia", "valor fijado al calibrar")]])

    def bajar(y_fin, etiqueta=None):
        L.flecha([(X + w / 2, y_fin), (X + w / 2, y_fin + 38)])
        if etiqueta:
            L.texto(X + w / 2 + 14, y_fin + 25, etiqueta, tam=F["p"], color=L.t["tinta2"])
        return y_fin + 38

    y = 214
    nodo_prevista(L, X, y, w, 124, F, c, hie_w=150)
    nodo_observados(L, X, y + 138, w, 124, F, c)
    y = bajar(y + 138 + 124)
    nodo_estado(L, X, y, w, 206, F, c, columnas=2, titulo="Estado en la hora de más lluvia")
    y_estado_medio = y + 110
    y = bajar(y + 206, "y la lluvia de esa hora")
    nodo_m1(L, X, y, w, 524, F, c, apilado=True)
    y += 524 + 16
    nodo_compuerta(L, X, y, w, 300, F, c)
    L.insignia(X + w - 4, y + 4, 1)
    y = bajar(y + 300, "C de M1 y G de la compuerta")
    nodo_efectivo(L, X, y, w, 136, F, c, apilado=True)
    y = bajar(y + 136, "reparte la lluvia de cada hora")
    nodo_hidrologia(L, X, y, w, 684, F, c, apilado=True)
    y_hid = y + 560
    lazo(L, X + w, 576, y_hid, y_estado_medio, F, "el caudal simulado vuelve a M1 cada hora", (y_estado_medio + y_hid) / 2)
    y = bajar(y + 684, f"pico previsto: {num(c.ej['pico'], 1)} m³/s")
    nodo_m3(L, X, y, w, 476, F, c, apilado=True)
    y = bajar(y + 476)
    nodo_salida(L, X, y, w, 272, F, c)
    y += 272 + 22
    nodo_calibracion(L, X, y, w, 372, F, apilado=True)
    L.alto = int(y + 372 + 18)
    return L

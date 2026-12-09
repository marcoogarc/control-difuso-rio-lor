"""
Informe HTML de una ejecución del predictor (selectores.py) - Río Lor en Parada.

Una página autónoma (funciona sin conexión) con: resumen en tarjetas, estado de la cuenca, previsión de
lluvia por día y estación, hidrograma, coeficiente C y funciones de pertenencia con los valores de entrada
marcados. Las gráficas son de Plotly: interactivas (cursor con valores, zoom, desplazamiento) y con la
escala ajustada a los datos; los umbrales de aviso solo se dibujan si el caudal se acerca a ellos.
Se guarda en resultados/informes/ y se abre en el navegador. Modo claro u oscuro según el sistema.

Paleta: la misma de la aplicación (web/estilo.css), validada en claro y oscuro: series azul, naranja y aqua,
una rampa azul para los niveles ordenados de C y los colores de estado reservados para los avisos.
"""
import html
import json
import os
import webbrowser
from datetime import datetime

import numpy as np
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs
from plotly.subplots import make_subplots

AQUI = os.path.dirname(os.path.abspath(__file__))
CARPETA = os.path.join(AQUI, "resultados", "informes")

# Paleta (light; el JS de la página la cambia a los pasos oscuros con el tema oscuro)
SERIE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
SERIE_OSCURO = ["#3987e5", "#d95926", "#199e70", "#c98500"]
LLUVIA = "#86b6ef"                   # azul secuencial, paso 250
RAMPA = ["#86b6ef", "#3987e5", "#1c5cab", "#104281"]     # niveles ordenados de C (en oscuro la cambia el JS de la página)
ESTADO = {"Amarillo": "#fab219", "Naranja": "#ec835a", "Rojo": "#d03b3b"}
TINTA_2 = "#52514e"                  # texto secundario (se cambia con el tema)
DIAS_SEMANA = ("lun", "mar", "mié", "jue", "vie", "sáb", "dom")
NOMBRES = {"debil": "débil", "humeda": "húmeda", "muy_alto": "muy alto"}


def _f(x, d=1):
    """Número con coma decimal."""
    return f"{x:.{d}f}".replace(".", ",")


# ------------------------------------------------------------------ ESCALA
def escala_caudal(q, umbrales):
    """Rango del eje de caudal ajustado a la curva y umbrales que merece la pena dibujar
    (los que el pico alcanza o tiene a menos de la mitad). Devuelve (ymax, visibles, siguiente)."""
    pico = float(np.max(q))
    visibles = {n: v for n, (v, _) in umbrales.items() if pico >= 0.5 * v}
    siguiente = next(((n, v) for n, (v, _) in umbrales.items() if pico < v), None)
    tope = max([pico] + list(visibles.values()))
    margen = max(0.15 * tope, 0.5)                  # caudales muy bajos: medio m³/s de aire como mínimo
    return tope + margen, visibles, siguiente


# ------------------------------------------------------------------ GRÁFICAS
def _base(fig, alto):
    fig.update_layout(
        height=alto, margin=dict(l=60, r=24, t=36, b=44), hovermode="x unified",
        font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif", size=13),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0), bargap=0.15,
    )
    fig.update_xaxes(showgrid=False, ticks="outside")
    fig.update_yaxes(gridwidth=1, zeroline=False, rangemode="tozero")
    return fig


def fig_hidrograma(r, umbrales):
    """Lluvia (arriba), caudal (centro) y coeficiente C (abajo) con el eje de tiempo compartido."""
    lluvia, q, c = r["lluvia"], r["q"], r["coefs"]
    x = r["tiempo"]
    hay_lluvia = lluvia.sum() > 0
    niveles = [e for e in (r.get("m3") or {}).get("niveles", []) if q.max() >= 0.5 * e["caudal"] or e["ya_superado"]]
    titulo_q = "Caudal en Parada (m³/s)" + (" · el seguimiento es propio, no oficial" if niveles else "")
    if hay_lluvia:
        filas, fq = 3, 2
        fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.22, 0.58, 0.20],
                            subplot_titles=["Lluvia sobre la cuenca (mm/h)", titulo_q, "Coeficiente de escorrentía C"])
        fig.add_bar(x=x, y=lluvia, name="Lluvia", marker_color=LLUVIA, marker_line_width=0,
                    hovertemplate="%{y:.1f} mm/h", row=1, col=1)
        fig.update_yaxes(range=[0, lluvia.max() * 1.15], row=1, col=1)
    else:
        filas, fq = 1, 1
        fig = make_subplots(rows=1, cols=1, subplot_titles=[titulo_q + " · sin lluvia en el escenario"])
    fig.add_scatter(x=x, y=q, name="Caudal simulado", mode="lines", line=dict(color=SERIE[0], width=2),
                    fill="tozeroy", fillcolor="rgba(42,120,214,0.10)", hovertemplate="%{y:.2f} m³/s", row=fq, col=1)
    ymax, visibles, siguiente = escala_caudal(q, umbrales)
    rotulos = []                                             # (caudal, texto) de las líneas de referencia
    for n, v in visibles.items():
        fig.add_hline(y=v, line=dict(color=ESTADO[n], width=1.5, dash="dash"), row=fq, col=1)
        rotulos.append((v, f"⚠ {n} · {v}"))
    for e in niveles:                                        # niveles de seguimiento (no oficiales), solo si el pico se acerca
        fig.add_hline(y=e["caudal"], line=dict(color="#7a8798", width=1.2, dash="dot"), row=fq, col=1)
        rotulos.append((e["caudal"], f"{e['nombre']} · {_f(e['caudal'], 0)}"))
        ymax = max(ymax, e["caudal"] * 1.12)
    i = int(np.argmax(q))
    if q[i] > q[0] * 1.05 + 0.05:
        fig.add_annotation(x=x[i], y=q[i], text=f"pico {_f(q[i])} m³/s", showarrow=True, arrowhead=0,
                           ax=30, ay=-28, bgcolor="#fcfcfb", font=dict(size=12, color=TINTA_2), row=fq, col=1)
    for emitida, serie_prev in r.get("anteriores", []):                 # previsiones emitidas antes, para compararlas con lo ocurrido
        fig.add_scatter(x=list(serie_prev.index.to_pydatetime()), y=serie_prev.values, name=f"Previsión del {emitida:%d/%m %H:%M}", mode="lines",
                        line=dict(color=SERIE[1], width=1.4, dash="dot"), opacity=0.7, hovertemplate="%{y:.2f} m³/s", row=fq, col=1)
        ymax = max(ymax, float(np.nanmax(serie_prev.values)) * 1.1)
    obs, ahora = r.get("obs"), r.get("ahora")
    if obs is not None and len(obs) and ahora is not None:
        # tramo observado (SAIH) a la izquierda de «ahora» y previsión a la derecha
        xo = list(obs.index.to_pydatetime())
        fig.add_scatter(x=xo, y=obs.q.values, name="Observado (SAIH)", mode="lines", line=dict(color=TINTA_2, width=2.6),
                        hovertemplate="%{y:.2f} m³/s", row=fq, col=1)
        ymax = max(ymax, float(np.nanmax(obs.q.values)) * 1.15)
        if hay_lluvia and "p" in obs:
            fig.add_bar(x=xo, y=obs.p.fillna(0).values, name="Lluvia observada", marker_color="#4a78b0", marker_line_width=0,
                        hovertemplate="%{y:.1f} mm/h", row=1, col=1)
            fig.update_yaxes(range=[0, max(lluvia.max(), float(obs.p.max())) * 1.15], row=1, col=1)
        for fila in range(1, filas + 1):
            fig.add_vline(x=ahora, line=dict(color=TINTA_2, width=1.5, dash="dot"), row=fila, col=1)
        fig.add_annotation(x=ahora, y=ymax * 0.96, text="observado ◀", showarrow=False, xanchor="right", xshift=-4,
                           font=dict(size=12, color=TINTA_2), row=fq, col=1)
        fig.add_annotation(x=ahora, y=ymax * 0.96, text="▶ previsión", showarrow=False, xanchor="left", xshift=4,
                           font=dict(size=12, color=TINTA_2), row=fq, col=1)
    fig.update_yaxes(range=[0, ymax], row=fq, col=1)
    if hay_lluvia:
        fig.add_scatter(x=x, y=c, name="C", mode="lines", line=dict(color=SERIE[1], width=2, shape="hv"),
                        hovertemplate="C = %{y:.2f}", row=3, col=1)
        fig.update_yaxes(range=[0, max(0.1, c.max() * 1.2)], row=3, col=1)
    fig.update_layout(showlegend=False)
    if not isinstance(x[0], (int, np.integer)):
        fig.update_xaxes(tickformat="%d/%m\n%H:%M", hoverformat="%d/%m %H:%M")
    else:
        fig.update_xaxes(title_text="horas desde el inicio", row=filas, col=1)
    nota = None
    if siguiente and siguiente[0] not in visibles:
        nota = f"El pico queda en el {_f(100 * q.max() / siguiente[1], 0)} % del umbral {siguiente[0].lower()} ({siguiente[1]} m³/s), que no se dibuja para no aplastar la curva."
    alto = 560 if hay_lluvia else 380
    fig = _base(fig, alto)
    if rotulos:
        alto_q = (alto - 80) * (0.58 * 0.88 if hay_lluvia else 1)          # píxeles del panel de caudal
        _rotulos_margen(fig, rotulos, ymax, alto_q, "2" if hay_lluvia else "")
    return fig, nota


def _rotulos_margen(fig, rotulos, ymax, alto_px, eje):
    """Rótulos de las líneas de referencia en el margen derecho, separados para que no se pisen entre sí ni con la curva."""
    previo = None
    for valor, texto in sorted(rotulos):
        natural = valor / ymax * alto_px
        y = natural if previo is None else max(natural, previo + 14)
        previo = y
        fig.add_annotation(xref=f"x{eje} domain", yref=f"y{eje}", x=1, y=valor, xanchor="left", yanchor="middle", xshift=6,
                           yshift=y - natural, text=texto, showarrow=False, font=dict(size=11, color=TINTA_2))
    fig.update_layout(margin_r=136)


def fig_prevision(tabla, estaciones):
    fig = go.Figure()
    etiquetas = [f"{DIAS_SEMANA[d.weekday()]} {d:%d/%m}" + ("" if tabla.loc[d, "completo"] else "*") for d in tabla.index]
    for k, e in enumerate(estaciones):
        fig.add_bar(x=etiquetas, y=tabla[e.nombre], name=f"{e.codigo} {e.nombre}", marker_color=SERIE[k],
                    marker_line_width=0, hovertemplate="%{y:.1f} mm")
    fig.add_scatter(x=etiquetas, y=tabla["cuenca"], name="Media de la cuenca", mode="markers",
                    marker=dict(symbol="line-ew-open", size=26, color=TINTA_2, line=dict(width=3, color=TINTA_2)),
                    hovertemplate="%{y:.1f} mm")
    fig.update_layout(barmode="group", yaxis_title="mm")
    fig.update_yaxes(range=[0, max(1, float(tabla[[e.nombre for e in estaciones]].values.max()) * 1.15)])
    return _base(fig, 340)


def fig_pertenencia(variables, marcas):
    """Conjuntos de cada variable de M1, con el nombre sobre cada curva y el valor actual marcado."""
    unidades = ["mm/h", "mm ponderados (72 h)", "m³/s", "% de cambio en 24 h", "coeficiente de escorrentía"]
    titulos = {"lluvia": "Intensidad de lluvia", "previa": "Lluvia previa", "caudal": "Caudal previo",
               "tendencia": "Tendencia del caudal", "C": "Salida: C"}
    fig = make_subplots(rows=2, cols=3, subplot_titles=[titulos[v.label] for v in variables],
                        horizontal_spacing=0.07, vertical_spacing=0.2)
    # vista inicial de cada universo (doble clic muestra el universo completo); se amplía si el valor actual queda fuera
    vista = {"lluvia": (0, 15), "previa": (0, 60), "caudal": (0, 60), "tendencia": (-40, 60), "C": (0, 1)}
    for idx, (var, u) in enumerate(zip(variables, unidades)):
        fila, col = idx // 3 + 1, idx % 3 + 1
        uni = var.universe
        lo, hi = vista[var.label]
        m = marcas.get(var.label)
        if m is not None:
            lo, hi = min(lo, m - 0.1 * (hi - lo)), max(hi, m + 0.15 * (hi - lo))
            lo, hi = max(lo, uni[0]), min(hi, uni[-1])
        salida = var.label == "C"
        colores = RAMPA if salida else [SERIE[0], SERIE[2], SERIE[1]]        # los mismos que en la aplicación
        libre = [lo, lo]                                                      # hasta dónde llega cada una de las dos filas de rótulos
        for k, (nombre, term) in enumerate(var.terms.items()):
            mf = term.mf
            texto = NOMBRES.get(nombre, nombre)
            dibujo = np.where((mf > 0) | (np.roll(mf, 1) > 0) | (np.roll(mf, -1) > 0), mf, np.nan)      # sin tramos planos en cero
            fig.add_scatter(x=uni, y=dibujo, mode="lines", line=dict(color=colores[k], width=2), name=texto, meta={"rampa": k} if salida else None,
                            hovertemplate=f"{texto}: %{{y:.2f}}<extra></extra>", row=fila, col=col)
            # rótulo sobre el centro de la meseta (μ = 1) dentro de la vista; si toca al anterior, sube a la segunda fila
            meseta = uni[(mf >= 0.999) & (uni >= lo) & (uni <= hi)]
            if len(meseta):
                ancho = (6 * len(texto) + 6) / 220 * (hi - lo)               # anchura aproximada en unidades del eje
                izq = min(max(float(meseta.mean()) - ancho / 2, lo), hi - ancho)
                piso = 0 if izq >= libre[0] else 1
                libre[piso] = izq + ancho
                fig.add_annotation(x=izq, y=1.0, text=texto, showarrow=False, xanchor="left", yanchor="bottom", yshift=2 + 14 * piso,
                                   font=dict(size=11, color=TINTA_2), row=fila, col=col)
        if m is not None:
            a_la_derecha = m > lo + 0.7 * (hi - lo)
            fig.add_shape(type="line", x0=m, x1=m, y0=0, y1=1, line=dict(color=TINTA_2, width=1.5, dash="dot"), row=fila, col=col)
            fig.add_annotation(x=m, y=0, text=f"actual {_f(m, 2 if salida else 1)}", showarrow=False, yanchor="bottom", yshift=3,
                               xanchor="right" if a_la_derecha else "left", xshift=-3 if a_la_derecha else 3,
                               font=dict(size=10, color=TINTA_2), row=fila, col=col)
        fig.update_xaxes(title_text=u, range=[lo, hi], row=fila, col=col)
        fig.update_yaxes(range=[0, 1.3], row=fila, col=col, tickvals=[0, 0.5, 1])
    fig.update_layout(showlegend=False, hovermode="closest")
    return _base(fig, 560)


# ------------------------------------------------------------------ HTML
def _tarjeta(titulo, valor, detalle="", estado=None):
    icono = f'<span class="estado" style="background:{ESTADO[estado]}">⚠ {estado}</span>' if estado else ""
    return (f'<div class="tarjeta"><div class="t">{html.escape(titulo)}</div><div class="v">{valor}</div>'
            f'<div class="d">{icono}{detalle}</div></div>')


def _tabla(cabecera, filas, clase=""):
    th = "".join(f"<th>{html.escape(str(c))}</th>" for c in cabecera)
    tr = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in f) + "</tr>" for f in filas)
    return f'<div class="tabla-envoltorio"><table class="{clase}"><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>'


CAT_TEXTO = {"improbable": "improbable", "posible": "posible", "probable": "<b>probable</b>", "en curso": "<b>ya superado</b>"}


def tarjeta_seguimiento(m3):
    """Tarjeta resumen del M3: nivel de seguimiento más alto con riesgo y su probabilidad (no oficial)."""
    m = m3["maximo"]
    if m is None:
        return _tarjeta("Seguimiento (no oficial)", "Ninguno", "ningún nivel de referencia es probable en el horizonte")
    nivel = html.escape(m["nombre"].replace("Seguimiento", "Nivel"))
    if m["cat"] == "en curso":
        return _tarjeta("Seguimiento (no oficial)", nivel, f"el río ya está por encima de {_f(m['caudal'], 0)} m³/s")
    g = max(x for x in (m["grado_corto"], m["grado_largo"]) if x is not None)
    return _tarjeta("Seguimiento (no oficial)", nivel, f"{m['cat']}: {_f(100 * g, 0)} % de cruzar {_f(m['caudal'], 0)} m³/s")


def seccion_seguimiento(m3, ventana=48):
    """Tabla del M3 por nivel: pico previsto relativo al nivel y probabilidad de cruzarlo, en las primeras `ventana` h y después."""
    filas = []
    for e in m3["niveles"]:
        if e["ya_superado"]:
            filas.append([html.escape(e["nombre"]), f"{_f(e['caudal'], 0)} m³/s", f"{e['percentil']} % de las horas", "—", "—", "—", CAT_TEXTO["en curso"]])
            continue
        largo = ("—" if e["pico_largo"] is None
                 else f"{_f(e['pico_largo'])} m³/s ({_f(100 * e['r_largo'], 0)} %) · {_f(100 * e['grado_largo'], 0)} %")
        filas.append([html.escape(e["nombre"]), f"{_f(e['caudal'], 0)} m³/s", f"el {100 - e['percentil']} % de las horas",
                      f"{_f(e['pico_corto'])} m³/s ({_f(100 * e['r_corto'], 0)} %)", f"<b>{_f(100 * e['grado_corto'], 0)} %</b>", largo, CAT_TEXTO[e["cat"]]])
    return ('<section><h2>Seguimiento del río (M3, no oficial)</h2>'
            + _tabla(["Nivel", "Caudal", "Se supera", f"Pico previsto en {ventana}\u00a0h (%\u00a0del\u00a0nivel)", f"Prob. de cruzarlo en {ventana}\u00a0h",
                      f"Después de {ventana}\u00a0h: pico (%\u00a0del\u00a0nivel) · prob.", "Categoría"], filas, "num")
            + '<p class="nota">Niveles propios del Lor (percentiles 90, 95 y 99 del caudal horario de 2016-2026), <b>no son avisos oficiales</b>: los umbrales de la CHMS '
              '(200, 280 y 480 m³/s) no se han alcanzado en esos diez años. La probabilidad la da un sistema difuso de una entrada (pico previsto / nivel) calibrado con 1.023 emisiones '
              'diarias de 2024-2026 hechas con previsiones reales de lluvia, que hay que leer con cautela: solo hubo 49, 26 y 19 cruces reales de cada nivel. '
              'Con el pico previsto lejos del nivel, el río casi nunca lo cruzó; con el pico cerca, lo cruzó una de cada cinco veces; con el pico por encima, más de cuatro de cada cinco. '
              'Pasadas las 48 h la previsión de lluvia pierde fiabilidad. "Posible" = al menos un 10 %; "probable" = al menos un 50 %.</p></section>')


def _grafica(fig, n):
    return f'<div class="grafica" id="g{n}"></div><script type="application/json" id="d{n}">{fig.to_json()}</script>'


def generar(resultados, modelo, umbrales, prevision=None, estaciones=None, estado=None, abrir=True):
    """Escribe el informe y lo abre. resultados: lista de dicts con nombre, esperado, q0, q24, dias,
    lluvia, q, coefs, tiempo (horas o fechas), tendencia. Devuelve la ruta del fichero."""
    from fuentes import prevision_diaria
    os.makedirs(CARPETA, exist_ok=True)
    ahora = datetime.now()
    ruta = os.path.join(CARPETA, f"informe_{ahora:%Y%m%d_%H%M%S}.html")
    partes, n = [], 0
    unico = len(resultados) == 1

    for r in resultados:
        q, lluvia = r["q"], r["lluvia"]
        i = int(np.argmax(q))
        cuando = r["tiempo"][i]
        cuando = f"{DIAS_SEMANA[cuando.weekday()]} {cuando:%d/%m %H:%M}" if not isinstance(cuando, (int, np.integer)) else f"hora {cuando}"
        superados = [nom for nom, (v, _) in umbrales.items() if q.max() >= v]
        c_med = (r["coefs"] * lluvia).sum() / lluvia.sum() if lluvia.sum() > 0 else 0
        tarjetas = "".join([
            _tarjeta("Caudal inicial", f"{_f(r['q0'], 2)} m³/s",
                     f"tendencia {r['tendencia']:+.0f} %/día" + ("" if r["q24"] is not None else " (sin dato de hace 24 h)")),
            _tarjeta("Pico simulado", f"{_f(q.max())} m³/s", cuando),
            _tarjeta("Aviso", superados[-1] if superados else "Ninguno",
                     "umbral más alto alcanzado" if superados else f"amarillo a partir de {umbrales['Amarillo'][0]} m³/s",
                     superados[-1] if superados else None),
            *([tarjeta_seguimiento(r["m3"])] if r.get("m3") else []),
            _tarjeta("Lluvia del escenario", f"{_f(lluvia.sum())} mm", f"C medio ponderado {_f(c_med, 2)}"),
        ])
        n += 1
        fig, nota = fig_hidrograma(r, umbrales)
        cab = f"<h2>{html.escape(r['nombre'])}</h2>" if not unico else "<h2>Hidrograma</h2>"
        esperado = f'<p class="nota">Se espera: {html.escape(r["esperado"])}</p>' if r.get("esperado") else ""
        previa = (f'<p class="nota">Humedad acumulada (lluvia con memoria de {_f(modelo.hum_tau, 0)} días): {_f(r["humedad"], 0)} mm · '
                  f'cuenca recargada en grado {_f(r["recarga"], 2)}, que multiplica a C · '
                  f'lluvia de los días previos (ayer primero): {" · ".join(_f(x) for x in r["dias"])} mm · '
                  f'caudal hace 24 h: {_f(r["q24"], 2) + " m³/s" if r["q24"] is not None else "sin dato"}</p>')
        partes.append(f'<section>{cab}{esperado}<div class="tarjetas">{tarjetas}</div>{previa}{_grafica(fig, n)}'
                      + (f'<p class="nota">{nota}</p>' if nota else "") + "</section>")
        if r.get("m3") and unico:
            partes.append(seccion_seguimiento(r["m3"]))

    if estado:
        q0, q24, dias, t, humedad, historia = estado[:6]
        partes.insert(0, '<section><h2>Estado de la cuenca (SAIH, ahora)</h2>' + _tabla(
            ["Último dato", "Caudal en Parada", "Hace 24 h"] + [f"Lluvia hace {k} d" for k in range(1, len(dias) + 1)],
            [[f"{t:%d/%m/%Y %H:%M}", f"{_f(q0, 2)} m³/s", f"{_f(q24, 2)} m³/s"] + [f"{_f(x)} mm" for x in dias]])
            + f'<p class="nota">Lluvia areal: media de los tres pluviómetros, un tercio de la cuenca cada uno. Humedad acumulada: '
              f'{_f(humedad, 0)} mm, calculada con {_f(historia, 0)} días de datos archivados'
            + (f' (menos de {_f(2 * modelo.hum_tau, 0)} días: puede quedarse corta)' if historia < 2 * modelo.hum_tau else '') + '.</p></section>')

    if prevision is not None and estaciones:
        tabla = prevision_diaria(prevision, estaciones)
        fin = prevision.index[-1].tz_convert("Europe/Madrid")
        n += 1
        filas = [[f"{DIAS_SEMANA[d.weekday()]} {d:%d/%m}" + ("" if tabla.loc[d, "completo"] else " *")]
                 + [_f(tabla.loc[d, e.nombre]) for e in estaciones] + [f"<b>{_f(tabla.loc[d, 'cuenca'])}</b>"] for d in tabla.index]
        filas.append(["<b>Total</b>"] + [f"<b>{_f(tabla[e.nombre].sum())}</b>" for e in estaciones] + [f"<b>{_f(tabla['cuenca'].sum())}</b>"])
        partes.insert(1 if estado else 0,
            f'<section><h2>Previsión de lluvia (Open-Meteo, ICON-EU)</h2><p class="nota">{len(prevision)} horas, '
            f'hasta el {fin:%d/%m a las %H:%M} (hora local), corregida por estación porque ICON-EU se queda corto. * día incompleto.</p>'
            + (_grafica(fig_prevision(tabla, estaciones), n) if tabla["cuenca"].sum() > 0
               else '<p class="aviso">No se prevé lluvia en ninguna de las tres estaciones en todo el horizonte.</p>')
            + _tabla(["Día"] + [f"{e.codigo} {e.nombre}" for e in estaciones] + ["Cuenca"], filas, "num") + "</section>")

    r0 = resultados[0]
    marcas = {"lluvia": float(r0["lluvia"].max()) if r0["lluvia"].sum() > 0 else None,
              "previa": modelo.lluvia_previa_ponderada(r0["dias"]), "caudal": r0["q0"], "tendencia": r0["tendencia"],
              "C": float((r0["coefs"] * r0["lluvia"]).sum() / r0["lluvia"].sum()) if r0["lluvia"].sum() > 0 else None}
    n += 1
    partes.append('<section><h2>Funciones de pertenencia del módulo M1</h2><p class="nota">La línea punteada marca el valor '
                  + ("de este escenario" if unico else "del primer escenario")
                  + " (lluvia: la intensidad máxima; C: el valor medio). Haz doble clic en una gráfica para ver todo su universo.</p>"
                  + _grafica(fig_pertenencia(modelo.variables, marcas), n) + "</section>")
    partes.append('<section><h2>Parámetros del modelo</h2>' + _tabla(["Parámetro", "Valor", "Qué es"], [
        ["escala_c", _f(modelo.escala_c, 2), "factor sobre el coeficiente que da el difuso"],
        ["f_infiltracion", _f(modelo.f_inf, 2), "parte del agua no escurrida que recarga el embalse lento"],
        ["recesión a", f"{modelo.recesion_a:.2e}".replace(".", ","), "ley de vaciado del río, −dQ/dt = a·Q<sup>b</sup>"],
        ["recesión b", _f(modelo.recesion_b, 3), "exponente de esa ley"],
        ["K rápido", f"{_f(modelo.k_rapido, 1)} h", "embalses del camino rápido"],
        ["τ lluvia previa", f"{_f(modelo.tau, 0)} h", "memoria de la entrada «lluvia previa» de M1"],
        ["Área", f"{_f(modelo.area, 2)} km²", "cuenca en Parada"],
        ["Compuerta: memoria", f"{_f(modelo.hum_tau, 0)} días", "de la humedad acumulada"],
        ["Compuerta: umbral", f"{_f(modelo.hum_a_humeda, 0)} / {_f(modelo.hum_a_seca, 0)} mm", "humedad desde la que se abre, con el río no bajo / bajo"],
        ["Compuerta: transición", f"{_f(modelo.hum_ancho, 0)} mm", "lluvia de más hasta abrirse del todo"],
        ["Compuerta: mínimo", _f(modelo.hum_g0, 2), "grado con la cuenca seca"],
    ], "ficha") + "</section>")

    titulo = resultados[0]["nombre"] if unico else f"{len(resultados)} escenarios de prueba"
    pagina = PLANTILLA.format(titulo=html.escape(titulo), fecha=f"{ahora:%d/%m/%Y %H:%M}", cuerpo="\n".join(partes),
                              plotly=get_plotlyjs(), serie=json.dumps(SERIE), serie_osc=json.dumps(SERIE_OSCURO), extra_head="",
                              sub=f"Informe generado el {ahora:%d/%m/%Y %H:%M} · sistema difuso Mamdani + modelo hidrológico")
    with open(ruta, "w", encoding="utf-8") as f:
        f.write(pagina)
    if abrir:
        webbrowser.open("file://" + ruta)
    return ruta


PLANTILLA = """<!doctype html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Río Lor · {titulo}</title>{extra_head}
<style>
:root {{ color-scheme: light; --fondo:#f4f3f0; --superficie:#fcfcfb; --tinta:#0b0b0b; --tinta2:#52514e; --tinta3:#7a7974;
        --linea:#e3e2dd; --rejilla:#ecebe7; --acento:#2a78d6; }}
@media (prefers-color-scheme: dark) {{ :root {{ color-scheme: dark; --fondo:#111110; --superficie:#1a1a19; --tinta:#f0efec;
        --tinta2:#c3c2b7; --tinta3:#8f8e86; --linea:#33332f; --rejilla:#2a2a27; --acento:#3987e5; }} }}
* {{ box-sizing: border-box; }}
body {{ margin:0; background:var(--fondo); color:var(--tinta); font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif; }}
main {{ max-width:1120px; margin:0 auto; padding:28px 18px 60px; }}
header {{ border-left:4px solid var(--acento); padding:4px 0 4px 14px; margin-bottom:22px; }}
header h1 {{ margin:0; font-size:1.55rem; font-weight:650; }}
header p {{ margin:2px 0 0; color:var(--tinta2); }}
section {{ background:var(--superficie); border:1px solid var(--linea); border-radius:12px; padding:18px 20px; margin:0 0 18px; }}
h2 {{ margin:0 0 10px; font-size:1.12rem; font-weight:650; }}
.tarjetas {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:12px; margin:6px 0 10px; }}
@media (min-width:700px) {{ .tarjetas.seis {{ grid-template-columns:repeat(3,1fr); }} }}
.tarjeta {{ border:1px solid var(--linea); border-radius:10px; padding:10px 14px; }}
.tarjeta .t {{ color:var(--tinta2); font-size:.82rem; text-transform:uppercase; letter-spacing:.04em; }}
.tarjeta .v {{ font-size:1.6rem; font-weight:650; font-variant-numeric:tabular-nums; }}
.tarjeta .d {{ color:var(--tinta2); font-size:.86rem; }}
.estado {{ color:#0b0b0b; border-radius:6px; padding:1px 7px; margin-right:6px; font-weight:600; font-size:.8rem; }}
.nota {{ color:var(--tinta2); font-size:.88rem; margin:6px 0; }}
.aviso {{ border:1px dashed var(--linea); border-radius:10px; padding:14px; text-align:center; color:var(--tinta2); }}
.grafica {{ width:100%; }}
.tabla-envoltorio {{ overflow-x:auto; margin-top:8px; }}
table {{ border-collapse:collapse; width:100%; font-variant-numeric:tabular-nums; font-size:.92rem; }}
th, td {{ padding:6px 10px; border-bottom:1px solid var(--linea); text-align:left; white-space:nowrap; }}
th {{ color:var(--tinta2); font-weight:600; white-space:normal; vertical-align:bottom; }}
table.num td:not(:first-child), table.num th:not(:first-child) {{ text-align:right; }}
table.ficha td:last-child {{ white-space:normal; width:100%; color:var(--tinta2); }}
footer {{ color:var(--tinta3); font-size:.82rem; text-align:center; }}
</style></head>
<body><main>
<header><h1>Río Lor en Parada · {titulo}</h1><p>{sub}</p></header>
{cuerpo}
<footer>Pasa el ratón por las gráficas para ver los valores · arrastra para hacer zoom · doble clic para restablecer</footer>
</main>
<script>{plotly}</script>
<script>
const SERIE = {serie}, SERIE_OSC = {serie_osc}, RAMPA_OSC = ["#256abf", "#4b8fe0", "#7db1ee", "#b5d3f8"];
const mq = window.matchMedia("(prefers-color-scheme: dark)");
function tema(obj, oscuro) {{
  const s = JSON.stringify(obj);
  let t = s;
  if (oscuro) SERIE.forEach((c, i) => {{ t = t.split(c).join(SERIE_OSC[i]); }});
  t = t.split("#52514e").join(oscuro ? "#c3c2b7" : "#52514e");
  return JSON.parse(t);
}}
function pintar() {{
  const css = getComputedStyle(document.documentElement), v = n => css.getPropertyValue(n).trim();
  document.querySelectorAll(".grafica").forEach(div => {{
    const f = tema(JSON.parse(document.getElementById("d" + div.id.slice(1)).textContent), mq.matches);
    if (mq.matches) f.data.forEach(t => {{ if (t.meta && t.meta.rampa !== undefined) t.line.color = RAMPA_OSC[t.meta.rampa]; }});
    const L = f.layout;
    L.paper_bgcolor = v("--superficie"); L.plot_bgcolor = v("--superficie");
    L.font = Object.assign(L.font || {{}}, {{ color: v("--tinta") }});
    L.hoverlabel = {{ bgcolor: v("--superficie"), font: {{ color: v("--tinta") }}, bordercolor: v("--linea") }};
    Object.keys(L).filter(k => /^[xy]axis/.test(k)).forEach(k => {{
      Object.assign(L[k], {{ gridcolor: v("--rejilla"), linecolor: v("--linea"), tickcolor: v("--linea"), zerolinecolor: v("--linea") }});
    }});
    (L.annotations || []).forEach(a => {{ if (a.bgcolor) a.bgcolor = v("--superficie"); if (!a.font || !a.font.color) a.font = Object.assign(a.font || {{}}, {{ color: v("--tinta2") }}); }});
    Plotly.react(div, f.data, L, {{ responsive: true, displaylogo: false, locale: "es" }});
  }});
}}
pintar();
mq.addEventListener("change", pintar);
</script>
</body></html>
"""

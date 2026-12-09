"""
Panel de seguimiento del río Lor en Parada: una página HTML que se regenera sola (sin menú ni terminal).
Uso:  python panel.py              genera resultados/panel.html y lo abre en el navegador
      python panel.py --no-abrir   solo lo genera (para ejecutarlo cada hora desde cron)
      python panel.py --rescatar   recupera de los informes ya guardados las previsiones de las últimas 48 h

Cada ejecución: lee del SAIH las últimas 48 h (caudal y lluvia de los tres pluviómetros), pide la previsión de lluvia a
Open-Meteo, simula el caudal, GUARDA la previsión emitida en datos/previsiones/ y dibuja: observado, «ahora», previsión y las
previsiones anteriores superpuestas. La tabla de verificación compara lo que se previó a +6, +12 y +24 h con lo que ocurrió.
La página se recarga sola cada 5 minutos, así que basta con dejarla abierta.

Si el SAIH o Open-Meteo fallan, NO se sobrescribe la página anterior (conserva la hora de su última actualización).
Es un prototipo académico: no sustituye a los avisos oficiales.
"""
import base64
import glob
import hashlib
import html
import json
import os
import re
import sys
import webbrowser
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

import informe
from alerta import AlertaDifusa
from fuentes import ESTACIONES, ErrorFuente, RUTA_ARCHIVO, estado_cuenca_chms, lluvia_areal, prevision_diaria, prevision_lluvia_horaria
from selectores import DIAS_PREVIOS, ModeloCaudal, RUTA_PARAMETROS, UMBRALES

AQUI = os.path.dirname(os.path.abspath(__file__))
CARPETA_PREV = os.path.join(AQUI, "datos", "previsiones")
SALIDA = os.path.join(AQUI, "resultados", "panel.html")
HORAS_VISTA = 48            # previsiones anteriores que se superponen
LEADS = (6, 12, 24)         # antelaciones que se verifican


# ------------------------------------------------------------------ REGISTRO DE PREVISIONES
def version_modelo():
    with open(RUTA_PARAMETROS, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()[:8]


SEPARACION_MIN = timedelta(minutes=55)   # entre dos emisiones guardadas debe pasar (casi) una hora; 5 min de margen para que un cron horario no se salte ninguna


def emision_cercana(emitida):
    """Hora de una emisión ya guardada a menos de SEPARACION_MIN de `emitida` (None si no hay ninguna)."""
    for ruta in glob.glob(os.path.join(CARPETA_PREV, "prev_*.csv")):
        m = re.match(r"prev_(\d{8}_\d{4})", os.path.basename(ruta))
        if m:
            t = datetime.strptime(m.group(1), "%Y%m%d_%H%M")
            if abs(t - emitida) < SEPARACION_MIN:
                return t
    return None


def guardar(emitida, tiempo, q, lluvia):
    """Una previsión emitida = un CSV (hora local de cada valor, caudal simulado y lluvia areal prevista).
    No guarda nada (devuelve None) si ya hay otra emisión a menos de una hora: los registros no se amontonan."""
    if emision_cercana(emitida) is not None:
        return None
    os.makedirs(CARPETA_PREV, exist_ok=True)
    ruta = os.path.join(CARPETA_PREV, f"prev_{emitida:%Y%m%d_%H%M}_{version_modelo()}.csv")
    pd.DataFrame({"fecha": tiempo, "q": np.round(q, 3), "lluvia": np.round(lluvia, 3)}).to_csv(ruta, index=False)
    return ruta


RUTA_ULTIMA = os.path.join(AQUI, "resultados", "ultima_emision.csv")


def guardar_ultima(emitida, tiempo, q, lluvia):
    """La previsión más reciente, SIEMPRE (la app y el panel muestran lo último). Se sobrescribe cada vez: no es un registro histórico."""
    os.makedirs(os.path.dirname(RUTA_ULTIMA), exist_ok=True)
    pd.DataFrame({"emitida": f"{emitida:%Y-%m-%d %H:%M}", "fecha": tiempo, "q": np.round(q, 3), "lluvia": np.round(lluvia, 3)}).to_csv(RUTA_ULTIMA, index=False)


REGISTRO_M3 = os.path.join(CARPETA_PREV, "m3_registro.csv")


def registrar_m3(emitida, m3, q0):
    """Añade al registro una fila por nivel de seguimiento de la previsión emitida (para comprobar después si las probabilidades se cumplieron)."""
    if os.path.exists(REGISTRO_M3):                       # misma regla que guardar(): una fila por nivel y como mucho una emisión por hora
        ultima = pd.read_csv(REGISTRO_M3, usecols=["emitida"], parse_dates=["emitida"]).emitida.max()
        if abs(pd.Timestamp(emitida) - ultima) < pd.Timedelta(SEPARACION_MIN):
            return False
    filas = [dict(emitida=f"{emitida:%Y-%m-%d %H:%M}", version=version_modelo(), nivel=e["nombre"], caudal=e["caudal"], q0=round(q0, 2),
                  ya_superado=int(e["ya_superado"]), pico_corto=round(e["pico_corto"], 2), grado_corto=round(e["grado_corto"], 4),
                  pico_largo=None if e["pico_largo"] is None else round(e["pico_largo"], 2),
                  grado_largo=None if e["grado_largo"] is None else round(e["grado_largo"], 4)) for e in m3["niveles"]]
    os.makedirs(CARPETA_PREV, exist_ok=True)
    nuevo = not os.path.exists(REGISTRO_M3)
    pd.DataFrame(filas).to_csv(REGISTRO_M3, mode="a", header=nuevo, index=False)
    return True


def verificacion_m3(obs_q, ventana=48):
    """Para las emisiones de hace más de `ventana` h: ¿cruzó el río el nivel? Agrupa por categoría del grado (improbable / posible / probable)."""
    if not os.path.exists(REGISTRO_M3):
        return [], 0
    reg = pd.read_csv(REGISTRO_M3, parse_dates=["emitida"])
    reg = reg[reg.ya_superado == 0].drop_duplicates(["emitida", "nivel"], keep="last")
    ultimo = obs_q.dropna().index.max()
    cuenta = {}
    n_total = 0
    for _, r in reg.iterrows():
        fin = pd.Timestamp(r.emitida) + pd.Timedelta(hours=ventana)
        if pd.isna(ultimo) or fin > ultimo:
            continue
        tramo = obs_q[(obs_q.index > pd.Timestamp(r.emitida)) & (obs_q.index <= fin)]
        if tramo.dropna().empty:
            continue
        cat = "probable" if r.grado_corto >= 0.5 else "posible" if r.grado_corto >= 0.1 else "improbable"
        c = cuenta.setdefault((r.nivel, cat), [0, 0, 0.0])
        c[0] += 1; c[1] += int(tramo.max() >= r.caudal); c[2] += float(r.grado_corto); n_total += 1
    filas = [[nivel, cat, str(c[0]), str(c[1]), f"{informe._f(100 * c[1] / c[0], 0)} %", f"{informe._f(100 * c[2] / c[0], 0)} %"]
             for (nivel, cat), c in sorted(cuenta.items())]
    return filas, n_total


def pendientes_m3(obs_q, ventana=48):
    """(emisiones guardadas aún sin comprobar, fecha desde la que la primera se podrá comprobar o None)."""
    if not os.path.exists(REGISTRO_M3):
        return 0, None
    reg = pd.read_csv(REGISTRO_M3, parse_dates=["emitida"])
    emitidas = sorted(reg[reg.ya_superado == 0].emitida.unique())
    ultimo = obs_q.dropna().index.max()
    fines = [pd.Timestamp(e) + pd.Timedelta(hours=ventana) for e in emitidas]
    pend = [f for f in fines if pd.isna(ultimo) or f > ultimo]
    return len(pend), (min(pend) if pend else None)


def cargar_previas(hasta, horas=HORAS_VISTA):
    """[(emitida, DataFrame indexado por fecha)] de las últimas `horas` antes de `hasta`, de la más antigua a la más reciente."""
    salida = []
    for ruta in sorted(glob.glob(os.path.join(CARPETA_PREV, "prev_*.csv"))):
        m = re.match(r"prev_(\d{8}_\d{4})", os.path.basename(ruta))
        emitida = datetime.strptime(m.group(1), "%Y%m%d_%H%M")
        if hasta - timedelta(hours=horas) <= emitida < hasta - timedelta(minutes=30):
            salida.append((emitida, pd.read_csv(ruta, parse_dates=["fecha"]).set_index("fecha")))
    return salida


def _decodificar(v):
    if isinstance(v, dict) and "bdata" in v:
        return np.frombuffer(base64.b64decode(v["bdata"]), dtype=np.dtype(v["dtype"])).astype(float)
    return np.array(v, dtype=float)


def rescatar_de_informes():
    """Recupera previsiones de los informes HTML de la opción 5 (la hora de emisión es la del nombre del fichero)."""
    n = 0
    for ruta in sorted(glob.glob(os.path.join(AQUI, "resultados", "informes", "informe_*.html"))):
        h = open(ruta, encoding="utf-8").read()
        if "Previsión Open-Meteo" not in h[:3000]:
            continue
        emitida = datetime.strptime(re.search(r"informe_(\d{8}_\d{6})", ruta).group(1), "%Y%m%d_%H%M%S")
        if emitida < datetime.now() - timedelta(hours=HORAS_VISTA + 6) or glob.glob(os.path.join(CARPETA_PREV, f"prev_{emitida:%Y%m%d_%H%M}_*.csv")):
            continue
        for m in re.finditer(r'<script type="application/json" id="d\d+">(.*?)</script>', h, re.S):
            for tr in json.loads(m.group(1))["data"]:
                if tr.get("name") == "Caudal simulado" and len(tr.get("x", [])) > 50:
                    x = pd.to_datetime(tr["x"]) if isinstance(tr["x"][0], str) else pd.to_datetime(_decodificar(tr["x"]), unit="ms")
                    os.makedirs(CARPETA_PREV, exist_ok=True)
                    destino = os.path.join(CARPETA_PREV, f"prev_{emitida:%Y%m%d_%H%M}_rescatada.csv")
                    pd.DataFrame({"fecha": x, "q": _decodificar(tr["y"]), "lluvia": np.nan}).to_csv(destino, index=False)
                    n += 1
                    break
    print(f"Previsiones rescatadas de informes anteriores: {n}")


# ------------------------------------------------------------------ VERIFICACIÓN
def tabla_verificacion(previas, obs_q):
    """Una fila por previsión: lo previsto y lo observado a +6, +12 y +24 h (solo si ya ha pasado ese instante)."""
    filas = []
    for emitida, p in reversed(previas):
        celdas, hay = [], False
        for lead in LEADS:
            t = (pd.Timestamp(emitida) + pd.Timedelta(hours=lead)).ceil("h")
            if t in p.index and t in obs_q.index and not np.isnan(obs_q[t]):
                celdas.append(f"{p.q[t]:.1f} / <b>{obs_q[t]:.1f}</b>")
                hay = True
            else:
                celdas.append("—")
        if hay:
            filas.append([f"{emitida:%d/%m %H:%M}"] + celdas)
    return filas


# ------------------------------------------------------------------ PÁGINA
def construir(modelo, estado, prevision, resultado, previas, obs_q):
    q, lluvia, tiempo = resultado["q"], resultado["lluvia"], resultado["tiempo"]
    q0, q24, dias, t_obs, humedad, historia, obs = estado
    i = int(np.argmax(q))
    superados = [n for n, (v, _) in UMBRALES.items() if q.max() >= v]
    cambio = q0 - q24
    tarjetas = "".join([
        informe._tarjeta("Caudal ahora", f"{informe._f(q0, 2)} m³/s", f"a las {t_obs:%H:%M} · {'sube' if cambio > 0.3 else 'baja' if cambio < -0.3 else 'estable'} "
                         f"({cambio:+.1f} m³/s en 24 h)"),
        informe._tarjeta("Pico previsto", f"{informe._f(q[i])} m³/s", f"{informe.DIAS_SEMANA[tiempo[i].weekday()]} {tiempo[i]:%d/%m %H:%M}"),
        informe._tarjeta("Aviso", superados[-1] if superados else "Ninguno",
                         "umbral más alto alcanzado" if superados else f"el pico es el {informe._f(100 * q.max() / UMBRALES['Amarillo'][0], 0)} % del umbral amarillo ({UMBRALES['Amarillo'][0]} m³/s)",
                         superados[-1] if superados else None),
        informe.tarjeta_seguimiento(resultado["m3"]),
        informe._tarjeta("Lluvia prevista", f"{informe._f(lluvia.sum())} mm", f"media de la cuenca en {len(lluvia)} h"),
        informe._tarjeta("Cuenca", f"{informe._f(100 * resultado['recarga'], 0)} % recargada", f"humedad acumulada {informe._f(humedad, 0)} mm"),
    ])
    resultado = dict(resultado, obs=obs, ahora=t_obs, anteriores=[(e, p.q) for e, p in previas if len(p)])
    fig, nota = informe.fig_hidrograma(resultado, UMBRALES)
    n = 1
    partes = [f'<section><div class="tarjetas seis">{tarjetas}</div>{informe._grafica(fig, n)}'
              + (f'<p class="nota">{nota}</p>' if nota else "")
              + f'<p class="nota">Línea gris: caudal observado en Parada (SAIH). Naranja punteado: previsiones emitidas antes. Todas las horas son locales. '
                f'La lluvia observada y la prevista son la media de los tres pluviómetros.</p></section>']
    partes.append(informe.seccion_seguimiento(resultado["m3"]))
    v3, n3 = verificacion_m3(obs_q)
    partes.append('<section><h2>¿Se cumplió el seguimiento?</h2>'
                  + (informe._tabla(["Nivel", "Probabilidad dada", "Emisiones", "El río lo cruzó", "Frecuencia real", "Probabilidad media dada"], v3, "num")
                     if v3 else '<p class="nota">Aún no hay emisiones con 48 h de recorrido para comprobarlas. Cada ejecución del panel guarda sus probabilidades en datos/previsiones/m3_registro.csv.</p>')
                  + f'<p class="nota">Compara, para las emisiones de hace más de 48 h, la probabilidad dada con la frecuencia con que el río cruzó el nivel. '
                    f'Las emisiones consecutivas se solapan, así que {n3} filas no son {n3} casos independientes.</p></section>')
    tabla = prevision_diaria(prevision, ESTACIONES)
    filas = [[f"{informe.DIAS_SEMANA[d.weekday()]} {d:%d/%m}" + ("" if tabla.loc[d, "completo"] else " *")] + [informe._f(tabla.loc[d, e.nombre]) for e in ESTACIONES]
             + [f"<b>{informe._f(tabla.loc[d, 'cuenca'])}</b>"] for d in tabla.index]
    partes.append('<section><h2>Lluvia prevista por día (mm)</h2>' + informe._tabla(["Día"] + [f"{e.codigo} {e.nombre}" for e in ESTACIONES] + ["Cuenca"], filas, "num")
                  + '<p class="nota">* día incompleto. Previsión: Open-Meteo, modelo ICON-EU, corregida por estación porque se queda corta (factores en parametros.json).</p></section>')
    ver = tabla_verificacion(previas, obs_q)
    partes.append('<section><h2>¿Acertó la previsión?</h2>'
                  + (informe._tabla(["Emitida"] + [f"a +{l} h: previsto / observado (m³/s)" for l in LEADS], ver, "num")
                     if ver else '<p class="nota">Aún no hay previsiones guardadas con tiempo suficiente para compararlas. Se irán acumulando en cada ejecución.</p>')
                  + '<p class="nota">Cada previsión emitida se guarda en datos/previsiones/. El error mezcla el del modelo hidrológico y el de la lluvia prevista.</p></section>')
    partes.append('<section><p class="nota"><b>Prototipo académico.</b> Modelo calibrado con diez años de datos horarios (validación 2023-2026: NSE 0,89). Infravalora ~15 % el pico de las crecidas grandes, '
                  'sobrestima con la cuenca muy seca y su error de pico ronda el ±30 %. Los niveles de seguimiento son propios y no oficiales. No es un sistema oficial de avisos; consulta la información de la '
                  'Confederación Hidrográfica del Miño-Sil (SAIH) y de Protección Civil.</p></section>')
    ahora = datetime.now()
    return informe.PLANTILLA.format(
        titulo="Panel de seguimiento", fecha=f"{ahora:%d/%m/%Y %H:%M}", cuerpo="\n".join(partes), plotly=informe.get_plotlyjs(),
        serie=json.dumps(informe.SERIE), serie_osc=json.dumps(informe.SERIE_OSCURO),
        extra_head='<meta http-equiv="refresh" content="300">',
        sub=f"Actualizado el {ahora:%d/%m/%Y a las %H:%M} · último dato del SAIH: {t_obs:%d/%m %H:%M} · se recarga sola cada 5 minutos")


def ejecutar(abrir=True):
    try:
        prevision = prevision_lluvia_horaria(ESTACIONES)
    except ErrorFuente as exc:
        sys.exit(f"[!] {exc}. No se actualiza el panel.")
    modelo = ModeloCaudal()
    prevision = modelo.corregir_prevision(prevision, ESTACIONES)       # ICON-EU se queda corto: factor por estación (parametros.json)
    estado = estado_cuenca_chms(DIAS_PREVIOS, tau_humedad_d=modelo.hum_tau)
    if not estado or len(estado[2]) != DIAS_PREVIOS:
        sys.exit("[!] No se pudieron leer los datos del SAIH. No se actualiza el panel.")
    q0, q24, dias, t_obs, humedad, historia, obs = estado
    zonas_in = np.array([prevision[e.nombre].values for e in ESTACIONES])
    hist = np.array([obs[f"p_{e.codigo}"].fillna(0).values for e in ESTACIONES]) if f"p_{ESTACIONES[0].codigo}" in obs else None
    lluvia, q, coefs = modelo.simular_zonas(zonas_in, q0, dias, q_hace_24h=q24, humedad_mm=humedad, hist_zonas=hist)
    inicio = prevision.index[0].tz_convert("Europe/Madrid").tz_localize(None)
    tiempo = [inicio + timedelta(hours=h) for h in range(len(q))]
    m3 = AlertaDifusa(modelo.alerta_cfg).evaluar(q, q0, tiempo)
    resultado = dict(nombre="Previsión", esperado="", q0=q0, q24=q24, dias=dias, lluvia=lluvia, q=q, coefs=coefs, tiempo=tiempo, m3=m3,
                     tendencia=modelo.tendencia_pct(q0, q24), humedad=humedad, recarga=modelo.grado_recarga(humedad, max(q0, 0.05)))
    emitida = datetime.now().replace(second=0, microsecond=0)
    previas = cargar_previas(emitida)
    guardar_ultima(emitida, tiempo, q, lluvia)
    cercana = emision_cercana(emitida)
    if cercana is None and guardar(emitida, tiempo, q, lluvia):
        registrar_m3(emitida, m3, q0)
        nota_guardado = "emisión guardada"
    else:
        nota_guardado = f"emisión NO guardada en el registro (hay otra de las {cercana:%H:%M}, a menos de {int(SEPARACION_MIN.total_seconds() // 60)} min)"
    archivo = pd.read_csv(RUTA_ARCHIVO, index_col=0, parse_dates=True)
    obs_q = archivo.A031_ACQRIO1.resample("h", label="right", closed="right").mean()
    pagina = construir(modelo, estado, prevision, resultado, previas, obs_q)
    os.makedirs(os.path.dirname(SALIDA), exist_ok=True)
    with open(SALIDA, "w", encoding="utf-8") as f:
        f.write(pagina)
    print(f"Panel actualizado: {SALIDA} | río {q0:.1f} m³/s, pico previsto {q.max():.1f} m³/s ({tiempo[int(np.argmax(q))]:%d/%m %H:%M}), "
          f"{len(previas)} previsiones anteriores superpuestas | seguimiento: {m3['resumen']} | {nota_guardado}")
    if abrir:
        webbrowser.open("file://" + SALIDA)


if __name__ == "__main__":
    if "--rescatar" in sys.argv:
        rescatar_de_informes()
    else:
        ejecutar(abrir="--no-abrir" not in sys.argv)

"""
Interfaz única del proyecto: predicción de caudales del río Lor en Parada con lógica difusa.

    python app.py                  abre la aplicación en el navegador (http://127.0.0.1:8765)
    python app.py --no-abrir       solo arranca el servidor
    python app.py --puerto 9000    otro puerto

Un servidor local mínimo (solo escucha en 127.0.0.1, nada sale de tu equipo; funciona sin internet) sirve una página con cinco pestañas:
  1. Ahora            estado en vivo, previsión, seguimiento M3 y si se cumplió (lo que antes era panel.py)
  2. Simulador        deslizadores sobre el modelo real: se ve cómo se activan las reglas difusas, cuánto vale C y el hidrograma
  3. El difuso        funciones de pertenencia, las 81 reglas y la compuerta de humedad
  4. Validación       estudio de ablación, validación cruzada, backtest con previsiones reales y calibración del M3
  5. Datos y límites  calidad de los datos, niveles de retorno, qué no sabe hacer el sistema
Reutiliza selectores.py (modelo), alerta.py (M3) y panel.py (lectura del SAIH y registro); no duplica lógica.
"""
import contextlib
import glob
import io
import json
import os
import re
import sys
import threading
import time
import traceback
import webbrowser
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import skfuzzy as fuzz
from plotly.offline import get_plotlyjs

import fuentes
import panel
from alerta import AlertaDifusa
from fuentes import ESTACIONES, RUTA_ARCHIVO
from selectores import DIAS_PREVIOS, NIVELES_C, UMBRALES, ModeloCaudal, tabla_reglas

AQUI = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(AQUI, "web")
MODELO = ModeloCaudal()
CERROJO = threading.Lock()                     # el sistema difuso de scikit-fuzzy no admite hilos simultáneos
REFRESCO = dict(estado="inactivo", mensaje="", inicio=None, fin=None)
PESOS_DIAS = np.array([0.35, 0.25, 0.20, 0.12, 0.08])   # reparto de la lluvia de los 5 días previos (ayer primero), supuesto del simulador
TERMINOS = {"lluvia": ("debil", "moderada", "fuerte"), "previa": ("seca", "humeda", "saturada"),
            "caudal": ("bajo", "medio", "alto"), "tendencia": ("bajando", "estable", "subiendo")}


def limpio(x):
    """Convierte tipos de numpy/pandas a algo que json pueda escribir."""
    if isinstance(x, dict):
        return {str(k): limpio(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [limpio(v) for v in x]
    if isinstance(x, np.ndarray):
        return limpio(x.tolist())
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else round(float(x), 4)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (pd.Timestamp, datetime)):
        return f"{x:%Y-%m-%d %H:%M}"
    return x


# ------------------------------------------------------------------ DEFINICIÓN DEL SISTEMA DIFUSO (pestaña 3, y fondo de los gráficos de la 2)
def definicion_difusa():
    lluvia, previa, caudal, tendencia, C = MODELO.variables
    ent = {}
    for nombre, v, unidad in (("lluvia", lluvia, "mm/h"), ("previa", previa, "mm ponderados (72 h)"), ("caudal", caudal, "m³/s"), ("tendencia", tendencia, "% de cambio en 24 h")):
        ent[nombre] = dict(unidad=unidad, x=v.universe, terminos={t: v[t].mf for t in TERMINOS[nombre]})
    salida = dict(x=C.universe, terminos={t: C[t].mf for t in NIVELES_C})
    reglas = [dict(caudal=a, previa=b, lluvia=c, tendencia=d, nivel=n) for a, b, c, d, n in tabla_reglas()]
    return limpio(dict(entradas=ent, salida=salida, reglas=reglas,
                       compuerta=dict(g0=MODELO.hum_g0, a_humeda=MODELO.hum_a_humeda, a_seca=MODELO.hum_a_seca, ancho=MODELO.hum_ancho, tau_d=MODELO.hum_tau),
                       parametros=dict(escala_c=MODELO.escala_c, f_infiltracion=MODELO.f_inf, k_rapido_h=MODELO.k_rapido, retardos=MODELO.retardos,
                                       area_km2=MODELO.area, recesion_a=MODELO.recesion_a, recesion_b=MODELO.recesion_b),
                       umbrales_chms={n: v for n, (v, _) in UMBRALES.items()},
                       niveles_m3=MODELO.alerta_cfg["niveles"]))


def detalle_difuso(lluvia_x, previa_x, caudal_x, tend_x):
    """Inferencia de M1 paso a paso (Mamdani, mínimo para Y, máximo para agregar, centroide): pertenencias, reglas activadas, salida agregada y C."""
    lluvia, previa, caudal, tendencia, C = MODELO.variables
    valores = {"lluvia": float(np.clip(lluvia_x, 0, 30)), "previa": float(np.clip(previa_x, 0, 200)),
               "caudal": float(np.clip(caudal_x, 0, 500)), "tendencia": float(np.clip(tend_x, -60, 150))}
    var = {"lluvia": lluvia, "previa": previa, "caudal": caudal, "tendencia": tendencia}
    mu = {n: {t: float(fuzz.interp_membership(var[n].universe, var[n][t].mf, valores[n])) for t in TERMINOS[n]} for n in var}
    activadas, por_nivel = [], {n: 0.0 for n in NIVELES_C}
    for nq, npv, nl, nt, nivel in tabla_reglas():
        fuerza = min(mu["caudal"][nq], mu["previa"][npv], mu["lluvia"][nl], mu["tendencia"][nt])
        if fuerza > 1e-9:
            activadas.append(dict(caudal=nq, previa=npv, lluvia=nl, tendencia=nt, nivel=nivel, fuerza=fuerza))
            por_nivel[nivel] = max(por_nivel[nivel], fuerza)
    activadas.sort(key=lambda r: -r["fuerza"])
    agregada = np.zeros_like(C.universe)
    for nivel, a in por_nivel.items():
        agregada = np.fmax(agregada, np.fmin(a, C[nivel].mf))
    centroide = float(fuzz.defuzz(C.universe, agregada, "centroid")) if agregada.sum() > 0 else 0.0
    return dict(valores=valores, pertenencias=mu, reglas=activadas[:10], n_reglas_activas=len(activadas), activacion_por_nivel=por_nivel,
                agregada=agregada, C_difuso=centroide)


# ------------------------------------------------------------------ SIMULADOR (pestaña 2)
def numero(p, clave, defecto, lo, hi):
    try:
        v = float(p.get(clave, defecto))
    except (TypeError, ValueError):
        v = defecto
    return float(min(max(v, lo), hi))


def simular(p):
    total = numero(p, "lluvia_mm", 60, 0, 400)
    dur = int(numero(p, "duracion_h", 18, 1, 120))
    pos = numero(p, "pico_pos", 0.4, 0.05, 0.95)
    f_zonas = [numero(p, "f_cabecera", 1, 0, 2.5), numero(p, "f_medio", 1, 0, 2.5), numero(p, "f_final", 1, 0, 2.5)]
    q0 = numero(p, "q0", 8, 0.3, 300)
    tend = numero(p, "tendencia", 0, -60, 100)
    previa5 = numero(p, "lluvia_previa_mm", 10, 0, 250)
    t = np.arange(dur)
    if p.get("forma") == "uniforme":
        w = np.ones(dur)
    else:
        x = (t + 0.5) / dur
        w = np.maximum(np.where(x < pos, x / pos, (1 - x) / (1 - pos)), 0.05)
    base = w / w.sum() * total
    zonas = np.array([base * f for f in f_zonas])
    dias = list(previa5 * PESOS_DIAS)
    q24 = max(q0 * (1 - tend / 100.0), 0.0)
    with CERROJO:
        W0 = MODELO.humedad_acumulada(dias) if p.get("humedad_auto") else numero(p, "humedad_mm", 60, 0, 300)
        lluvia, q, coefs = MODELO.simular_zonas(zonas, q0, dias, q_hace_24h=q24, humedad_mm=W0, hist_zonas=None, horas_extra=72)
        n = len(q)
        ia = np.concatenate([zonas.mean(axis=0), np.zeros(n - dur)])
        # estado de humedad y de lluvia previa hora a hora (igual que dentro de simular_zonas)
        previa_t, W_t = np.zeros(n), np.zeros(n)
        pv, W = MODELO.lluvia_previa_ponderada(dias), W0
        e_w = np.exp(-1.0 / (24.0 * MODELO.hum_tau))
        for k in range(n):
            previa_t[k], W_t[k] = pv, W
            pv, W = MODELO.beta * pv + ia[k], W * e_w + ia[k]
        G_t = np.array([MODELO.grado_recarga(w_, max(q0, 0.05)) for w_ in W_t])
        hora = int(numero(p, "hora", -1, -1, n - 1))
        if hora < 0 or hora >= n:
            hora = int(np.argmax(ia[:dur])) if total > 0 else 0
        zona = int(np.argmax(zonas[:, min(hora, dur - 1)])) if hora < dur else 0
        lluvia_zona = float(zonas[zona, hora]) if hora < dur else 0.0
        tendencia = MODELO.tendencia_pct(max(q0, 0.05), q24)             # la del inicio
        q_m1, t_m1 = MODELO.entradas_caudal(q, q0, q24)                  # lo que ve M1 en cada hora: con realimentación, lo ya simulado
        det = detalle_difuso(lluvia_zona, previa_t[hora], q_m1[hora], t_m1[hora])
        det.update(hora=hora, zona=("cabecera", "tramo medio", "final de cuenca")[zona], previa=float(previa_t[hora]), humedad=float(W_t[hora]), G=float(G_t[hora]),
                   C_final=float(min(1.0, MODELO.escala_c * det["C_difuso"] * G_t[hora])), escala_c=MODELO.escala_c)
        m3 = AlertaDifusa(MODELO.alerta_cfg).evaluar(q, q0, list(range(n)))
    superados = [nom for nom, (v, _) in UMBRALES.items() if q.max() >= v]
    peso = (coefs * lluvia).sum() / lluvia.sum() if lluvia.sum() > 0 else 0.0
    return limpio(dict(t=np.arange(n), lluvia=lluvia, q=q, C=coefs, humedad=W_t, G=G_t,
                       resumen=dict(pico=q.max(), hora_pico=int(np.argmax(q)), lluvia_total=lluvia.sum(), C_medio=peso, q0=q0, tendencia=tendencia, humedad0=W0,
                                    aviso_chms=superados[-1] if superados else None, dur=dur),
                       m3=m3, inspector=det))


# ------------------------------------------------------------------ AHORA (pestaña 1)
def ultima_emision():
    if os.path.exists(panel.RUTA_ULTIMA):                     # la más reciente, aunque no entrara en el registro por estar a menos de una hora de otra
        df = pd.read_csv(panel.RUTA_ULTIMA, parse_dates=["fecha"])
        return datetime.strptime(str(df.emitida.iloc[0]), "%Y-%m-%d %H:%M"), df.drop(columns="emitida")
    rutas = sorted(glob.glob(os.path.join(panel.CARPETA_PREV, "prev_*.csv")))
    if not rutas:
        return None, None
    m = re.match(r"prev_(\d{8}_\d{4})", os.path.basename(rutas[-1]))
    return datetime.strptime(m.group(1), "%Y%m%d_%H%M"), pd.read_csv(rutas[-1], parse_dates=["fecha"])


def estado_actual():
    emitida, prev = ultima_emision()
    if emitida is None:
        return dict(hay=False)
    archivo = pd.read_csv(RUTA_ARCHIVO, index_col=0, parse_dates=True)
    obs_q = archivo.A031_ACQRIO1.resample("h", label="right", closed="right").mean().dropna()
    antes = obs_q.loc[:pd.Timestamp(emitida)]
    q0 = float(antes.iloc[-1]) if len(antes) else float(obs_q.iloc[-1])
    ultimo = obs_q.index.max()
    obs = obs_q.loc[ultimo - pd.Timedelta(hours=72):]
    q24 = float(antes.iloc[-25]) if len(antes) > 25 else None
    previas = panel.cargar_previas(emitida)
    with CERROJO:
        m3 = AlertaDifusa(MODELO.alerta_cfg).evaluar(prev.q.values, q0, list(prev.fecha))
    v3, n3 = panel.verificacion_m3(obs_q)
    n_pend, desde_pend = panel.pendientes_m3(obs_q)
    i = int(np.argmax(prev.q.values))
    superados = [nom for nom, (v, _) in UMBRALES.items() if prev.q.max() >= v]
    return limpio(dict(hay=True, en_vivo=getattr(fuentes, "LECTURA_EN_VIVO", True), emitida=emitida, ultimo_dato=ultimo, q0=q0, q24=q24, antiguedad_h=(datetime.now() - emitida).total_seconds() / 3600,
                       prevision=dict(fecha=list(prev.fecha), q=prev.q.values, lluvia=prev.lluvia.values),
                       observado=dict(fecha=list(obs.index), q=obs.values),
                       anteriores=[dict(emitida=e, fecha=list(p.index), q=p.q.values) for e, p in previas if len(p)],
                       pico=dict(q=prev.q.values[i], cuando=prev.fecha.iloc[i]), lluvia_total=prev.lluvia.sum(),
                       m3=m3, aviso_chms=superados[-1] if superados else None, umbrales_chms={n: v for n, (v, _) in UMBRALES.items()},
                       verificacion=dict(filas=v3, n=n3, pendientes=n_pend, desde=desde_pend), refresco=REFRESCO))


def refrescar():
    """Lee el SAIH y la previsión, simula, guarda la emisión y la registra en el M3 (lo hace panel.ejecutar; tarda 1-3 minutos)."""
    REFRESCO.update(estado="en curso", mensaje="Leyendo el SAIH (navegador en segundo plano) y la previsión de lluvia...", inicio=time.time(), fin=None)
    salida = io.StringIO()
    try:
        with contextlib.redirect_stdout(salida):
            panel.ejecutar(abrir=False)
        REFRESCO.update(estado="ok", mensaje=(salida.getvalue().strip().splitlines() or ["Actualizado."])[-1][:300], fin=time.time())
    except SystemExit as e:
        REFRESCO.update(estado="error", mensaje=str(e.code)[:300], fin=time.time())
    except Exception as e:                       # noqa: BLE001
        traceback.print_exc()
        REFRESCO.update(estado="error", mensaje=f"{type(e).__name__}: {e}"[:300], fin=time.time())


# ------------------------------------------------------------------ DATOS Y LÍMITES (pestaña 5)
def resumen_datos():
    ruta = os.path.join(AQUI, "datos", "datos_horarios.csv")
    d = pd.read_csv(ruta, index_col=0, parse_dates=True)
    q = d.q
    wy = np.where(d.index.month >= 9, d.index.year + 1, d.index.year)
    mx = q.groupby(wy).max()
    mx = mx[(mx.index >= 2017) & (mx.index <= 2026)]
    from scipy import stats
    loc, sc = stats.gumbel_r.fit(mx.values)
    retorno = {f"T{T}": float(stats.gumbel_r.ppf(1 - 1 / T, loc, sc)) for T in (2, 5, 10, 25, 50, 100)}
    return limpio(dict(horas=len(d), desde=d.index[0], hasta=d.index[-1], huecos=int((d.index.to_series().diff().dropna() != pd.Timedelta(hours=1)).sum()),
                       percentiles={f"p{k}": float(q.quantile(k / 100)) for k in (50, 90, 95, 99)}, maximo=float(q.max()), maximos_anuales=mx.to_dict(), retorno=retorno,
                       horas_sobre_oficial=int((q >= UMBRALES["Amarillo"][0]).sum()), umbrales_chms={n: v for n, (v, _) in UMBRALES.items()}))


def validacion():
    with open(os.path.join(WEB, "datos_validacion.json"), encoding="utf-8") as f:
        return json.load(f)


# ------------------------------------------------------------------ SERVIDOR
TIPOS = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8", ".js": "application/javascript; charset=utf-8", ".json": "application/json; charset=utf-8"}
CACHE = {}


def leer_bytes(ruta):
    with open(ruta, "rb") as f:
        return f.read()


class Manejador(BaseHTTPRequestHandler):
    server_version = "LorApp/1.0"

    def log_message(self, fmt, *args):             # silencio salvo errores
        if args and str(args[1]).startswith(("4", "5")):
            sys.stderr.write("  [%s] %s\n" % (self.log_date_time_string(), fmt % args))

    def _enviar(self, codigo, cuerpo, tipo="application/json; charset=utf-8", cache=False):
        if isinstance(cuerpo, str):
            cuerpo = cuerpo.encode("utf-8")
        self.send_response(codigo)
        self.send_header("Content-Type", tipo)
        self.send_header("Content-Length", str(len(cuerpo)))
        self.send_header("Cache-Control", "max-age=3600" if cache else "no-store")
        self.end_headers()
        self.wfile.write(cuerpo)

    def _json(self, obj, codigo=200):
        self._enviar(codigo, json.dumps(obj, ensure_ascii=False, allow_nan=False))

    def do_GET(self):
        ruta = urlparse(self.path).path
        try:
            if ruta in ("/", "/index.html"):
                return self._enviar(200, leer_bytes(os.path.join(WEB, "index.html")), TIPOS[".html"])
            if ruta == "/plotly.js":
                if "plotly" not in CACHE:
                    CACHE["plotly"] = get_plotlyjs()
                return self._enviar(200, CACHE["plotly"], TIPOS[".js"], cache=True)
            if ruta in ("/estilo.css", "/app.js"):
                return self._enviar(200, leer_bytes(os.path.join(WEB, ruta[1:])), TIPOS[os.path.splitext(ruta)[1]])
            if ruta == "/favicon.ico":
                return self._enviar(204, b"", "image/x-icon")
            if ruta == "/api/difuso":
                CACHE.setdefault("difuso", definicion_difusa())
                return self._json(CACHE["difuso"])
            if ruta == "/api/estado":
                return self._json(estado_actual())
            if ruta == "/api/refresco":
                return self._json(REFRESCO)
            if ruta == "/api/validacion":
                return self._json(validacion())
            if ruta == "/api/datos":
                CACHE.setdefault("datos", resumen_datos())
                return self._json(CACHE["datos"])
            self._enviar(404, "no encontrado", "text/plain; charset=utf-8")
        except Exception as e:                     # noqa: BLE001
            traceback.print_exc()
            self._json(dict(error=f"{type(e).__name__}: {e}"), 500)

    def do_POST(self):
        ruta = urlparse(self.path).path
        try:
            largo = int(self.headers.get("Content-Length", 0))
            cuerpo = json.loads(self.rfile.read(largo) or b"{}")
            if ruta == "/api/simular":
                return self._json(simular(cuerpo))
            if ruta == "/api/refrescar":
                if REFRESCO["estado"] != "en curso":
                    threading.Thread(target=refrescar, daemon=True).start()
                return self._json(REFRESCO)
            self._enviar(404, "no encontrado", "text/plain; charset=utf-8")
        except Exception as e:                     # noqa: BLE001
            traceback.print_exc()
            self._json(dict(error=f"{type(e).__name__}: {e}"), 500)


def precalentar():
    """Evalúa el difuso en escenarios típicos para que el simulador responda al instante la primera vez (el sistema guarda cada resultado)."""
    for p in ({}, dict(lluvia_mm=80, duracion_h=12, q0=2, lluvia_previa_mm=0, humedad_mm=10), dict(lluvia_mm=80, duracion_h=12, q0=25, lluvia_previa_mm=60, humedad_mm=150, tendencia=10),
              dict(lluvia_mm=110, duracion_h=96, forma="uniforme", q0=2.1, lluvia_previa_mm=5, humedad_mm=25), dict(lluvia_mm=200, duracion_h=24, pico_pos=0.5, q0=60, lluvia_previa_mm=100, humedad_mm=200, tendencia=30)):
        try:
            simular(p)
        except Exception:                                 # noqa: BLE001
            pass


def main():
    puerto = int(sys.argv[sys.argv.index("--puerto") + 1]) if "--puerto" in sys.argv else 8765
    servidor = ThreadingHTTPServer(("127.0.0.1", puerto), Manejador)
    url = f"http://127.0.0.1:{puerto}"
    print(f"Aplicación del río Lor en {url}  (Ctrl+C para cerrar; solo accesible desde este equipo)")
    threading.Thread(target=precalentar, daemon=True).start()
    if "--no-abrir" not in sys.argv:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        print("\nCerrado.")


if __name__ == "__main__":
    main()

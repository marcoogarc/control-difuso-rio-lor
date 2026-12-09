"""
Fuentes de datos del sistema (entrada en tiempo real) - Río Lor en Parada.

  1. Tres estaciones pluviométricas del SAIH en la cuenca (P018, M035, A031), un tercio del área cada una.
  2. Previsión de lluvia horaria: Open-Meteo (modelo ICON-EU), una llamada para todas las estaciones.
  3. Caudal en Parada (cada 15 min) y lluvia horaria de las 3 estaciones desde el portal SAIH de la CHMS, con Playwright
     (opcional; sin él la aplicación enseña la última previsión guardada y los datos archivados en datos/saih_lor.csv).

Probado contra los servicios reales (oct-2026). Si algo falla, el sistema sigue funcionando
con entrada manual (ver selectores.py).
Ejecutado directamente (python fuentes.py) añade las últimas 4 semanas del SAIH a datos/saih_lor.csv (caudal y lluvia de las 3 estaciones).
"""
import json
import os
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np


class ErrorFuente(Exception):
    """No se pudo obtener o interpretar un dato externo."""


# ------------------------------------------------------------------ ESTACIONES PLUVIOMÉTRICAS
@dataclass(frozen=True)
class EstacionPluvio:
    nombre: str
    lat: float
    lon: float
    peso: float    # fracción del área de cuenca que representa (la suma de pesos debe ser 1)
    codigo: str    # código de la estación en el SAIH de la CHMS


# Tres pluviómetros SAIH de la cuenca del Lor, un tercio del área cada uno.
# Coordenadas de la ficha de cada estación en el SAIH (UTM ETRS89 huso 29, X / Y / Z),
# convertidas a WGS84 con utm_a_latlon():
#   P018 Vega de Brañas (cabecera, Pedrafita do Cebreiro, límite con León)  661723,75 / 4725258,24 / 1147 m
#   M035 Folgoso do Courel (tramo medio)                                   647675,00 / 4717027,00 / 633 m
#   A031 Río Lor en Parada (final de cuenca, también aforo de caudal)      635882,67 / 4702397,62 / 230,6 m
ESTACIONES = [
    EstacionPluvio("Vega de Brañas (cabecera)", 42.66280, -7.02665, 1 / 3, "P018"),
    EstacionPluvio("Folgoso do Courel (tramo medio)", 42.59153, -7.20012, 1 / 3, "M035"),
    EstacionPluvio("Parada (final de cuenca)", 42.46201, -7.34727, 1 / 3, "A031"),
]
# Mejora posible: sustituir los tercios por pesos de polígonos de Thiessen (área real de cada estación).


def utm_a_latlon(huso, x, y):
    """UTM ETRS89 (huso 29 o 30) -> (lat, lon) WGS84. Requiere pyproj."""
    from pyproj import Transformer
    epsg = {29: 25829, 30: 25830}[huso]
    lon, lat = Transformer.from_crs(epsg, 4326, always_xy=True).transform(x, y)
    return lat, lon


def validar_pesos(estaciones):
    s = sum(e.peso for e in estaciones)
    if abs(s - 1.0) > 1e-6:
        raise ValueError(f"Los pesos de las estaciones suman {s:.4f}, deben sumar 1")


def lluvia_areal(series_por_estacion, estaciones=ESTACIONES):
    """Lluvia media sobre la cuenca = suma ponderada de las series (mm/h) de cada estación."""
    validar_pesos(estaciones)
    return sum(e.peso * np.asarray(series_por_estacion[e.nombre], float) for e in estaciones)


# ------------------------------------------------------------------ PREVISIÓN DE LLUVIA (Open-Meteo)
URL_OPEN_METEO = "https://api.open-meteo.com/v1/forecast"


def _extraer_precipitacion(respuesta, ahora_utc=None):
    """De una respuesta de Open-Meteo, devuelve (horas UTC, lista de arrays mm/h, una por estación)
    desde la primera hora futura hasta el final del modelo (las horas sin dato del final se descartan).
    La precipitación de cada hora es la suma de la hora anterior."""
    ahora = (ahora_utc or datetime.now(timezone.utc)).replace(tzinfo=None)
    if isinstance(respuesta, dict):
        respuesta = [respuesta]
    tiempos, salida = None, []
    for r in respuesta:
        h = r["hourly"]
        valores = h.get("precipitation") or h.get("precipitation_icon_eu")
        if valores is None:
            raise ErrorFuente("La respuesta no contiene 'precipitation'")
        t = [datetime.fromisoformat(x) for x in h["time"]]
        inicio = next((i for i, x in enumerate(t) if x > ahora), None)
        fin = max((i for i, v in enumerate(valores) if v is not None), default=-1) + 1
        if inicio is None or fin <= inicio:
            raise ErrorFuente("La previsión no cubre horas futuras")
        tiempos = t[inicio:fin] if tiempos is None or fin - inicio < len(tiempos) else tiempos
        salida.append(np.array([0.0 if v is None else float(v) for v in valores[inicio:fin]]))
    n = len(tiempos)
    return tiempos, [a[:n] for a in salida]


def prevision_lluvia_horaria(estaciones=ESTACIONES, modelo="icon_eu", timeout=20):
    """DataFrame mm/h (índice: hora UTC en que acaba cada hora; una columna por estación) desde la
    próxima hora hasta el final del modelo. ICON-EU llega a unas 120-140 h (5-6 días)."""
    import pandas as pd
    params = {
        "latitude": ",".join(str(e.lat) for e in estaciones),
        "longitude": ",".join(str(e.lon) for e in estaciones),
        "hourly": "precipitation",
        "models": modelo,
        "timezone": "UTC",
        "forecast_days": 16,          # se pide de más; se recorta donde el modelo deja de dar datos
    }
    url = URL_OPEN_METEO + "?" + urllib.parse.urlencode(params, safe=",")
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            datos = json.loads(r.read().decode("utf-8"))
    except Exception as exc:
        raise ErrorFuente(f"Open-Meteo no disponible: {exc}") from exc
    tiempos, series = _extraer_precipitacion(datos)
    return pd.DataFrame({e.nombre: s for e, s in zip(estaciones, series)},
                        index=pd.DatetimeIndex(tiempos, tz="UTC"))


def prevision_lluvia(estaciones=ESTACIONES, horas=48, modelo="icon_eu", timeout=20):
    """{nombre_estacion: array mm/h} para las próximas `horas`."""
    df = prevision_lluvia_horaria(estaciones, modelo, timeout)
    return {e.nombre: df[e.nombre].values[:horas] for e in estaciones}


def prevision_lluvia_areal(estaciones=ESTACIONES, horas=48):
    """Previsión horaria de lluvia sobre toda la cuenca (mm/h), ponderando estaciones."""
    return lluvia_areal(prevision_lluvia(estaciones, horas), estaciones)


def prevision_diaria(prev, estaciones=ESTACIONES, zona="Europe/Madrid"):
    """Lluvia prevista acumulada por día (hora local) y estación, con la media areal ('cuenca')
    y si el día está completo (24 h de previsión)."""
    local = prev.tz_convert(zona)
    dia = (local.index - np.timedelta64(1, "h")).date          # cada valor es la lluvia de la hora anterior
    tabla = local.groupby(dia).sum()
    tabla["cuenca"] = sum(e.peso * tabla[e.nombre] for e in estaciones)
    tabla["completo"] = local.groupby(dia).size() >= 23     # 23-25 h los días de cambio de hora
    return tabla


# ------------------------------------------------------------------ CAUDAL Y LLUVIA OBSERVADOS (SAIH de la CHMS)
# El portal SAIH no tiene API: los datos están en tablas HTML ("Datos numéricos" de cada señal),
# un valor cada 15 min, de la semana actual (historia:0) y las 3 anteriores (historia:1..3); más atrás no sirve nada.
# Cambio del portal (9-dic-2026): el periodo va en la ruta (".../tag:A031_ACQRIO1/historia:1"). La forma antigua
# "&historia=1" ya no da error: devuelve siempre la semana actual, así que solo se leía una semana sin avisar.
# El portal rechaza a los clientes automáticos por su identificación (curl, Python y Chromium sin ventana
# entran en un bucle de redirecciones), así que se usa un Chromium real CON ventana mediante Playwright,
# sin falsear nada. Para no molestar, la ventana se abre en una pantalla virtual Xvfb si está instalada
# (sudo apt install xvfb: totalmente invisible) o, si no, se minimiza nada más abrirse. Requiere:
#     pip install playwright lxml  &&  python -m playwright install chromium
# El histórico largo solo se obtiene con el formulario "Datos históricos > Solicitud de datos" del portal.
URL_SAIH = "https://saih.chminosil.es/index.php"
try:                            # sin Playwright no hay lectura en vivo: la aplicación lo dice y trabaja con lo archivado
    import importlib.util
    LECTURA_EN_VIVO = importlib.util.find_spec("playwright") is not None
except (ImportError, ValueError):
    LECTURA_EN_VIVO = False
TAG_CAUDAL = "A031_ACQRIO1"     # caudal del río Lor en Parada (m³/s)
# Lluvia: señal ACPA01H (acumulada de la última hora) leída en las horas en punto = mm de esa hora.
# Está en los tres pluviómetros y no pierde lluvia: AIPCINC en
# M035 es cincominutal y la tabla solo muestra un valor cada 15 min (en oct-2026 daba 7,5 mm frente a 20,9).
SUFIJO_LLUVIA = "_ACPA01H"
SEMANAS_SAIH = 4
PAUSA_S = 2                     # segundos entre páginas, para no cargar el servidor
RUTA_ARCHIVO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datos", "saih_lor.csv")


def tags_saih(estaciones=ESTACIONES):
    return (TAG_CAUDAL,) + tuple(e.codigo + SUFIJO_LLUVIA for e in estaciones)


def _tabla_saih(html):
    """Serie (fecha -> valor) de la tabla de 'Datos numéricos', o None si la página no trae datos."""
    import io
    import pandas as pd
    # se busca la tabla por sus cabeceras y no por su posición: el portal añade y quita tablas de avisos
    t = next((x for x in pd.read_html(io.StringIO(html), decimal=",", thousands=".")
              if {"Fecha", "Valor"} <= set(map(str, x.columns))), None)
    if t is None or t.empty:
        return None
    valores = pd.to_numeric(t["Valor"], errors="coerce")       # el portal escribe "ND" cuando falta el dato
    return pd.Series(valores.values, index=pd.to_datetime(t["Fecha"], format="%d/%m/%Y %H:%M")).dropna()


class _PantallaVirtual:
    """Arranca Xvfb en un número de pantalla libre si está instalado; si no, display = None."""
    def __init__(self):
        import shutil
        import subprocess
        self.proc, self.display = None, None
        if not shutil.which("Xvfb"):
            return
        for n in range(99, 120):
            if not os.path.exists(f"/tmp/.X11-unix/X{n}"):
                self.proc = subprocess.Popen(["Xvfb", f":{n}", "-screen", "0", "1280x800x24", "-nolisten", "tcp"],
                                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                self.display = f":{n}"
                break

    def cerrar(self):
        if self.proc:
            self.proc.terminate()
            self.proc.wait()


def _abrir_navegador(p, pantalla):
    """Chromium con ventana (el SAIH rechaza el modo sin ventana) que no se ve: en la pantalla virtual
    o, sin ella, minimizado. Se fuerza X11 porque en Wayland no se puede minimizar desde el programa."""
    if pantalla.display:
        env = {k: v for k, v in os.environ.items() if k != "WAYLAND_DISPLAY"}
        env["DISPLAY"] = pantalla.display
        nav = p.chromium.launch(headless=False, env=env, args=["--ozone-platform=x11"])
        return nav, nav.new_page()
    nav = p.chromium.launch(headless=False, args=["--ozone-platform=x11"])
    pg = nav.new_page()
    cdp = pg.context.new_cdp_session(pg)
    ventana = cdp.send("Browser.getWindowForTarget")["windowId"]
    cdp.send("Browser.setWindowBounds", {"windowId": ventana, "bounds": {"windowState": "minimized"}})
    return nav, pg


def leer_saih(tags=tags_saih(), semanas=1, timeout=60):
    """{tag: Serie cada 15 min} de las últimas `semanas` (máx. 4). Hora tal como la publica el SAIH."""
    import time
    import pandas as pd
    pantalla = _PantallaVirtual()
    try:
        from playwright.sync_api import sync_playwright
        salida = {}
        with sync_playwright() as p:
            nav, pg = _abrir_navegador(p, pantalla)
            pg.goto(URL_SAIH, timeout=timeout * 1000)          # abre la sesión
            for tag in tags:
                trozos = []
                for h in range(min(semanas, SEMANAS_SAIH)):
                    time.sleep(PAUSA_S)
                    pg.goto(f"{URL_SAIH}?url=/datos/graficas_numeros/tag:{tag}/historia:{h}", timeout=timeout * 1000)
                    s = _tabla_saih(pg.content())
                    if s is None:
                        break
                    if trozos and s.index.min() >= trozos[-1].index.min():       # no es más antigua: el portal ha vuelto a cambiar
                        raise ErrorFuente(f"el periodo anterior de {tag} devuelve las mismas fechas: ¿ha cambiado el portal?")
                    trozos.append(s)
                if trozos:
                    s = pd.concat(trozos).sort_index()
                    salida[tag] = s[~s.index.duplicated()]
            nav.close()
    except Exception as exc:
        raise ErrorFuente(f"SAIH de la CHMS no disponible: {exc}") from exc
    finally:
        pantalla.cerrar()
    if TAG_CAUDAL in tags and TAG_CAUDAL not in salida:
        raise ErrorFuente("El SAIH no devolvió datos de caudal")
    return salida


def lluvia_horaria_saih(datos, estaciones=ESTACIONES):
    """DataFrame (mm de cada hora, una columna por estación) + columna 'areal' = media ponderada.
    Si a una estación le falta el dato de una hora, la media se hace con las que sí lo tienen."""
    import pandas as pd
    df = pd.DataFrame({e.nombre: datos[e.codigo + SUFIJO_LLUVIA] for e in estaciones
                       if e.codigo + SUFIJO_LLUVIA in datos})
    df = df[df.index.minute == 0]
    if df.empty:
        return df
    pesos = pd.Series({e.nombre: e.peso for e in estaciones})[df.columns]
    df["areal"] = df.mul(pesos).sum(axis=1) / df.notna().mul(pesos).sum(axis=1)
    return df


def estado_cuenca_chms(dias_previos=5, estaciones=ESTACIONES, tau_humedad_d=30.0):
    """(caudal actual, caudal hace 24 h, [lluvia areal de ayer, de anteayer, ...] en mm, fecha del dato,
    humedad acumulada W en mm, días de historia con que se ha calculado, DataFrame con las últimas 48 h) desde el SAIH, o None si falla
    (entonces se piden a mano). Descarga las 4 semanas que publica el portal y las añade al archivo local:
    W se calcula con todo lo archivado, así que mejora cuanto más largo sea el archivo."""
    import pandas as pd
    try:
        archivo = archivar_saih()
    except Exception as exc:
        print(f"  [!] {exc if isinstance(exc, ErrorFuente) else f'SAIH: {exc}'}; se pedirán los datos a mano.")
        return None
    d = {c: archivo[c].dropna() for c in tags_saih(estaciones) if c in archivo}
    q = d[TAG_CAUDAL]
    t = q.index[-1]
    q24 = q.iloc[q.index.get_indexer([t - pd.Timedelta(hours=24)], method="nearest")[0]]
    dias = []
    lluvia = lluvia_horaria_saih(d, estaciones)
    if not lluvia.empty:
        # el dato de las hh:00 es la lluvia de la hora anterior: se asigna al día en que cayó
        diaria = lluvia["areal"].groupby((lluvia.index - pd.Timedelta(hours=1)).normalize()).sum()
        hoy = t.normalize()
        dias = [float(diaria.get(hoy - pd.Timedelta(days=k), 0.0)) for k in range(1, dias_previos + 1)]
    h = lluvia["areal"][:t].dropna() if not lluvia.empty else pd.Series(dtype=float)
    edad_d = np.asarray((t - h.index).total_seconds()) / 86400.0
    humedad = float((h.values * np.exp(-edad_d / tau_humedad_d)).sum())
    # últimas 48 h observadas (caudal medio y lluvia areal de cada hora) para dibujarlas junto a la previsión
    ini = t - pd.Timedelta(hours=48)
    obs = pd.DataFrame({"q": q.resample("h", label="right", closed="right").mean()[ini:t]})
    if not lluvia.empty:
        obs["p"] = lluvia["areal"][ini:t]
        for e in estaciones:                                         # lluvia de cada zona, para el agua que aún está en tránsito
            obs[f"p_{e.codigo}"] = lluvia[e.nombre][ini:t]
    return float(q.iloc[-1]), float(q24), dias, t, humedad, float(edad_d.max()) if len(h) else 0.0, obs


def archivar_saih(ruta=RUTA_ARCHIVO, semanas=SEMANAS_SAIH):
    """Descarga las últimas semanas y las añade (sin duplicar) a un CSV local. Ejecutado al menos
    una vez cada 4 semanas va acumulando un histórico cada 15 min para recalibrar."""
    import pandas as pd
    d = pd.DataFrame(leer_saih(semanas=semanas))
    if os.path.exists(ruta):
        viejo = pd.read_csv(ruta, index_col=0, parse_dates=True)
        d = d.combine_first(viejo)
    d.index.name = "fecha"
    d.sort_index().to_csv(ruta)
    return d


if __name__ == "__main__":
    d = archivar_saih()
    print(f"{RUTA_ARCHIVO}: {len(d)} registros de {d.index.min()} a {d.index.max()}")
    print(d.tail())

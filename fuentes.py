"""
Fuentes de datos del sistema (entrada en tiempo real) - Río Lor en Parada.

  1. Tres estaciones pluviométricas del SAIH en la cuenca (P018, M035, A031), un tercio del área cada una.
  2. Previsión de lluvia horaria: Open-Meteo (modelo ICON-EU), una llamada para todas las estaciones.
  3. Caudal en Parada (cada 15 min) y lluvia horaria de las 3 estaciones: archivo datos/saih_lor.csv, obtenido del portal SAIH de la CHMS.

Sin datos en vivo el sistema sigue funcionando con el archivo o con entrada manual (ver selectores.py).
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
# En esta versión pública los datos observados salen del archivo datos/saih_lor.csv. La lectura automática del portal SAIH no se incluye:
# el portal no tiene API ni está pensado para clientes automáticos. Para trabajar con datos en vivo hay que pedírselos a la CHMS.
LECTURA_EN_VIVO = False
TAG_CAUDAL = "A031_ACQRIO1"     # caudal del río Lor en Parada (m³/s)
SUFIJO_LLUVIA = "_ACPA01H"      # lluvia acumulada de la última hora
SEMANAS_SAIH = 4
RUTA_ARCHIVO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datos", "saih_lor.csv")


def tags_saih(estaciones=ESTACIONES):
    return (TAG_CAUDAL,) + tuple(e.codigo + SUFIJO_LLUVIA for e in estaciones)


def leer_saih(tags=None, semanas=1, timeout=60):
    raise ErrorFuente("La lectura en vivo del SAIH no está incluida en la versión pública")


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
    print("La lectura en vivo del SAIH no está incluida en la versión pública. Datos archivados:", RUTA_ARCHIVO)

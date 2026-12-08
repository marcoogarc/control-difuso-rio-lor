"""Descarga las previsiones históricas de lluvia de ICON-EU (Open-Meteo) en las tres posiciones de los pluviómetros, para hacer un backtest de la cadena
completa con PREVISIÓN y no con lluvia observada. Solo se envían las coordenadas públicas de las estaciones.
 - previous-runs-api: lluvia prevista por el modelo N días antes de cada hora (N = 1..7). Completa desde 2025, casi completa desde ene-2024.
 - historical-forecast-api: mejor estimación de cada hora (primeras horas de cada pasada); sirve de referencia de «lluvia casi observada».
Salida: datos/prevision_historica_icon_eu.csv (UTC; columnas <CODIGO>_dia0, <CODIGO>_dia1 ... <CODIGO>_dia7, hora = acumulado de la hora que TERMINA en ese instante)."""
import os, sys, time
import pandas as pd, requests
AQUI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, AQUI)
from fuentes import ESTACIONES

PREV = "https://previous-runs-api.open-meteo.com/v1/forecast"
HIST = "https://historical-forecast-api.open-meteo.com/v1/forecast"
INI, FIN = pd.Timestamp("2023-01-01"), pd.Timestamp("2026-11-29")


def pedir(url, lat, lon, vars_, a, b):
    for intento in range(4):
        r = requests.get(url, params=dict(latitude=lat, longitude=lon, hourly=vars_, models="icon_eu", start_date=f"{a:%Y-%m-%d}", end_date=f"{b:%Y-%m-%d}", timezone="UTC"), timeout=90)
        if r.status_code == 429:
            time.sleep(20 * (intento + 1)); continue
        r.raise_for_status()
        j = r.json()
        return pd.DataFrame(j["hourly"]).set_index("time"), (j["latitude"], j["longitude"], j["elevation"])
    raise RuntimeError("Open-Meteo limita las consultas; reintentar más tarde")


cols = {}
celdas = {}
for e in ESTACIONES:
    cod = e.codigo
    partes = []
    for ano in range(INI.year, FIN.year + 1):
        a, b = max(INI, pd.Timestamp(f"{ano}-01-01")), min(FIN, pd.Timestamp(f"{ano}-12-31"))
        v1, celda = pedir(PREV, e.lat, e.lon, "precipitation," + ",".join(f"precipitation_previous_day{k}" for k in range(1, 8)), a, b)
        v2, _ = pedir(HIST, e.lat, e.lon, "precipitation", a, b)
        v1 = v1.rename(columns={"precipitation": "dia0_prev", **{f"precipitation_previous_day{k}": f"dia{k}" for k in range(1, 8)}})
        v1["dia0"] = v2["precipitation"]
        partes.append(v1[["dia0", "dia0_prev"] + [f"dia{k}" for k in range(1, 8)]])
        time.sleep(1)
    celdas[cod] = celda
    d = pd.concat(partes)
    for c in d.columns:
        cols[f"{cod}_{c}"] = d[c]
    print(f"{cod} {e.nombre}: celda del modelo lat {celda[0]:.3f} lon {celda[1]:.3f} elevación {celda[2]:.0f} m; filas {len(d)}")
out = pd.DataFrame(cols)
out.index = pd.to_datetime(out.index)
out.index.name = "hora_utc"
out.to_csv(os.path.join(AQUI, "datos", "prevision_historica_icon_eu.csv"), float_format="%.2f")
print("guardado datos/prevision_historica_icon_eu.csv:", out.shape, out.index[0], "->", out.index[-1])
print("no nulos por columna (2025):", out.loc["2025"].notna().sum().to_dict())

"""
Preparación de los datos HORARIOS (o de 5/15 min) de la CHMS para calibrar - Río Lor en Parada.
Uso:  python datos_horarios.py fichero1.xlsx [fichero2.csv ...]
      python datos_horarios.py                  (sin ficheros: usa el archivo del portal, datos/saih_lor.csv)
Escribe datos/datos_horarios.csv (lo lee calibracion_horaria.py) e imprime un control de calidad.

Formato esperado (el de Datos.xlsx): una columna de fecha y una columna por señal, con el código de la
señal en la cabecera (p. ej. "A031_ACQRIO1\\nCaudal ..."). Admite Excel (todas las hojas) y CSV, coma o punto
decimal, "ND" como dato ausente, fecha y hora en columnas separadas y varios ficheros a la vez.
Si las cabeceras no traen el código de la señal, rellenar MAPA_COLUMNAS.

Convenio de salida: una fila por hora; la fila hh:00 es la hora que ACABA a las hh:00
  q        caudal medio de esa hora en Parada (m³/s)
  p_XXXX   lluvia caída en esa hora en cada pluviómetro (mm)
  p_areal  media ponderada de los pluviómetros con dato (mm);  n_est = cuántos tenían dato
Las horas son las del fichero (el portal SAIH publica en hora local).
"""
import os
import re
import sys

import numpy as np
import pandas as pd

from fuentes import ESTACIONES, RUTA_ARCHIVO, TAG_CAUDAL

AQUI = os.path.dirname(os.path.abspath(__file__))
RUTA_HORARIOS = os.path.join(AQUI, "datos", "datos_horarios.csv")
RUTA_DIARIOS = os.path.join(AQUI, "datos", "Datos.xlsx")

# Si las cabeceras del fichero no traen el código de la señal, indicar aquí {cabecera exacta: señal}, p. ej.
# {"Caudal Parada": "A031_ACQRIO1", "Lluvia Vega de Brañas": "P018_ACPA01H"}
MAPA_COLUMNAS = {}

PATRON_TAG = re.compile(r"([A-Z]\d{3})_([A-Z0-9]{5,8})")
LLUVIA_MAX_H = 100.0        # mm en una hora: por encima se considera error del sensor
HUECO_CAUDAL_H = 3          # huecos de caudal de hasta estas horas se interpolan
MIN_ANIOS = 2.0             # por debajo, los datos solo sirven para probar el procedimiento


class ErrorDatos(Exception):
    """El fichero no se puede interpretar."""


# ------------------------------------------------------------------ LECTURA
def _numero(col):
    if pd.api.types.is_numeric_dtype(col):
        return col.astype(float)
    s = col.astype(str).str.strip()
    ambos = s.str.contains(",", regex=False) & s.str.contains(".", regex=False)      # 1.234,5
    s = s.where(~ambos, s.str.replace(".", "", regex=False))
    return pd.to_numeric(s.str.replace(",", ".", regex=False), errors="coerce")      # "ND", "-", "" -> NaN


def _a_fecha(s):
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    t = s.astype(str).str.strip()
    iso = t.str.match(r"\d{4}-\d{2}-\d{2}").mean() > 0.5
    return pd.to_datetime(t, dayfirst=not iso, errors="coerce", format="ISO8601" if iso else "mixed")


def _cabecera(tabla):
    """Si la cabecera real no está en la primera fila (títulos encima), la busca en las 15 primeras."""
    es_cab = lambda vals: any(PATRON_TAG.search(str(v)) or str(v) in MAPA_COLUMNAS for v in vals)
    if es_cab(tabla.columns):
        return tabla
    for i in range(min(15, len(tabla))):
        if es_cab(tabla.iloc[i].values):
            nueva = tabla.iloc[i + 1:].copy()
            nueva.columns = [str(v) for v in tabla.iloc[i].values]
            return nueva
    return tabla


def _series(tabla):
    """[(señal, descripción de la cabecera, Serie fecha -> valor)] de una tabla ancha."""
    tabla = _cabecera(tabla.dropna(how="all"))
    cols = list(tabla.columns)
    es_tag = lambda c: MAPA_COLUMNAS.get(str(c)) or (PATRON_TAG.search(str(c)) and PATRON_TAG.search(str(c)).group(0))
    cf = next((c for c in cols if not es_tag(c) and re.search("fecha|date", str(c), re.I)), cols[0])
    ch = next((c for c in cols if c != cf and not es_tag(c) and re.match(r"\s*(hora|time)", str(c), re.I)), None)
    fecha = _a_fecha(tabla[cf])
    if ch is not None:
        h = tabla[ch].astype(str).str.strip().str.extract(r"(\d{1,2}:\d{2}(?::\d{2})?)")[0]
        h = h.where(h.str.count(":") == 2, h + ":00")
        fecha = fecha.dt.normalize() + pd.to_timedelta(h)
    salida = []
    for c in cols:
        tag = es_tag(c)
        if not tag or c in (cf, ch):
            continue
        s = pd.Series(_numero(tabla[c]).values, index=pd.DatetimeIndex(fecha))
        s = s[s.index.notna()].sort_index()
        if s.notna().any():
            salida.append((tag, " ".join(str(c).split()), s))
    return salida


def leer_fichero(ruta):
    if ruta.lower().endswith((".xlsx", ".xlsm", ".xls")):
        tablas = list(pd.read_excel(ruta, sheet_name=None).values())
    else:
        for cod in ("utf-8-sig", "latin-1"):
            try:
                tablas = [pd.read_csv(ruta, sep=None, engine="python", dtype=str, encoding=cod)]
                break
            except UnicodeDecodeError:
                continue
    series = [x for t in tablas if len(t) for x in _series(t)]
    if not series:
        cab = [str(c)[:40] for t in tablas for c in t.columns][:12]
        raise ErrorDatos(f"{os.path.basename(ruta)}: ninguna cabecera contiene un código de señal (p. ej. A031_ACQRIO1). "
                         f"Cabeceras encontradas: {cab}. Rellenar MAPA_COLUMNAS en datos_horarios.py.")
    return series


# ------------------------------------------------------------------ PASO A HORARIO
def _resolucion_min(s):
    d = s.dropna().index.to_series().diff().dt.total_seconds().div(60)
    return float(d.median()) if len(d) > 1 else float("nan")


def _a_horario(s, lluvia, acumulada_1h):
    """Serie a paso horario con la etiqueta al final de la hora."""
    res = _resolucion_min(s)
    if lluvia and acumulada_1h and res < 55:
        return s[(s.index.minute == 0) & (s.index.second == 0)]       # la acumulada de la última hora, leída en punto
    r = s.resample("h", label="right", closed="right")
    return r.sum(min_count=1) if lluvia else r.mean()


def preparar(rutas):
    """(DataFrame horario, notas del control de calidad) a partir de uno o varios ficheros."""
    notas, por_tag = [], {}
    for ruta in rutas:
        for tag, desc, s in leer_fichero(ruta):
            por_tag.setdefault(tag, []).append((desc, s))
    senales = {}
    for tag, lista in por_tag.items():
        s = pd.concat([x[1] for x in lista]).dropna()
        dup = int(s.index.duplicated().sum())
        if dup:
            notas.append(f"{tag}: {dup} instantes repetidos (entre ficheros o por el cambio de hora); se promedian.")
            s = s.groupby(level=0).mean()
        senales[tag] = (lista[0][0], s.sort_index())

    def horaria(tag, lluvia):
        desc, s = senales[tag]
        res = _resolucion_min(s)
        if not res < 1380:
            notas.append(f"{tag}: resolución diaria ({res:.0f} min); no sirve para calibrar a escala horaria y se ignora.")
            return None
        acum = "ACPA01H" in tag or bool(re.search(r"[uú]ltima hora|1 ?h\b", desc, re.I))
        notas.append(f"{tag}: {len(s)} datos cada {res:.0f} min, de {s.index[0]:%d/%m/%Y} a {s.index[-1]:%d/%m/%Y}"
                     + (f" -> {'valor en punto' if acum and res < 55 else 'suma horaria'}" if lluvia else " -> media horaria"))
        return _a_horario(s, lluvia, acum)

    if TAG_CAUDAL not in senales:
        raise ErrorDatos(f"Falta el caudal ({TAG_CAUDAL}). Señales encontradas: {sorted(senales)}")
    cols = {"q": horaria(TAG_CAUDAL, False)}
    if cols["q"] is None:
        raise ErrorDatos("El caudal es diario: hacen falta datos horarios o de mayor resolución.")
    for e in ESTACIONES:
        cand = [t for t in senales if t.startswith(e.codigo + "_") and not re.search("ACPA(12|24)H", t)
                and (re.search("ACPA01H|AIPC", t) or re.search("precip|lluvia", senales[t][0], re.I))]
        serie = None
        for tag in sorted(cand, key=lambda t: "ACPA01H" not in t):       # la acumulada horaria primero; las demás rellenan lo que falte
            h = horaria(tag, True)
            if h is not None:
                serie = h if serie is None else serie.combine_first(h)
        if serie is not None:
            cols[f"p_{e.codigo}"] = serie
        else:
            notas.append(f"SIN LLUVIA de {e.codigo} ({e.nombre}): la media de la cuenca se hará con el resto.")
    usadas = {TAG_CAUDAL} | {t for t in senales if any(n.startswith(f"{t}:") and "->" in n for n in notas)}
    otras = sorted(set(senales) - usadas)
    if otras:
        notas.append(f"Señales no usadas: {', '.join(otras)}")

    d = pd.DataFrame(cols)
    fin = senales[TAG_CAUDAL][1].index[-1].floor("h")                              # sin la última hora, incompleta
    d = d.reindex(pd.date_range(d.index.min().ceil("h"), min(fin, d.index.max()), freq="h"))
    pl = [c for c in d.columns if c.startswith("p_")]
    if not pl:
        raise ErrorDatos("No hay lluvia horaria de ninguno de los tres pluviómetros.")

    # --- control de calidad
    malos = int((d.q <= 0).sum())
    d.loc[d.q <= 0, "q"] = np.nan
    for c in pl:
        m = (d[c] < 0) | (d[c] > LLUVIA_MAX_H)
        malos += int(m.sum())
        d.loc[m, c] = np.nan
    if malos:
        notas.append(f"{malos} valores imposibles descartados (caudal <= 0, lluvia negativa o > {LLUVIA_MAX_H:g} mm/h).")
    antes = int(d.q.isna().sum())
    d["q"] = d.q.interpolate(limit=HUECO_CAUDAL_H, limit_area="inside")
    if antes - int(d.q.isna().sum()):
        notas.append(f"{antes - int(d.q.isna().sum())} horas de caudal interpoladas (huecos de hasta {HUECO_CAUDAL_H} h).")

    pesos = pd.Series({f"p_{e.codigo}": e.peso for e in ESTACIONES})[pl]
    d["p_areal"] = d[pl].mul(pesos).sum(axis=1, min_count=1) / d[pl].notna().mul(pesos).sum(axis=1).replace(0, np.nan)
    d["n_est"] = d[pl].notna().sum(axis=1)
    d.index.name = "fecha"
    return d, notas


# ------------------------------------------------------------------ INFORME DE CALIDAD
def _hueco_max(s):
    falta = s.isna()
    return int(falta.groupby((~falta).cumsum()).sum().max()) if falta.any() else 0


def contraste_diario(d, ruta=RUTA_DIARIOS):
    """Compara con la serie diaria de la CHMS para comprobar la agregación y averiguar dónde corta el día."""
    if not os.path.exists(ruta):
        return []
    from calibracion import cargar_datos
    dia = cargar_datos(ruta)
    lineas = []
    for col, ref, agrega, nombre in (("q", dia.q, "mean", "caudal"), ("p_A031", dia.p, "sum", "lluvia de Parada")):
        if col not in d:
            continue
        mejor = None
        for h in range(24):                                   # día = 24 h que empiezan a las h:00
            clave = (d.index - pd.Timedelta(hours=h + 1)).floor("D")
            g = d[col].groupby(clave).agg([agrega, "count"])
            x = pd.DataFrame({"h": g.loc[g["count"] >= 23, agrega], "d": ref}).dropna()
            if len(x) < 30:
                break
            r = float(np.corrcoef(x.h, x.d)[0, 1])
            if mejor is None or r > mejor[0]:
                mejor = (r, h, len(x), float(x.h.sum() / x.d.sum()))
        if mejor:
            r, h, n, coc = mejor
            aviso = "" if r > 0.98 and 0.95 < coc < 1.05 else "   <-- REVISAR: no coincide con la serie diaria"
            lineas.append(f"  {nombre}: correlación {r:.3f} y cociente de totales {coc:.2f} en {n} días, con el día "
                          f"empezando a las {h:02d}:00{aviso}")
    return lineas or ["  (menos de 30 días en común con Datos.xlsx: sin contraste)"]


def informe(d, notas):
    anios = (d.index[-1] - d.index[0]).days / 365.25
    print(f"\nPeriodo: {d.index[0]:%d/%m/%Y %H:%M} a {d.index[-1]:%d/%m/%Y %H:%M}  ({len(d)} horas, {anios:.1f} años)")
    for n in notas:
        print("  -", n)
    print(f"\n{'columna':10s}{'con dato':>10s}{'hueco máx':>11s}{'media':>9s}{'máximo':>9s}")
    for c in [c for c in d.columns if c != "n_est"]:
        print(f"{c:10s}{d[c].notna().mean():10.1%}{_hueco_max(d[c]):9d} h{d[c].mean():9.2f}{d[c].max():9.1f}")
    pl = [c for c in d.columns if c.startswith("p_")]
    if anios > 1:
        print("\nLluvia anual (mm) por pluviómetro; un año muy por debajo de los otros delata un sensor parado:")
        print(d[pl].groupby(d.index.year).sum().round(0).astype(int).to_string())
    print("\nContraste con la serie diaria (Datos.xlsx):")
    for linea in contraste_diario(d):
        print(linea)
    util = d.q.notna() & (d.n_est > 0)
    apto = anios >= MIN_ANIOS and util.mean() > 0.7
    print(f"\nHoras con caudal y alguna lluvia: {util.mean():.1%}.  "
          + ("APTO para calibrar." if apto else f"NO apto para calibrar (menos de {MIN_ANIOS:g} años o demasiados huecos): "
             "solo sirve para probar el procedimiento."))
    return apto


if __name__ == "__main__":
    args = sys.argv[1:]
    salida = RUTA_HORARIOS
    if "--salida" in args:                                  # python datos_horarios.py f1 f2 --salida otro.csv
        k = args.index("--salida")
        salida = args[k + 1]
        del args[k:k + 2]
    rutas = args or [RUTA_ARCHIVO]
    try:
        datos, notas = preparar(rutas)
    except ErrorDatos as exc:
        sys.exit(f"[!] {exc}")
    print("Ficheros:", ", ".join(os.path.basename(r) for r in rutas))
    informe(datos, notas)
    datos.round(3).to_csv(salida)
    print(f"\nGuardado {salida}.  Siguiente paso: python calibracion_horaria.py")

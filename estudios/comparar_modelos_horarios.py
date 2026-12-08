"""Comparación de modelos con datos horarios, por clases de episodio, sobre los mismos episodios.
Uso:  python estudios/comparar_modelos_horarios.py etiqueta=ruta_parametros.json [etiqueta=ruta ...] [--desde 2023-01-01] [--todos]
La etiqueta 'actual' usa parametros.json (el modelo en uso). Siempre se añade la persistencia.
Clases: cuenca seca (Q0 < 5 m³/s), media (5-15), húmeda (> 15); otoño (sep-nov) frente a invierno-primavera; episodios de noviembre de 2026."""
import json, os, sys
import numpy as np, pandas as pd
AQUI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, AQUI)
import calibracion_horaria as ch
from selectores import ModeloCaudal, cargar_parametros

args = [a for a in sys.argv[1:] if not a.startswith("--")]
desde = pd.Timestamp(sys.argv[sys.argv.index("--desde") + 1]) if "--desde" in sys.argv else ch.CORTE
if "--desde" in sys.argv:
    args = [a for a in args if a != sys.argv[sys.argv.index("--desde") + 1]]
d = pd.read_csv(os.path.join(AQUI, "datos", "datos_horarios.csv"), index_col=0, parse_dates=True)
P0 = cargar_parametros(); m = ModeloCaudal(P0)
P = ch.preparar(d, m, os.path.join(AQUI, "resultados", "horarios", "cache_cm.npz"))
fechas = pd.DatetimeIndex(P["fechas"])
val = np.arange(len(fechas)) if "--todos" in sys.argv else np.where(fechas >= desde)[0]
modelos = {"persistencia": np.repeat(P["q0"][:, None], P["T"], axis=1), "actual": ch.simular(P, m, ch.actuales(P0))}
for a in args:
    if "=" in a:
        et, ruta = a.split("=", 1)
        j = json.load(open(ruta, encoding="utf-8"))
        modelos[et] = ch.simular(P, m, ch.par_desde_json(j), bool(j.get("caudal_base_compuerta", False)))
q0, mes = P["q0"], fechas.month.values
clases = {"TODOS": np.ones(len(fechas), bool), "cuenca seca  Q0<5": q0 < 5, "media  5-15": (q0 >= 5) & (q0 < 15), "húmeda  Q0>15": q0 >= 15,
          "otoño (sep-nov)": (mes >= 9) & (mes <= 11), "oct-nov con Q0<5": (mes >= 10) & (mes <= 11) & (q0 < 5), "invierno-primavera": (mes <= 5) | (mes == 12),
          "lluvia >= 50 mm": np.array([P["R"][k, :, ch.H:ch.H + P["te"][k]].mean(axis=0).sum() >= 50 for k in range(len(fechas))])}
po_all = np.nanmax(P["obs"], axis=1)
clases["pico >= 60 m³/s"] = po_all >= 60
print(f"Episodios: {len(val)} (desde {fechas[val[0]]:%d/%m/%Y})")
print(f"{'clase':22s}{'n':>4s}  " + "".join(f"| {k:<44s}" for k in modelos))
print(f"{'':26s}" + "".join(f"| {'MAE  sesgo  razónpico[p25-p75]  ΔTp med[p25-p75]':<44s}" for _ in modelos))
for nombre, msk in clases.items():
    sel = val[msk[val]]
    if len(sel) < 3:
        continue
    linea = f"{nombre:22s}{len(sel):4d}  "
    for k, q in modelos.items():
        mv = ch.metricas(P, q, sel)
        linea += f"| {mv['MAE']:5.2f} {mv['sesgo']:6.2f}  {mv['razon_pico_med']:4.2f}[{mv['razon_pico_p25']:4.2f}-{mv['razon_pico_p75']:4.2f}]  {np.median(mv['dt']):+3.0f}[{np.percentile(mv['dt'],25):+3.0f},{np.percentile(mv['dt'],75):+3.0f}] h   "
    print(linea)
print("\nEpisodios de otoño de 2026 (pico observado | simulado por modelo):")
for k in np.where(fechas >= "2026-09-01")[0]:
    po = np.nanmax(P["obs"][k]); linea = f"  {fechas[k]:%d-%m-%Y %H}h  obs {po:6.1f} |"
    for et, q in modelos.items():
        if et != "persistencia":
            linea += f" {et} {q[k, :P['te'][k]].max():6.1f} |"
    print(linea)

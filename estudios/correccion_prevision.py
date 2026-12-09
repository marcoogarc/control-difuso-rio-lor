"""¿Mejora el aviso si se corrige la lluvia prevista? ICON-EU se queda corto en los tres pluviómetros (sobre todo en la cabecera) y el modelo se
calibró con la lluvia medida, así que recibía una entrada más seca que aquella con la que aprendió.

    python estudios/backtest_cadena_completa.py resultados/horarios/CV2L/parametros_horarios.json --corregir --guardar resultados/horarios/backtest_BLC.csv
    python estudios/correccion_prevision.py [--json salida.json]

Factor de cada estación = lluvia medida / lluvia prevista con 1 día de antelación (horas con dato de las dos). En el backtest corregido cada año se
corrige con los factores calculados SIN ese año, y los consecuentes de M3 se ajustan también dejando el año fuera, así que nada de lo que se mide
se ha usado para ajustar. Compara, con el modelo de la aplicación, la puntuación de Brier de M3 con la previsión cruda (backtest_BL.csv) y corregida
(backtest_BLC.csv), con un intervalo del 90 % que remuestrea meses enteros, y los cruces anticipados cuando el río parte por debajo de cada nivel.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

AQUI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, AQUI)
sys.path.insert(0, os.path.join(AQUI, "estudios"))
import calibracion_horaria as ch
from realimentacion_con_prevision import NIVELES, comparar

COD = ("P018", "M035", "A031")


def factores_por_anio():
    d = pd.read_csv(os.path.join(AQUI, "datos", "datos_horarios.csv"), index_col=0, parse_dates=True)
    f = pd.read_csv(os.path.join(AQUI, "datos", "prevision_historica_icon_eu.csv"), index_col=0, parse_dates=True)
    f.index = f.index.tz_localize("UTC").tz_convert("Europe/Madrid").tz_localize(None)
    f = f[~f.index.duplicated(keep="first")].reindex(d.index)
    Z = ch.zonas(d)
    X = np.vstack([f[f"{c}_dia1"].values for c in COD])
    ok = ~np.isnan(X).any(axis=0) & ~np.isnan(Z).any(axis=0)
    salida = {}
    for anio in [None] + sorted(set(d.index.year[ok])):
        s = ok & ((d.index.year == anio) if anio else True)
        salida["2024-2026" if anio is None else str(anio)] = dict(zip(COD, (Z[:, s].sum(axis=1) / X[:, s].sum(axis=1)).round(3).tolist()))
    return salida


def cruces(fichero, plazo="dia1"):
    b = pd.read_csv(os.path.join(AQUI, "resultados", "horarios", fichero))
    out = {}
    for U in NIVELES:
        s = b.q0 < U
        po, ps = b.po[s], b[f"ps_{plazo}"][s]
        out[f"{U:g}"] = dict(cruces=int((po >= U).sum()), anticipados=int(((po >= U) & (ps >= U)).sum()), falsas=int(((po < U) & (ps >= U)).sum()))
    return out


if __name__ == "__main__":
    res = dict(factores=factores_por_anio(), brier=comparar(con_fichero="backtest_BLC.csv", sin_fichero="backtest_BL.csv"),
               cruces_1_dia=dict(cruda=cruces("backtest_BL.csv"), corregida=cruces("backtest_BLC.csv")))
    print("Lluvia medida / prevista con 1 día de antelación:")
    for k, v in res["factores"].items():
        print(f"  {k:10s}" + "  ".join(f"{c} {x:.3f}" for c, x in v.items()))
    print(f"\nM3, puntuación de Brier (menor = mejor)\n{'lluvia':8s}{'corregida':>11s}{'cruda':>11s}{'diferencia':>12s}   intervalo del 90 %")
    for plazo, r in res["brier"].items():
        print(f"{plazo:8s}{r['con']:11.4f}{r['sin']:11.4f}{r['diferencia']:+12.4f}   [{r['p5']:+.4f}, {r['p95']:+.4f}]   ({100 * r['diferencia'] / r['sin']:+.1f} %)")
    print("\nCruces anticipados con la previsión de 1 día (río por debajo del nivel al emitir): anticipados / cruces, falsas alarmas")
    for U in res["cruces_1_dia"]["cruda"]:
        a, b = res["cruces_1_dia"]["cruda"][U], res["cruces_1_dia"]["corregida"][U]
        print(f"  {U:>3s} m³/s: cruda {a['anticipados']}/{a['cruces']}, {a['falsas']} falsas | corregida {b['anticipados']}/{b['cruces']}, {b['falsas']} falsas")
    if "--json" in sys.argv:
        with open(sys.argv[sys.argv.index("--json") + 1], "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=1, ensure_ascii=False)

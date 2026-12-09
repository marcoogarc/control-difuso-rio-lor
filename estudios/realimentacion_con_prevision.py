"""¿La realimentación mejora también los avisos cuando la lluvia es la prevista? Probabilidades de M3 con y sin ella, mismas emisiones.

    python estudios/backtest_cadena_completa.py resultados/horarios/B/parametros_horarios.json  --guardar resultados/horarios/backtest_B_hasta2022.csv
    python estudios/backtest_cadena_completa.py resultados/horarios/BL/parametros_horarios.json --guardar resultados/horarios/backtest_BL_hasta2022.csv
    python estudios/realimentacion_con_prevision.py [--corregida] [--json salida.json]      (--corregida: con la lluvia prevista corregida, backtests con --corregir)

Los dos modelos se ajustaron solo con 2016-2022, así que 2024-2026 no se ha usado en ninguno. Para cada uno se ajustan los consecuentes de M3
dejando un año fuera y se compara su puntuación de Brier (menor = mejor) en los tres niveles reunidos. El intervalo del 90 % sale de remuestrear
meses enteros, porque las emisiones de días seguidos no son independientes.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

AQUI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, AQUI)
from selectores import PARAMETROS_POR_DEFECTO

CONJUNTOS = PARAMETROS_POR_DEFECTO["alerta_m3"]["conjuntos"]
NIVELES = [n["caudal"] for n in PARAMETROS_POR_DEFECTO["alerta_m3"]["niveles"]]


def trapecio(x, a, b, c, d):
    y = np.where((x >= b) & (x <= c), 1.0, 0.0)
    if b > a:
        y = np.where((x > a) & (x < b), (x - a) / (b - a), y)
    if d > c:
        y = np.where((x > c) & (x < d), (d - x) / (d - c), y)
    return y


def pertenencias(r):
    M = np.vstack([trapecio(r, *p) for p in CONJUNTOS.values()]).T
    return M / np.maximum(M.sum(axis=1, keepdims=True), 1e-9)


def errores(fichero, plazo):
    """Error de Brier de cada caso (emisión y nivel), con los consecuentes ajustados sin su año."""
    b = pd.read_csv(os.path.join(AQUI, "resultados", "horarios", fichero), parse_dates=["emision"])
    filas = []
    for U in NIVELES:
        s = b[b.q0 < U]
        filas.append(pd.DataFrame(dict(emision=s.emision.values, U=U, r=(s[f"ps_{plazo}"] / U).values, y=(s.po >= U).astype(float).values)))
    D = pd.concat(filas).sort_values(["emision", "U"]).reset_index(drop=True)
    anio = D.emision.dt.year
    p = np.empty(len(D))
    for a in sorted(anio.unique()):
        otros, este = anio != a, anio == a
        cons = np.clip(np.linalg.lstsq(pertenencias(D.r[otros].values), D.y[otros].values, rcond=None)[0], 0, 1)
        p[este] = pertenencias(D.r[este].values) @ cons
    D["e"] = (D.y - p) ** 2
    return D


def comparar(n=4000, semilla=1, con_fichero="backtest_BL_hasta2022.csv", sin_fichero="backtest_B_hasta2022.csv"):
    """Brier de con_fichero menos el de sin_fichero (negativo = mejor el primero), con su intervalo remuestreando meses enteros."""
    res = {}
    for plazo in ("obs", "dia1", "dia2", "dia3"):
        con, sin_ = errores(con_fichero, plazo), errores(sin_fichero, plazo)
        assert len(con) == len(sin_) and (con.emision.values == sin_.emision.values).all()
        d = con.e.values - sin_.e.values
        mes = con.emision.dt.to_period("M").astype(str).values
        grupos = [np.where(mes == m)[0] for m in np.unique(mes)]
        suma, cuantos = np.array([d[i].sum() for i in grupos]), np.array([len(i) for i in grupos])
        sel = np.random.default_rng(semilla).integers(0, len(grupos), (n, len(grupos)))
        remuestreo = suma[sel].sum(1) / cuantos[sel].sum(1)
        res[plazo] = dict(con=float(con.e.mean()), sin=float(sin_.e.mean()), diferencia=float(d.mean()),
                          p5=float(np.percentile(remuestreo, 5)), p95=float(np.percentile(remuestreo, 95)))
    return res


if __name__ == "__main__":
    res = comparar(**(dict(con_fichero="backtest_BLC_hasta2022.csv", sin_fichero="backtest_BC_hasta2022.csv") if "--corregida" in sys.argv else {}))
    print(f"{'lluvia':8s}{'Brier con':>11s}{'Brier sin':>11s}{'diferencia':>12s}   intervalo del 90 %")
    for plazo, r in res.items():
        print(f"{plazo:8s}{r['con']:11.4f}{r['sin']:11.4f}{r['diferencia']:+12.4f}   [{r['p5']:+.4f}, {r['p95']:+.4f}]")
    if "--json" in sys.argv:
        with open(sys.argv[sys.argv.index("--json") + 1], "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)

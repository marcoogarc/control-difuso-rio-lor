"""
Calibración OFFLINE con los datos de la CHMS (caudal medio diario + lluvia diaria, 2016-2026).
Uso:  python calibracion.py [datos/Datos.xlsx]
Escribe parametros.json (lo lee selectores.py) e imprime la validación frente a la persistencia.

AVISO (2026-12-01): los parámetros EN USO vienen de calibracion_horaria.py (datos horarios, modelo B), no de este script. Este es el
procedimiento diario original: sobrescribiría parametros.json con valores peores (RMSE 16,2 frente a 9,2 m³/s en la validación horaria).
Por eso se niega a escribirlo si parametros.json ya lleva una calibración horaria, salvo que se pase --forzar.

Qué se calibra y qué no:
  - recesion_a, recesion_b : ley -dQ/dt = a·Q^b ajustada a días secos consecutivos.   (bien identificado)
  - escala_c, f_infiltracion: minimizando el error del caudal medio diario en entrenamiento. (identificable solo a escala diaria)
  - k_rapido_h (5 h), conjuntos de 'lluvia' en mm/h: NO se pueden calibrar con medias diarias.
Supuestos del backtest (límites de los datos):
  - La lluvia diaria se reparte uniformemente en H_LLUVIA horas centradas en el día (se desconoce la intensidad real).
  - Predicción a 24 h: caudal inicial = caudal medio del día anterior; se compara con el caudal medio del día.
"""
import json
import os
import sys
from datetime import date

import numpy as np
import pandas as pd
from scipy import stats

from selectores import ModeloCaudal, PARAMETROS_POR_DEFECTO, RUTA_PARAMETROS

RUTA_DATOS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datos", "Datos.xlsx")
CORTE_TEST = "2023-01-01"     # entrenamiento: antes; validación: desde esta fecha
H_LLUVIA = 12                 # horas en que se concentra la lluvia diaria (supuesto)
GRID_ESCALA = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 1.0]
GRID_FINF = [0.0, 0.03, 0.1, 0.2, 0.3]


def cargar_datos(ruta):
    d = pd.read_excel(ruta)
    d.columns = ["fecha", "q", "p"]
    d["fecha"] = pd.to_datetime(d["fecha"])
    return d.set_index("fecha").sort_index()


def ajustar_recesion(d, n_bandas=12):
    """-dQ/dt = a·Q^b con días secos consecutivos (3 días sin lluvia) y caudal decreciente."""
    x = d.assign(q1=d.q.shift(1), p1=d.p.shift(1), p2=d.p.shift(2))
    r = x[(x.p < 0.5) & (x.p1 < 0.5) & (x.p2 < 0.5) & (x.q < x.q1)].copy()
    r["tasa"] = (r.q1 - r.q) / 24.0                 # m³/s por hora
    r["qm"] = (r.q1 + r.q) / 2
    g = r.groupby(pd.qcut(r.qm, n_bandas), observed=True).agg(qm=("qm", "median"), tasa=("tasa", "median"))
    sl, ic, rv, _, se = stats.linregress(np.log(g.qm), np.log(g.tasa))
    return float(np.exp(ic)), float(sl), float(rv ** 2), float(se), int(len(r))


def construir_casos(d, h, tau_humedad_d=PARAMETROS_POR_DEFECTO["humedad_tau_d"]):
    """Un caso por día t: (q_ayer, lluvia horaria de t (24 h), lluvia de t-1..t-5, q_obs de t, p_t, fecha, q_anteayer,
    humedad acumulada W al empezar el día, con toda la serie anterior)."""
    q, p = d.q.values, d.p.values
    ini = (24 - h) // 2
    W = np.zeros(len(p))
    for t in range(1, len(p)):
        W[t] = W[t - 1] * np.exp(-1.0 / tau_humedad_d) + p[t - 1] * np.exp(-0.5 / tau_humedad_d)
    casos = []
    for t in range(5, len(d)):
        hor = np.zeros(24)
        hor[ini:ini + h] = p[t] / h
        casos.append((q[t - 1], hor, p[t - 5:t][::-1], q[t], p[t], d.index[t], q[t - 2], W[t]))
    return casos


def predecir(modelo, caso, usar_tendencia=True):
    q_prev, hor, previos = caso[0], caso[1], caso[2]
    q24 = caso[6] if usar_tendencia else None      # caudal de hace 24 h respecto al inicio de la predicción
    return modelo.simular(hor, q_prev, previos, q_hace_24h=q24, horas_extra=0, humedad_mm=caso[7])[1].mean()


def metricas(pred, obs):
    p, o = np.asarray(pred, float), np.asarray(obs, float)
    e = p - o
    nse = 1 - (e ** 2).sum() / ((o - o.mean()) ** 2).sum() if len(o) > 1 else float("nan")
    return {"n": int(len(e)), "RMSE": float(np.sqrt((e ** 2).mean())), "MAE": float(np.abs(e).mean()),
            "sesgo": float(e.mean()), "NSE": float(nse)}


class ModeloCConstante(ModeloCaudal):
    """Configuración A (referencia sin lógica difusa): mismo tránsito, coeficiente C constante."""
    def __init__(self, params, c_const):
        super().__init__(params)
        self.c_const = c_const

    def coef_escorrentia(self, lluvia_mmh, previa_mm, caudal_m3s, tendencia_pct=0.0, humedad_mm=None):
        return self.c_const


def evaluar(modelo, casos, p_min=0.0, usar_tendencia=True):
    sel = [c for c in casos if c[4] >= p_min]
    return metricas([predecir(modelo, c, usar_tendencia) for c in sel], [c[3] for c in sel]), sel


def comparar_v1(casos_train, casos_test, ruta_v1):
    """Compara con la v1 (selectores_v1.py): caudal base 13,33 y suelo fijo (mejor de 30/50/70 en entrenamiento)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("selectores_v1", ruta_v1)
    v1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v1)
    cache = {}

    def predecir_v1(caso, suelo):
        q_prev, hor, previos, *_ = caso
        qb = q_prev if q_prev < 13.33 else 13.33
        m = v1.ModeloCaudal(caudal_base=qb)
        orig = m.coef_escorrentia

        def memo(l, s, pr):
            k = (round(l / 0.1), round(s), round(pr))
            if k not in cache:
                cache[k] = orig(k[0] * 0.1, s, k[2])
            return cache[k]
        m.coef_escorrentia = memo
        return m.simular(hor, q_prev, suelo, previos)[1][:24].mean()

    rng = np.random.default_rng(0)
    muestra = [casos_train[i] for i in rng.choice([i for i, c in enumerate(casos_train) if c[4] >= 5], 60, replace=False)]
    mejor = min((30, 50, 70), key=lambda s: metricas([predecir_v1(c, s) for c in muestra], [c[3] for c in muestra])["RMSE"])
    test5 = [c for c in casos_test if c[4] >= 5]
    return mejor, metricas([predecir_v1(c, mejor) for c in test5], [c[3] for c in test5])


def main(ruta_excel=RUTA_DATOS):
    d = cargar_datos(ruta_excel)
    print(f"Datos: {d.index.min().date()} a {d.index.max().date()}  ({len(d)} días)")
    a, b, r2, se, n = ajustar_recesion(d)
    print(f"\nRecesión no lineal: a={a:.5f}  b={b:.3f}  (R²={r2:.3f} sobre medianas por bandas, error típico de b={se:.3f}, {n} días secos)")

    casos = construir_casos(d, H_LLUVIA)
    train = [c for c in casos if c[5] < pd.Timestamp(CORTE_TEST)]
    test = [c for c in casos if c[5] >= pd.Timestamp(CORTE_TEST)]
    print(f"Entrenamiento: {len(train)} días | Validación: {len(test)} días (desde {CORTE_TEST})")

    P = dict(PARAMETROS_POR_DEFECTO, recesion_a=a, recesion_b=b)
    modelo = ModeloCaudal(P)
    modelo.PASOS_CACHE = (0.1, 1.0, 0.5, 4.0)   # caché más gruesa: la calibración recorre miles de días
    train_lluvia = [c for c in train if c[4] >= 2]

    # --- ajuste de escala_c y f_infiltracion en días con lluvia (>= 2 mm)
    mejor = None
    for esc in GRID_ESCALA:
        for fi in GRID_FINF:
            modelo.escala_c, modelo.f_inf = esc, fi
            m = metricas([predecir(modelo, c) for c in train_lluvia], [c[3] for c in train_lluvia])
            if mejor is None or m["RMSE"] < mejor[0]:
                mejor = (m["RMSE"], esc, fi)
    _, esc, fi = mejor
    modelo.escala_c, modelo.f_inf = esc, fi
    print(f"\nMejor en entrenamiento (días con lluvia >= 2 mm): escala_c={esc}  f_infiltracion={fi}  RMSE={mejor[0]:.2f} m³/s")

    # --- validación
    print("\nVALIDACIÓN (2023-2026), predicción a 24 h, caudal medio diario [m³/s]")
    print(f"{'subconjunto':22s}{'modelo':>10s}{'RMSE':>8s}{'MAE':>8s}{'sesgo':>8s}{'n':>6s}")
    resultados = {}
    for nombre, pmin in (("todos los días", 0.0), ("lluvia >= 5 mm", 5.0), ("lluvia >= 15 mm", 15.0)):
        sel = [c for c in test if c[4] >= pmin]
        obs = [c[3] for c in sel]
        mp = metricas([c[0] for c in sel], obs)
        mm, _ = evaluar(modelo, test, pmin)
        msin, _ = evaluar(modelo, test, pmin, usar_tendencia=False)
        resultados[nombre] = {"persistencia": mp, "modelo": mm, "modelo_sin_tendencia": msin}
        for et, m in (("persist.", mp), ("sin tend.", msin), ("con tend.", mm)):
            print(f"{nombre:22s}{et:>10s}{m['RMSE']:8.2f}{m['MAE']:8.2f}{m['sesgo']:8.2f}{m['n']:6d}")

    # sesgo según el río venía subiendo, estable o bajando (días con lluvia >= 5 mm)
    print("\nSESGO POR TENDENCIA (lluvia >= 5 mm): n / sesgo sin tendencia / sesgo con tendencia / RMSE sin / RMSE con")
    t5 = [c for c in test if c[4] >= 5]
    cat = lambda c: "sube" if (c[0] - c[6]) / c[0] > 0.02 else ("baja" if (c[0] - c[6]) / c[0] < -0.02 else "estable")
    for k in ("baja", "estable", "sube"):
        g = [c for c in t5 if cat(c) == k]
        obs = [c[3] for c in g]
        a = metricas([predecir(modelo, c, False) for c in g], obs)
        b2 = metricas([predecir(modelo, c, True) for c in g], obs)
        resultados.setdefault("por_tendencia", {})[k] = {"sin": a, "con": b2}
        print(f"  {k:8s} n={a['n']:3d}  {a['sesgo']:+6.2f}  {b2['sesgo']:+6.2f}  {a['RMSE']:6.2f}  {b2['RMSE']:6.2f}")

    # --- Configuración A: C constante calibrado (mismo tránsito y misma f_infiltracion), sin lógica difusa
    mejor_a = None
    for cc in (0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.2):
        ma = ModeloCConstante(dict(P, f_infiltracion=fi), cc)
        m = metricas([predecir(ma, c, False) for c in train_lluvia], [c[3] for c in train_lluvia])
        if mejor_a is None or m["RMSE"] < mejor_a[0]:
            mejor_a = (m["RMSE"], cc)
    ma = ModeloCConstante(dict(P, f_infiltracion=fi), mejor_a[1])
    print(f"\nCONFIGURACIÓN A (sin lógica difusa): C constante = {mejor_a[1]} (calibrado en entrenamiento)")
    print(f"{'subconjunto':22s}{'config':>10s}{'RMSE':>8s}{'MAE':>8s}{'sesgo':>8s}{'NSE':>8s}{'n':>6s}")
    resultados["config_A"] = {"c_constante": mejor_a[1]}
    for nombre, pmin in (("todos los días", 0.0), ("lluvia >= 5 mm", 5.0), ("lluvia >= 15 mm", 15.0)):
        sel = [c for c in test if c[4] >= pmin]
        obs = [c[3] for c in sel]
        mA = metricas([predecir(ma, c, False) for c in sel], obs)
        resultados["config_A"][nombre] = mA
        filas = (("persist.", resultados[nombre]["persistencia"]), ("A", mA),
                 ("B sin tend", resultados[nombre]["modelo_sin_tendencia"]), ("B con tend", resultados[nombre]["modelo"]))
        for et, m in filas:
            print(f"{nombre:22s}{et:>10s}{m['RMSE']:8.2f}{m['MAE']:8.2f}{m['sesgo']:8.2f}{m['NSE']:8.3f}{m['n']:6d}")

    # crecidas: días con subida observada >= 20 m³/s
    grandes = [c for c in test if c[3] - c[0] >= 20]
    obs_g = [c[3] for c in grandes]
    resultados["subidas_20"] = {"persistencia": metricas([c[0] for c in grandes], obs_g),
                                "A": metricas([predecir(ma, c, False) for c in grandes], obs_g),
                                "B": metricas([predecir(modelo, c) for c in grandes], obs_g)}
    print("\nDÍAS CON SUBIDA >= 20 m³/s:", {k: (round(v['sesgo'], 1), round(v['RMSE'], 1), v['n']) for k, v in resultados["subidas_20"].items()})

    ruta_v1 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "selectores_v1.py")
    if os.path.exists(ruta_v1):
        print("\nComparando con la v1 (puede tardar unos minutos)...")
        suelo, m1 = comparar_v1(train, test, ruta_v1)
        resultados["v1_lluvia>=5mm"] = {"suelo_fijo": suelo, **m1}
        print(f"v1 (base 13,33, suelo fijo {suelo} %), lluvia >= 5 mm: RMSE={m1['RMSE']:.2f}  MAE={m1['MAE']:.2f}  sesgo={m1['sesgo']:.2f}  n={m1['n']}")

    P.update(escala_c=esc, f_infiltracion=fi)
    P["calibracion"] = {"fecha": str(date.today()), "datos": f"{d.index.min().date()} a {d.index.max().date()}",
                         "h_lluvia_supuesta": H_LLUVIA, "corte_validacion": CORTE_TEST, "resultados": resultados}
    if "--forzar" not in sys.argv and os.path.exists(RUTA_PARAMETROS) and "calibracion_horaria" in open(RUTA_PARAMETROS, encoding="utf-8").read():
        print("\n[!] parametros.json lleva una calibración horaria adoptada: NO se sobrescribe con la diaria. Usa --forzar para hacerlo (hay copia en resultados/estudio/).")
        return
    with open(RUTA_PARAMETROS, "w", encoding="utf-8") as f:
        json.dump(P, f, indent=2, ensure_ascii=False)
    print(f"\nParámetros guardados en {RUTA_PARAMETROS}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else RUTA_DATOS)

"""
Estudio: ¿mejoran el modelo (1) una compuerta difusa de humedad acumulada y (2) un factor por superficie quemada?
Uso:  python estudios/estudio_humedad_incendios.py   (resultados en resultados/estudio/; NO toca parametros.json)

Mismo protocolo que calibracion.py: un caso por día, predicción a 24 h del caudal medio, lluvia diaria repartida
en 12 h; se calibra con 2016-2022 (días con >= 2 mm, RMSE) y se valida con 2023-2026.

  C(t) = min(1, escala_c · C_M1(t) · G(W(t)) · F(fecha))
  W     índice de humedad acumulada: lluvia pasada con memoria larga (tau_W días), actualizada cada hora
  G     grado de pertenencia a "cuenca recargada": g0 si W <= a, 1 si W >= b, lineal entre ambos
  F     1 + k · Σ fracción quemada · exp(-años desde el incendio / tau_F)      (datos/incendios_lor.csv, EFFIS)

C_M1 (la salida del sistema difuso, lo lento) se calcula una vez y se guarda; el tránsito se hace vectorizado.
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)          # los módulos del modelo están en la carpeta de arriba

import calibracion as cal
from selectores import ModeloCaudal, UMBRAL_LLUVIA, cargar_parametros

SALIDA = os.path.join(RAIZ, "resultados", "estudio")
G_ESCALA = [0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2]
G_F = [0.1, 0.2, 0.3, 0.4, 0.5]
G_TAUW = [3, 5, 10, 15, 20, 30]          # días
G_A = [0, 5, 10, 20, 30, 40]             # mm: por debajo, cuenca "sin recargar"
G_ANCHO = [10, 20, 40, 60, 100]          # mm: b = a + ancho
G_G0 = [0.0, 0.1, 0.25, 0.5]
G_K = [0, 0.5, 1, 2, 3, 5]
G_TAUF = [1, 2, 4]                       # años


def preparar():
    """Casos diarios y C_M1 horario sin escalar (se guarda en disco: tarda unos minutos la primera vez)."""
    d = cal.cargar_datos(cal.RUTA_DATOS)
    casos = cal.construir_casos(d, cal.H_LLUVIA)
    ruta = os.path.join(SALIDA, "cm1.npy")
    m = ModeloCaudal(cargar_parametros())
    if os.path.exists(ruta):
        CM = np.load(ruta)
    else:
        m.PASOS_CACHE, m.escala_c = (0.1, 1.0, 0.5, 4.0), 1.0
        CM = np.zeros((len(casos), 24))
        for n, c in enumerate(casos):
            previa, tend = m.lluvia_previa_ponderada(c[2]), m.tendencia_pct(max(c[0], 0.05), c[6])
            for h, i in enumerate(c[1]):
                if i > UMBRAL_LLUVIA:
                    CM[n, h] = m.coef_escorrentia(i, previa, max(c[0], 0.05), tend)
                previa = m.beta * previa + i
        np.save(ruta, CM)
    D = dict(CM=CM, LL=np.array([c[1] for c in casos]), Q0=np.maximum([c[0] for c in casos], 0.05),
             OBS=np.array([c[3] for c in casos]), P=np.array([c[4] for c in casos]),
             fecha=pd.DatetimeIndex([c[5] for c in casos]), diaria=d, modelo=m)
    return D


def transito(C, LL, Q0, f, m, K=5.0):
    """Caudal medio de las 24 h de cada caso (mismo esquema que ModeloCaudal.simular)."""
    a = np.exp(-1.0 / K)
    S = (Q0 / m.c) ** (1.0 / m.m)
    r1 = r2 = acc = 0.0
    for h in range(LL.shape[1]):
        v = LL[:, h] * m.area / 3.6
        r1 = a * r1 + (1 - a) * C[:, h] * v
        r2 = a * r2 + (1 - a) * r1
        S = np.maximum(S + f * (1 - C[:, h]) * v - m.c * S ** m.m, 1e-9)
        acc = acc + r2 + m.c * S ** m.m
    return acc / LL.shape[1]


def humedad_inicial(diaria, fechas, tau_d):
    """W al empezar cada día: lluvia de los días anteriores con peso exp(-edad/tau)."""
    p, e = diaria.p.values, np.exp(-1.0 / tau_d)
    A = np.zeros(len(p))
    for t in range(1, len(p)):
        A[t] = A[t - 1] * e + p[t - 1] * np.exp(-0.5 / tau_d)
    return pd.Series(A, index=diaria.index).reindex(fechas).values


def humedad_horaria(W0, LL, tau_d):
    """W al empezar cada hora (antes de la lluvia de esa hora)."""
    e, W, out = np.exp(-1.0 / (24 * tau_d)), W0.copy(), np.empty_like(LL)
    for h in range(LL.shape[1]):
        out[:, h] = W
        W = W * e + LL[:, h]
    return out


def compuerta(W, a, b, g0):
    return g0 + (1 - g0) * np.clip((W - a) / (b - a), 0, 1)


def quemado(fechas, tau_f, ruta=os.path.join(RAIZ, "datos", "incendios_lor.csv")):
    """Σ fracción quemada · exp(-años / tau_f) en cada fecha."""
    inc = pd.read_csv(ruta, parse_dates=["fecha"])
    B = np.zeros(len(fechas))
    for _, x in inc.iterrows():
        anios = (fechas - x.fecha).days.values / 365.25
        B += np.where(anios >= 0, x.fraccion_cuenca * np.exp(-np.maximum(anios, 0) / tau_f), 0.0)
    return B


def rmse(p, o):
    return float(np.sqrt(np.mean((p - o) ** 2)))


def calibrar(D, tr, con_compuerta, con_fuego):
    """Mejor combinación en entrenamiento. Devuelve (rmse, dict de parámetros)."""
    m, mejor = D["modelo"], None
    Wh = {t: humedad_horaria(humedad_inicial(D["diaria"], D["fecha"], t), D["LL"], t)[tr] for t in (G_TAUW if con_compuerta else [])}
    Bq = {t: quemado(D["fecha"], t)[tr] for t in (G_TAUF if con_fuego else [])}
    CM, LL, Q0, OBS = D["CM"][tr], D["LL"][tr], D["Q0"][tr], D["OBS"][tr]
    comps = list(itertools.product(G_TAUW, G_A, G_ANCHO, G_G0)) if con_compuerta else [None]
    fuegos = [(k, t) for k in G_K for t in G_TAUF if k > 0 or t == G_TAUF[0]] if con_fuego else [None]
    for comp in comps:
        G = compuerta(Wh[comp[0]], comp[1], comp[1] + comp[2], comp[3]) if comp else 1.0
        for fu in fuegos:
            F = (1 + fu[0] * Bq[fu[1]])[:, None] if fu else 1.0
            base = CM * G * F
            for e in G_ESCALA:
                C = np.minimum(1.0, e * base)
                for f in G_F:
                    r = rmse(transito(C, LL, Q0, f, m), OBS)
                    if mejor is None or r < mejor[0]:
                        mejor = (r, dict(escala_c=e, f=f, **(dict(tau_w=comp[0], a=comp[1], b=comp[1] + comp[2], g0=comp[3]) if comp else {}),
                                         **(dict(k=fu[0], tau_f=fu[1]) if fu else {})))
    return mejor


def predecir(D, par, sel=slice(None)):
    m = D["modelo"]
    G = 1.0
    if "tau_w" in par:
        W = humedad_horaria(humedad_inicial(D["diaria"], D["fecha"], par["tau_w"]), D["LL"], par["tau_w"])[sel]
        G = compuerta(W, par["a"], par["b"], par["g0"])
    F = (1 + par["k"] * quemado(D["fecha"], par["tau_f"])[sel])[:, None] if par.get("k") else 1.0
    C = np.minimum(1.0, par["escala_c"] * D["CM"][sel] * G * F)
    return transito(C, D["LL"][sel], D["Q0"][sel], par["f"], m)


def main():
    os.makedirs(SALIDA, exist_ok=True)
    D = preparar()
    corte = pd.Timestamp(cal.CORTE_TEST)
    tr = np.where((D["fecha"] < corte) & (D["P"] >= 2))[0]
    te = np.where(D["fecha"] >= corte)[0]
    sub = {"todos": np.ones(len(te), bool), ">=5 mm": D["P"][te] >= 5, ">=15 mm": D["P"][te] >= 15,
           "subidas>=20": (D["OBS"] - D["Q0"])[te] >= 20, "q previo < 5": (D["P"][te] >= 5) & (D["Q0"][te] < 5),
           "q previo > 32": (D["P"][te] >= 5) & (D["Q0"][te] > 32)}
    variantes = {"Persistencia": None, "Actual (0,3 / 0,3)": dict(escala_c=0.3, f=0.3)}
    print(f"Entrenamiento: {len(tr)} días con >= 2 mm antes de {corte.date()} | validación: {len(te)} días\n\nCALIBRACIÓN (RMSE de entrenamiento)")
    for nombre, (cg, cf) in (("Recalibrado, sin cambios", (False, False)), ("+ humedad", (True, False)),
                             ("+ incendios", (False, True)), ("+ humedad + incendios", (True, True))):
        r, par = calibrar(D, tr, cg, cf)
        variantes[nombre] = par
        print(f"  {nombre:26s} {r:6.3f}  {par}")
    print(f"  {'(actual)':26s} {rmse(predecir(D, variantes['Actual (0,3 / 0,3)'], tr), D['OBS'][tr]):6.3f}")

    preds = {n: (D["Q0"][te] if p is None else predecir(D, p, te)) for n, p in variantes.items()}
    obs = D["OBS"][te]
    print("\nVALIDACIÓN 2023-2026: RMSE / MAE / sesgo (m³/s)")
    print(f"{'':26s}" + "".join(f"{k + ' (' + str(int(v.sum())) + ')':>24s}" for k, v in sub.items()))
    filas = []
    for n, p in preds.items():
        celdas = [(rmse(p[s], obs[s]), float(np.abs(p[s] - obs[s]).mean()), float((p[s] - obs[s]).mean())) for s in sub.values()]
        print(f"{n:26s}" + "".join(f"{a:10.2f}/{b:6.2f}/{c:+6.1f}" for a, b, c in celdas))
        filas.append([n] + [x for c in celdas for x in c])
    pd.DataFrame(filas, columns=["modelo"] + [f"{k} {x}" for k in sub for x in ("RMSE", "MAE", "sesgo")]).round(3).to_csv(os.path.join(SALIDA, "validacion.csv"), index=False)

    # ¿la mejora es real o azar? remuestreo emparejado de los días de validación con >= 5 mm
    rng, s = np.random.default_rng(0), sub[">=5 mm"]
    ref = preds["Recalibrado, sin cambios"]
    print("\nDIFERENCIA DE RMSE frente a 'Recalibrado, sin cambios' en días >= 5 mm (IC 90 % por remuestreo; negativo = mejora)")
    idx = rng.integers(0, s.sum(), (4000, s.sum()))
    for n in ("+ humedad", "+ incendios", "+ humedad + incendios"):
        e0, e1 = (ref[s] - obs[s]) ** 2, (preds[n][s] - obs[s]) ** 2
        dif = np.sqrt(e1[idx].mean(1)) - np.sqrt(e0[idx].mean(1))
        print(f"  {n:26s} {np.sqrt(e1.mean()) - np.sqrt(e0.mean()):+6.2f}  [{np.percentile(dif, 5):+.2f}, {np.percentile(dif, 95):+.2f}]  mejora en el {100 * (dif < 0).mean():.0f} % de los remuestreos")
    np.savez(os.path.join(SALIDA, "predicciones.npz"), fecha=D["fecha"][te].values.astype("datetime64[D]").astype(str), obs=obs, **{n.replace(" ", "_"): p for n, p in preds.items()})
    import json
    json.dump({n: p for n, p in variantes.items() if p}, open(os.path.join(SALIDA, "variantes.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    return D, variantes


if __name__ == "__main__":
    main()

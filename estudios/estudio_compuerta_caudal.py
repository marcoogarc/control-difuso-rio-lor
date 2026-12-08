"""
Segundo experimento: compuerta de humedad cuyo umbral depende del caudal previo.
Uso:  python estudios/estudio_compuerta_caudal.py   (después de estudio_humedad_incendios.py; NO toca parametros.json)

Regla: SI el caudal previo es bajo, la cuenca necesita MÁS lluvia acumulada para considerarse recargada.
  a(q0) = a_humeda + (a_seca - a_humeda) · mu_bajo(q0)        mu_bajo: el conjunto 'bajo' de caudal de M1, [0, 0, 5, 10]
  G     = g0 si W <= a(q0);  1 si W >= a(q0) + ancho;  lineal entre ambos
  C(t)  = min(1, escala_c · C_M1(t) · G(W(t)))
"""
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd
import skfuzzy as fuzz

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)          # los módulos del modelo están en la carpeta de arriba

import calibracion as cal
import estudio_humedad_incendios as est

G_TAUW = [10, 15, 30, 60]
G_AH = [0, 10, 20, 30]                   # umbral con caudal no bajo (mm)
G_AS = [30, 60, 100, 150, 200, 300]      # umbral con caudal bajo (mm)
G_ANCHO = [20, 40, 80]
G_G0 = [0.0, 0.05, 0.1, 0.25]


def mu_bajo(q0):
    return fuzz.trapmf(np.asarray(q0, float), [0, 0, 5, 10])


def compuerta_q(W, q0, a_h, a_s, ancho, g0):
    a = (a_h + (a_s - a_h) * mu_bajo(q0))
    a = a[:, None] if np.ndim(W) == 2 else a
    return g0 + (1 - g0) * np.clip((W - a) / ancho, 0, 1)


def predecir(D, par, sel):
    W = est.humedad_horaria(est.humedad_inicial(D["diaria"], D["fecha"], par["tau_w"]), D["LL"], par["tau_w"])[sel]
    G = compuerta_q(W, D["Q0"][sel], par["a_humeda"], par["a_seca"], par["ancho"], par["g0"])
    return est.transito(np.minimum(1.0, par["escala_c"] * D["CM"][sel] * G), D["LL"][sel], D["Q0"][sel], par["f"], D["modelo"])


def main():
    D = est.preparar()
    corte = pd.Timestamp(cal.CORTE_TEST)
    tr = np.where((D["fecha"] < corte) & (D["P"] >= 2))[0]
    te = np.where(D["fecha"] >= corte)[0]
    m, mejor, todos = D["modelo"], None, []
    for tau in G_TAUW:
        W = est.humedad_horaria(est.humedad_inicial(D["diaria"], D["fecha"], tau), D["LL"], tau)[tr]
        for a_h, a_s, ancho, g0 in itertools.product(G_AH, G_AS, G_ANCHO, G_G0):
            if a_s < a_h:
                continue
            base = D["CM"][tr] * compuerta_q(W, D["Q0"][tr], a_h, a_s, ancho, g0)
            for e in est.G_ESCALA:
                C = np.minimum(1.0, e * base)
                for f in est.G_F:
                    r = est.rmse(est.transito(C, D["LL"][tr], D["Q0"][tr], f, m), D["OBS"][tr])
                    todos.append((r, tau, a_h, a_s, ancho, g0, e, f))
                    if mejor is None or r < mejor[0]:
                        mejor = todos[-1]
    r, tau, a_h, a_s, ancho, g0, e, f = mejor
    par = dict(escala_c=e, f=f, tau_w=tau, a_humeda=a_h, a_seca=a_s, ancho=ancho, g0=g0)
    print(f"Mejor en entrenamiento: RMSE {r:.3f}  {par}")
    t = pd.DataFrame(todos, columns=["rmse", "tau_w", "a_humeda", "a_seca", "ancho", "g0", "escala_c", "f"])
    print("\n¿Cómo de bien determinado queda cada parámetro? Mejor RMSE de entrenamiento fijando cada valor:")
    for c in t.columns[1:]:
        print(f"  {c:9s}", "  ".join(f"{v:g}: {x:.3f}" for v, x in t.groupby(c).rmse.min().items()))

    var = json.load(open(os.path.join(est.SALIDA, "variantes.json"), encoding="utf-8"))
    obs, P, Q0 = D["OBS"][te], D["P"][te], D["Q0"][te]
    preds = {"Actual (0,3 / 0,3)": est.predecir(D, var["Actual (0,3 / 0,3)"], te),
             "Recalibrado, sin cambios": est.predecir(D, var["Recalibrado, sin cambios"], te),
             "+ humedad (umbral fijo)": est.predecir(D, var["+ humedad"], te),
             "+ humedad según caudal": predecir(D, par, te)}
    sub = {"todos": np.ones(len(te), bool), ">=5 mm": P >= 5, ">=15 mm": P >= 15, "subidas>=20": obs - Q0 >= 20,
           "q previo < 5": (P >= 5) & (Q0 < 5), "q previo > 32": (P >= 5) & (Q0 > 32)}
    print("\nVALIDACIÓN 2023-2026: RMSE / MAE / sesgo (m³/s)")
    print(f"{'':26s}" + "".join(f"{k + ' (' + str(int(v.sum())) + ')':>24s}" for k, v in sub.items()))
    for n, p in preds.items():
        print(f"{n:26s}" + "".join(f"{est.rmse(p[s], obs[s]):10.2f}/{np.abs(p[s] - obs[s]).mean():6.2f}/{(p[s] - obs[s]).mean():+6.1f}" for s in sub.values()))
    rng, s = np.random.default_rng(0), sub[">=5 mm"]
    idx = rng.integers(0, s.sum(), (4000, s.sum()))
    print("\nDIFERENCIA DE RMSE de '+ humedad según caudal' en días >= 5 mm (IC 90 %; negativo = mejora)")
    for ref in ("Recalibrado, sin cambios", "+ humedad (umbral fijo)"):
        e0, e1 = (preds[ref][s] - obs[s]) ** 2, (preds["+ humedad según caudal"][s] - obs[s]) ** 2
        dif = np.sqrt(e1[idx].mean(1)) - np.sqrt(e0[idx].mean(1))
        print(f"  frente a {ref:26s} {np.sqrt(e1.mean()) - np.sqrt(e0.mean()):+6.2f}  [{np.percentile(dif, 5):+.2f}, {np.percentile(dif, 95):+.2f}]  mejora en el {100 * (dif < 0).mean():.0f} %")
    var["+ humedad según caudal"] = par
    json.dump(var, open(os.path.join(est.SALIDA, "variantes.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()

"""
Tercer experimento: compuerta de profundidad del episodio.
Uso:  python estudios/estudio_profundidad_episodio.py        (NO toca parametros.json)

La reacción del río a la lluvia crece con la lluvia total del episodio (con caudal previo 5-13 m³/s: 0,05 m³/s por mm con
10-15 mm al día y 1,03 con más de 40 mm), pero M1 solo ve la intensidad de cada hora. Se añade un segundo factor:
  E(t)  = E(t-1)·exp(-1/tau_E) + i(t)                    lluvia acumulada del episodio, memoria corta (horas)
  G_e   = g0e + (1 - g0e)·clip((E - a_e) / ancho_e, 0, 1)
  C(t)  = min(1, escala_c · CM1 · G_humedad · G_e)
Mismo protocolo: calibrar con 2016-2022 (días >= 2 mm), validar con 2023-2026.
"""
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
sys.path.insert(0, os.path.join(RAIZ, "estudios"))
import calibracion as cal
import estudio_compuerta_caudal as ec
import estudio_humedad_incendios as est
from selectores import ModeloCaudal

G_TAUE = [6, 12, 24, 48]
G_AE = [0, 5, 10, 20, 30]
G_ANCHOE = [10, 20, 40, 80]
G_G0E = [0.02, 0.05, 0.1, 0.25]


def acumulado_episodio(D, tau_e):
    """E al final de cada hora de cada caso, con la lluvia de los 5 días anteriores como estado inicial."""
    p = D["diaria"].p.reindex(pd.date_range(D["diaria"].index[0], D["diaria"].index[-1])).values
    pos = D["diaria"].index.get_indexer(D["fecha"])
    E0 = np.array([sum(p[t - 1 - d] * np.exp(-(24 * (d + 1) - 12) / tau_e) for d in range(5)) for t in pos])
    e, E, out = np.exp(-1.0 / tau_e), E0.copy(), np.empty_like(D["LL"])
    for h in range(D["LL"].shape[1]):
        E = E * e + D["LL"][:, h]
        out[:, h] = E
    return out


def gate_e(E, a, ancho, g0):
    return g0 + (1 - g0) * np.clip((E - a) / ancho, 0, 1)


def main():
    D = est.preparar()
    m = D["modelo"]
    base = dict(escala_c=0.4, f=0.2, tau_w=30, a_humeda=0, a_seca=100, ancho=80, g0=0.1)
    corte = pd.Timestamp(cal.CORTE_TEST)
    tr = np.where((D["fecha"] < corte) & (D["P"] >= 2))[0]
    te = np.where(D["fecha"] >= corte)[0]
    Wtr = est.humedad_horaria(est.humedad_inicial(D["diaria"], D["fecha"], base["tau_w"]), D["LL"], base["tau_w"])
    Gh = ec.compuerta_q(Wtr, D["Q0"], base["a_humeda"], base["a_seca"], base["ancho"], base["g0"])
    CMG = D["CM"] * Gh
    mejor = None
    for tau_e in G_TAUE:
        E = acumulado_episodio(D, tau_e)
        for a, ancho, g0 in itertools.product(G_AE, G_ANCHOE, G_G0E):
            B = (CMG * gate_e(E, a, ancho, g0))[tr]
            for esc in est.G_ESCALA:
                C = np.minimum(1.0, esc * B)
                for f in est.G_F:
                    r = est.rmse(est.transito(C, D["LL"][tr], D["Q0"][tr], f, m), D["OBS"][tr])
                    if mejor is None or r < mejor[0]:
                        mejor = (r, dict(escala_c=esc, f=f, tau_e=tau_e, a_e=a, ancho_e=ancho, g0_e=g0))
    r, par = mejor
    print(f"Mejor en entrenamiento: RMSE {r:.3f} (adoptado: ver abajo)  {par}")

    def predecir(p, sel):
        E = acumulado_episodio(D, p["tau_e"])
        C = np.minimum(1.0, p["escala_c"] * CMG * gate_e(E, p["a_e"], p["ancho_e"], p["g0_e"]))[sel]
        return est.transito(C, D["LL"][sel], D["Q0"][sel], p["f"], m)

    sin_e = dict(base)
    pred_sin = ec.predecir(D, sin_e, te)
    pred_con = predecir(par, te)
    print("entrenamiento sin compuerta de episodio: %.3f" % est.rmse(ec.predecir(D, sin_e, tr), D["OBS"][tr]))
    obs, P, Q0 = D["OBS"][te], D["P"][te], D["Q0"][te]
    sub = {"todos": np.ones(len(te), bool), ">=5": P >= 5, ">=15": P >= 15, "subidas>=20": obs - Q0 >= 20, "seca": (P >= 5) & (Q0 < 5)}
    print("\nVALIDACIÓN 2023-2026 (RMSE / MAE / sesgo)       actual (humedad)          + profundidad del episodio")
    for k, s in sub.items():
        f = lambda p: f"{est.rmse(p[s], obs[s]):6.2f} /{np.abs(p[s] - obs[s]).mean():6.2f} /{(p[s] - obs[s]).mean():+7.2f}"
        print(f"  {k:12s} (n={s.sum():4d}) {f(pred_sin)}      {f(pred_con)}")
    print("\nPor lluvia diaria (sesgo, m³/s):    actual   + episodio")
    for lo, hi in ((2, 5), (5, 10), (10, 15), (15, 25), (25, 40), (40, 200)):
        s = (P >= lo) & (P < hi)
        print(f"  {lo:3d}-{hi:3d} mm (n={s.sum():3d}):  {(pred_sin[s]-obs[s]).mean():+8.2f} {(pred_con[s]-obs[s]).mean():+10.2f}   MAE {np.abs(pred_sin[s]-obs[s]).mean():5.2f} -> {np.abs(pred_con[s]-obs[s]).mean():5.2f}")
    rng, s = np.random.default_rng(0), sub[">=5"]
    idx = rng.integers(0, s.sum(), (4000, s.sum()))
    e0, e1 = (pred_sin[s] - obs[s]) ** 2, (pred_con[s] - obs[s]) ** 2
    dif = np.sqrt(e1[idx].mean(1)) - np.sqrt(e0[idx].mean(1))
    print(f"\nDiferencia de RMSE en días >=5 mm: {np.sqrt(e1.mean()) - np.sqrt(e0.mean()):+.2f}  IC90 [{np.percentile(dif,5):+.2f}, {np.percentile(dif,95):+.2f}]  mejora en el {100*(dif<0).mean():.0f} % de los remuestreos")
    json.dump(par, open(os.path.join(RAIZ, "resultados", "estudio", "episodio.json"), "w", encoding="utf-8"), indent=2)


if __name__ == "__main__":
    main()

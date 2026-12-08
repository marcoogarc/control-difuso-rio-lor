"""
Cuarto experimento: la compuerta de humedad con el caudal MÍNIMO de los 7 días previos (caudal de base) en lugar del caudal del instante.
Uso:  python estudios/estudio_compuerta_base.py        (NO toca parametros.json)
Tras una ola el caudal del instante es alto aunque el suelo siga sin recargar; el mínimo semanal no se deja engañar.
"""
import itertools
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


def main():
    D = est.preparar(); m = D["modelo"]
    dq = D["diaria"].q
    QB = dq.shift(1).rolling(7, min_periods=3).min().reindex(D["fecha"]).values
    QB = np.where(np.isnan(QB), D["Q0"], QB)
    corte = pd.Timestamp(cal.CORTE_TEST)
    tr = np.where((D["fecha"] < corte) & (D["P"] >= 2))[0]
    te = np.where(D["fecha"] >= corte)[0]

    def pred(par, sel, qref):
        W = est.humedad_horaria(est.humedad_inicial(D["diaria"], D["fecha"], par["tau_w"]), D["LL"], par["tau_w"])[sel]
        G = ec.compuerta_q(W, qref[sel], par["a_humeda"], par["a_seca"], par["ancho"], par["g0"])
        return est.transito(np.minimum(1.0, par["escala_c"] * D["CM"][sel] * G), D["LL"][sel], D["Q0"][sel], par["f"], m)

    mejor = None
    for tau in (10, 15, 30, 60):
        Wt = est.humedad_horaria(est.humedad_inicial(D["diaria"], D["fecha"], tau), D["LL"], tau)[tr]
        for a_h, a_s, ancho, g0 in itertools.product((0, 10, 20, 30), (30, 60, 100, 150, 200, 300), (20, 40, 80), (0.0, 0.05, 0.1, 0.25)):
            if a_s < a_h:
                continue
            base = D["CM"][tr] * ec.compuerta_q(Wt, QB[tr], a_h, a_s, ancho, g0)
            for e in est.G_ESCALA:
                C = np.minimum(1.0, e * base)
                for f in est.G_F:
                    r = est.rmse(est.transito(C, D["LL"][tr], D["Q0"][tr], f, m), D["OBS"][tr])
                    if mejor is None or r < mejor[0]:
                        mejor = (r, dict(escala_c=e, f=f, tau_w=tau, a_humeda=a_h, a_seca=a_s, ancho=ancho, g0=g0))
    r, par = mejor
    adoptada = dict(escala_c=0.4, f=0.2, tau_w=30, a_humeda=0, a_seca=100, ancho=80, g0=0.1)
    print(f"Mejor con caudal de base: RMSE entrenamiento {r:.3f}  {par}\nAdoptada (caudal del instante): {est.rmse(ec.predecir(D, adoptada, tr), D['OBS'][tr]):.3f}")
    obs, P, Q0 = D["OBS"][te], D["P"][te], D["Q0"][te]
    sub = {"todos": np.ones(len(te), bool), ">=5": P >= 5, ">=15": P >= 15, "subidas>=20": obs - Q0 >= 20, "seca": (P >= 5) & (Q0 < 5)}
    a, b = ec.predecir(D, adoptada, te), pred(par, te, QB)
    print("\nVALIDACIÓN 2023-2026 (RMSE / MAE / sesgo)      adoptada (caudal instante)     caudal de base")
    for k, s in sub.items():
        f = lambda p: f"{est.rmse(p[s], obs[s]):6.2f} /{np.abs(p[s] - obs[s]).mean():6.2f} /{(p[s] - obs[s]).mean():+7.2f}"
        print(f"  {k:12s} (n={s.sum():4d}) {f(a)}      {f(b)}")
    rng, s = np.random.default_rng(0), sub[">=5"]
    idx = rng.integers(0, s.sum(), (4000, s.sum()))
    dif = np.sqrt(((b[s] - obs[s]) ** 2)[idx].mean(1)) - np.sqrt(((a[s] - obs[s]) ** 2)[idx].mean(1))
    print(f"Diferencia de RMSE >=5 mm: {est.rmse(b[s], obs[s]) - est.rmse(a[s], obs[s]):+.2f}  IC90 [{np.percentile(dif,5):+.2f}, {np.percentile(dif,95):+.2f}]  mejora en el {100*(dif<0).mean():.0f} %")


if __name__ == "__main__":
    main()

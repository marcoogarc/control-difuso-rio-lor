"""Comprueba que la simulación vectorizada de calibracion_horaria.py reproduce ModeloCaudal.simular_zonas episodio a episodio."""
import os, sys
import numpy as np, pandas as pd
AQUI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, AQUI)
import calibracion_horaria as ch
from selectores import ModeloCaudal, cargar_parametros

d = pd.read_csv(os.path.join(AQUI, "datos", "datos_horarios.csv"), index_col=0, parse_dates=True)
P0 = cargar_parametros(); m = ModeloCaudal(P0)
P = ch.preparar(d, m, os.path.join(AQUI, "resultados", "horarios", "cache_cm.npz"))
q_vec = ch.simular(P, m, ch.actuales(P0))
Z = ch.zonas(d); q = d.q.values; pa = Z.mean(axis=0)
tau = int(round(P0["humedad_tau_d"]))
We = np.exp(-1.0 / (24 * tau)); W = np.zeros(len(d))
for t in range(1, len(d)): W[t] = W[t - 1] * We + pa[t - 1]
rng = np.random.default_rng(1)
idx = rng.choice(len(P["ev"]), 12, replace=False)
dif = []
for k in idx:
    ini, fin, fv = P["ev"][k]
    dias = [pa[ini - 24 * (j + 1):ini - 24 * j].sum() for j in range(5)]
    _, qs, _ = m.simular_zonas(Z[:, ini:fv + 1], max(q[ini - 1], 0.05), dias, q[ini - 25], humedad_mm=W[ini], hist_zonas=Z[:, ini - 24:ini], horas_extra=0)
    n = fv - ini + 1
    dif.append(np.abs(qs - q_vec[k, :n]).max())
    print(f"episodio {d.index[ini]:%Y-%m-%d %H}: máx |Δ| = {dif[-1]:.2e} m³/s (pico {qs.max():.1f})")
print("MÁXIMA DIFERENCIA:", max(dif))

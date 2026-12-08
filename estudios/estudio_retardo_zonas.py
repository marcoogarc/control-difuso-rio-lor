"""
Estudio: retardo del camino rápido por zonas (P018 cabecera, M035 tramo medio, A031 final de cuenca), un tercio del área cada una.
Uso:  python estudios/estudio_retardo_zonas.py        (NO toca parametros.json)

Cada zona recibe su lluvia; su escorrentía rápida C_z·V_z llega a Parada con un retardo L_z. La suma pasa por los mismos
embalses lineales del modelo. Se compara: sin retardo, un retardo único para toda la lluvia y un retardo distinto por zona,
sobre ventanas de evento de los datos horarios archivados del SAIH (octubre-noviembre de 2026).
La humedad y la lluvia previa son las de la cuenca (media); solo la intensidad de la lluvia que ve M1 es la de cada zona.
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
from selectores import ModeloCaudal, UMBRAL_LLUVIA

ZONAS = ["P018", "M035", "A031"]
HIST = 14                                   # horas de lluvia anteriores a la salida que aún están en tránsito
VENTANAS = [("2026-11-06 23:00", 120), ("2026-11-10 23:00", 96), ("2026-11-12 23:00", 96), ("2026-11-14 23:00", 72),
            ("2026-10-06 12:00", 60), ("2026-10-17 05:00", 60), ("2026-11-17 18:00", 48), ("2026-11-18 20:00", 60), ("2026-11-20 18:00", None)]
RANGO = (range(0, 19), range(0, 11), range(0, 5))        # retardos probados: P018, M035, A031


def preparar(d, m, t0, horas):
    i0 = d.index.get_loc(pd.Timestamp(t0))
    n = len(d) - i0 - 1 if horas is None else horas
    sl = slice(i0 + 1 - HIST, i0 + 1 + n)
    R = np.array([d[f"p_{z}"].fillna(0).values[sl] for z in ZONAS])               # zonas x (HIST + n)
    area = d.p_areal.fillna(0).values
    q = d.q.values
    prev = [float(area[i0 + 1 - 24 * (k + 1):i0 + 1 - 24 * k].sum()) for k in range(5)]
    W = float((area[:i0 + 1] * np.exp(-(i0 - np.arange(i0 + 1)) / 24.0 / m.hum_tau)).sum())
    q0, tend = max(q[i0], 0.05), m.tendencia_pct(max(q[i0], 0.05), q[i0 - 24])
    previa, e_w = m.lluvia_previa_ponderada(prev), np.exp(-1.0 / (24.0 * m.hum_tau))
    C = np.zeros_like(R)
    pa, w = previa, W
    for t in range(R.shape[1]):
        ia = R[:, t].mean()
        if t >= HIST:
            for z in range(3):
                C[z, t] = m.coef_escorrentia(R[z, t], pa, q0, tend, w) if R[z, t] > UMBRAL_LLUVIA else 0.0
            pa, w = m.beta * pa + ia, w * e_w + ia
        else:                                                        # horas previas: estado de la salida, sin actualizar
            for z in range(3):
                C[z, t] = m.coef_escorrentia(R[z, t], pa, q0, tend, w) if R[z, t] > UMBRAL_LLUVIA else 0.0
    return dict(R=R, C=C, q0=q0, obs=q[i0 + 1:i0 + 1 + n], n=n)


def correr(m, v, lags, f=None):
    R, C, n = v["R"], v["C"], v["n"]
    vol = R * (m.area / 3.0) / 3.6                                   # m³/s equivalentes de cada zona
    rapida = C * vol
    entrada = np.zeros(n)
    for z in range(3):
        for t in range(n):
            j = HIST + t - lags[z]
            if j >= 0:
                entrada[t] += rapida[z, j]
    lenta = (f if f is not None else m.f_inf) * ((1 - C) * vol).sum(axis=0)[HIST:]
    a = np.exp(-1.0 / m.k_rapido)
    S, r1, r2, q = (v["q0"] / m.c) ** (1 / m.m), 0.0, 0.0, np.empty(n)
    for t in range(n):
        r1 = a * r1 + (1 - a) * entrada[t]
        r2 = a * r2 + (1 - a) * r1
        S = max(S + lenta[t] - m.c * S ** m.m, 1e-9)
        q[t] = r2 + m.c * S ** m.m
    return q


def rmse(v, q):
    return float(np.sqrt(np.nanmean((q - v["obs"]) ** 2)))


def main():
    d = pd.read_csv(os.path.join(RAIZ, "datos", "datos_horarios.csv"), index_col=0, parse_dates=True)
    m = ModeloCaudal()
    m.PASOS_CACHE = (0.1, 1.0, 0.5, 4.0)
    V = [preparar(d, m, t0, h) for t0, h in VENTANAS]
    cache = {}

    def por_ventana(lags):
        if lags not in cache:
            cache[lags] = [rmse(v, correr(m, v, lags)) for v in V]
        return cache[lags]

    total = lambda lags: float(np.sqrt(np.mean(np.square(por_ventana(lags)))))
    print("Ventanas:", ", ".join(f"{t[5:10]} {t[11:13]}h" for t, _ in VENTANAS))
    combos = [l for l in itertools.product(*RANGO) if l[0] >= l[1] >= l[2]]
    base = total((0, 0, 0))
    unico = min(((total((L, L, L)), L) for L in range(0, 13)), key=lambda x: x[0])
    zonas = min(((total(l), l) for l in combos), key=lambda x: x[0])
    print(f"\nRMSE horario conjunto (m³/s):  sin retardo {base:.2f} | retardo único {unico[0]:.2f} (L = {unico[1]} h) | por zonas {zonas[0]:.2f} "
          f"(P018 {zonas[1][0]} h, M035 {zonas[1][1]} h, A031 {zonas[1][2]} h)")
    print("\nPor ventana (RMSE):   " + "  ".join(f"{t[5:10]}" for t, _ in V and VENTANAS))
    for nombre, lags in (("sin retardo", (0, 0, 0)), (f"único {unico[1]} h", (unico[1],) * 3), (f"zonas {zonas[1]}", zonas[1])):
        print(f"{nombre:26s}" + "".join(f"{x:8.2f}" for x in por_ventana(lags)))
    print("\nSensibilidad: mejor RMSE conjunto fijando cada retardo")
    for i, z in enumerate(ZONAS):
        s = {}
        for l in combos:
            s[l[i]] = min(s.get(l[i], 9e9), total(l))
        print(f"  {z}: " + "  ".join(f"{k}h {v:.2f}" for k, v in sorted(s.items())))
    pk = lambda lags: [(round(float(np.nanmax(v['obs'])), 1), round(float(correr(m, v, lags).max()), 1), int(np.argmax(correr(m, v, lags)) - np.nanargmax(v['obs']))) for v in V]
    print("\n(pico obs, pico modelo, error de hora del pico en h) con retardos por zonas:", pk(zonas[1]))
    print("                                          sin retardo:", pk((0, 0, 0)))
    # fuera de muestra: ajustar SIN las dos ventanas nuevas y evaluar en ellas
    ent = [i for i, (t, _) in enumerate(VENTANAS) if t not in ("2026-11-18 20:00", "2026-11-20 18:00")]
    mejor = min(combos, key=lambda l: np.sqrt(np.mean(np.square([por_ventana(l)[i] for i in ent]))))
    print(f"\nFUERA DE MUESTRA: ajuste con las ventanas hasta el 17-nov -> {mejor}; RMSE en las dos olas nuevas:",
          [round(por_ventana(mejor)[i], 2) for i in range(len(V)) if i not in ent], "| sin retardo:", [round(por_ventana((0, 0, 0))[i], 2) for i in range(len(V)) if i not in ent])


if __name__ == "__main__" and "--dinamico" not in sys.argv:
    main()


# ------------------------------------------------------------------ RETARDO QUE DEPENDE DEL CAUDAL (el agua viaja más deprisa con más caudal)
def correr_dinamico(m, v, lags, kappa, qref=8.0):
    """L_z(t) = L_z · (qref / q(t-1))^kappa, con el caudal simulado en el instante en que cae la lluvia. Cada hora de escorrentía rápida se
    libera en la hora t + L_z(t) (se conserva la masa)."""
    R, C, n = v["R"], v["C"], v["n"]
    vol = R * (m.area / 3.0) / 3.6
    rapida = C * vol
    lenta = m.f_inf * ((1 - C) * vol).sum(axis=0)[HIST:]
    lag = lambda z, qs: int(round(lags[z] * min(1.6, (qref / max(qs, 0.5)) ** kappa)))
    llegada = np.zeros(n + 80)
    for j in range(HIST):                                           # lluvia anterior a la salida, aún en tránsito
        for z in range(3):
            a = (j - HIST) + lag(z, v["q0"])
            if 0 <= a < len(llegada):
                llegada[a] += rapida[z, j]
    a_ = np.exp(-1.0 / m.k_rapido)
    S, r1, r2, q = (v["q0"] / m.c) ** (1 / m.m), 0.0, 0.0, np.empty(n)
    for t in range(n):
        qs = q[t - 1] if t > 0 else v["q0"]
        for z in range(3):
            a = t + lag(z, qs)
            if a < len(llegada):
                llegada[a] += rapida[z, HIST + t]
        r1 = a_ * r1 + (1 - a_) * llegada[t]
        r2 = a_ * r2 + (1 - a_) * r1
        S = max(S + lenta[t] - m.c * S ** m.m, 1e-9)
        q[t] = r2 + m.c * S ** m.m
    return q


def main_dinamico():
    d = pd.read_csv(os.path.join(RAIZ, "datos", "datos_horarios.csv"), index_col=0, parse_dates=True)
    m = ModeloCaudal(); m.PASOS_CACHE = (0.1, 1.0, 0.5, 4.0)
    V = [preparar(d, m, t0, h) for t0, h in VENTANAS]
    conj = lambda f: float(np.sqrt(np.mean([rmse(v, f(v)) ** 2 for v in V])))
    print("Retardo estático (referencia): mejor por zonas RMSE 4.77 con (18, 8, 4) h")
    res = []
    for kappa in (0.0, 0.25, 0.5, 0.75, 1.0):
        for lags in itertools.product((8, 12, 16, 20, 24, 30), (4, 6, 8, 10, 12), (0, 2, 4, 6)):
            if lags[0] >= lags[1] >= lags[2]:
                res.append((conj(lambda v: correr_dinamico(m, v, lags, kappa)), kappa, lags))
    res.sort(key=lambda x: x[0])
    for r, k, l in res[:6]:
        print(f"  RMSE {r:.2f}  kappa {k}  retardos a 8 m³/s {l}")
    for k in (0.0, 0.25, 0.5, 0.75, 1.0):
        r, kk, l = min((x for x in res if x[1] == k), key=lambda x: x[0]); print(f"mejor con kappa {k}: RMSE {r:.2f} {l}")
    r, k, l = res[0]
    print("\nMejor dinámico, por ventana:", [round(rmse(v, correr_dinamico(m, v, l, k)), 2) for v in V])
    print("Picos (obs, modelo, error de hora):", [(round(float(np.nanmax(v['obs'])), 1), round(float(correr_dinamico(m, v, l, k).max()), 1),
                                                  int(np.argmax(correr_dinamico(m, v, l, k)) - np.nanargmax(v['obs']))) for v in V])
    ent = [i for i, (t, _) in enumerate(VENTANAS) if t not in ("2026-11-18 20:00", "2026-11-20 18:00")]
    VV = [V[i] for i in ent]
    mejor = min(((np.sqrt(np.mean([rmse(v, correr_dinamico(m, v, ll, kk)) ** 2 for v in VV])), kk, ll) for _, kk, ll in res[:60]), key=lambda x: x[0])
    print(f"FUERA DE MUESTRA: ajuste hasta el 17-nov (entre los 60 mejores) -> kappa {mejor[1]}, {mejor[2]}; RMSE en las 2 olas nuevas:",
          [round(rmse(V[i], correr_dinamico(m, V[i], mejor[2], mejor[1])), 2) for i in range(len(V)) if i not in ent])


if __name__ == "__main__" and "--dinamico" in sys.argv:
    main_dinamico()

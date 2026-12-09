"""
Calibración y validación HORARIA por episodios del modelo completo (M1 + compuerta de humedad + tres zonas con retardo) - Río Lor en Parada.
Uso:  python calibracion_horaria.py [--lazo] [--sin-exponente] [--caudal-base] [--retardos 6,3,1] [--curva [--kr]] [--equilibrado] [--deficit] [--constante] [--sin-compuerta] [--tau-w días] [--folds N [--procesos P] [--final]] [--salida carpeta]
Lee datos/datos_horarios.csv (preparado por datos_horarios.py). NO toca parametros.json: escribe parametros_horarios.json en la carpeta
de salida (resultados/horarios por defecto), que se copia a mano sobre parametros.json cuando la validación convence.

Protocolo (el mismo que con datos diarios): se calibra con los episodios anteriores a CORTE y se valida con los posteriores.
Un episodio = lluvia areal separada por >= 12 h secas con >= 5 mm; se simula desde la hora anterior a la lluvia con la lluvia MEDIDA
de cada zona hasta 72 h después de la lluvia (o hasta que empieza otro episodio). La zona media (M035) existe solo desde junio de 2026:
antes se sustituye por la media de P018 y A031 (M035 ≈ 0,47·P018 + 0,43·A031, correlación diaria 0,94).

Parámetros calibrados (con los que el modelo no puede identificar a escala diaria):
  escala_c, exponente (C = escala_c · C_M1^exponente), f_infiltracion, K rápido, retardo de cada zona,
  memoria, umbrales y anchura de la compuerta de humedad, y su mínimo.
La ley de recesión (a, b) NO se recalibra: se comprobó con 237 recesiones limpias de 5 días (RMSE de ln Q = 0,040).
La simulación está vectorizada entre episodios; la comprobación frente a ModeloCaudal.simular_zonas está en estudios/.
Con --lazo (el modelo adoptado) M1 recibe en cada hora el caudal y la tendencia simulados: se calibra con una tabla precalculada del sistema
difuso (interpolada), y las cifras que se publican se calculan después con el propio ModeloCaudal (estudios/evaluar_modelo_en_produccion.py).
"""
import json
import os
import sys
import time
from datetime import date

import numpy as np
import pandas as pd
from scipy import optimize

from selectores import ModeloCaudal, UMBRAL_LLUVIA, cargar_parametros

AQUI = os.path.dirname(os.path.abspath(__file__))
H = 24                                   # horas de lluvia anteriores al episodio cuyo agua puede seguir en tránsito
P_MIN, SECO, UMBRAL_H, COLA, COLA_MIN = 5.0, 12, 0.1, 72, 12
CORTE = pd.Timestamp("2023-01-01")
CM_MIN, CM_MAX = 0.07, 0.844444          # rango de la salida del sistema difuso (centroide)
TAUS_W = [10, 15, 20, 30, 45, 60, 90]    # días de memoria de la humedad que se prueban
UMBRALES_CAUDAL = {"p90 (27 m³/s)": 27.0, "p95 (40 m³/s)": 40.0, "p99 (95 m³/s)": 95.0}


# ------------------------------------------------------------------ DATOS Y EPISODIOS
def zonas(d):
    zp, za = d.p_P018.fillna(0).values, d.p_A031.fillna(0).values
    zm = np.where(d.p_M035.notna(), d.p_M035.values, (zp + za) / 2)
    return np.vstack([zp, zm, za])       # orden de ESTACIONES: cabecera, tramo medio, final


def detectar(pa, q, cola_min=COLA_MIN):
    n = len(pa)
    tramos, i = [], 0
    while i < n:
        if pa[i] < UMBRAL_H:
            i += 1
            continue
        ini = fin = i
        j = i + 1
        while j < n and j - fin <= SECO:
            if pa[j] >= UMBRAL_H:
                fin = j
            j += 1
        tramos.append((ini, fin))
        i = j
    ev = []
    for k, (ini, fin) in enumerate(tramos):
        sig = tramos[k + 1][0] if k + 1 < len(tramos) else n
        fv = min(fin + COLA, sig - 1, n - 1)
        if pa[ini:fin + 1].sum() < P_MIN or ini < 24 * 40 or np.isnan(q[ini - 1]) or fv - fin < cola_min or np.isnan(q[ini:fv + 1]).mean() > 0.05:
            continue
        ev.append((ini, fin, fv))
    return ev


def _cm_evento(coef, beta, R, q0, tend, previa0):
    """C bruto de M1 (sin escala ni compuerta) de un episodio: matriz 3 zonas x horas. R es la lluvia por zona de ese episodio."""
    previa = np.full(R.shape[1], float(previa0))
    for j in range(H + 1, R.shape[1]):
        previa[j] = beta * previa[j - 1] + R[:, j - 1].mean()
    z, j = np.nonzero(R > UMBRAL_LLUVIA)
    out = np.zeros_like(R)
    out[z, j] = coef(R[z, j], previa[j], np.full(len(j), q0), np.full(len(j), tend))
    return out


def _mapear(funcion, tareas, procesos):
    """En paralelo donde existe 'fork' (Linux, macOS); en serie en Windows, que no puede heredar el estado del proceso."""
    import multiprocessing as mp
    if "fork" not in mp.get_all_start_methods():
        return [funcion(t) for t in tareas]
    with mp.get_context("fork").Pool(procesos) as pool:
        return pool.map(funcion, tareas, chunksize=1)


def preparar(d, m, ruta_cache, procesos=4):
    Z = zonas(d)
    pa = Z.mean(axis=0)
    q = d.q.values
    ev = detectar(pa, q)
    E = len(ev)
    T = max(fv - ini + 1 for ini, _, fv in ev)
    N = H + T
    R, CM = np.zeros((E, 3, N)), np.zeros((E, 3, N))
    obs, te = np.full((E, T), np.nan), np.zeros(E, int)
    q0, tend, qb, q24 = np.zeros(E), np.zeros(E), np.zeros(E), np.zeros(E)
    Wp = {tau: np.zeros((E, N)) for tau in TAUS_W}
    Wf = {}
    for tau in TAUS_W:
        e = np.exp(-1.0 / (24 * tau))
        W = np.zeros(len(d))
        for t in range(1, len(d)):
            W[t] = W[t - 1] * e + pa[t - 1]
        Wf[tau] = W
    previa0 = np.zeros(E)
    for k, (ini, fin, fv) in enumerate(ev):
        n_k = fv - ini + 1
        te[k] = n_k
        R[k, :, :H + n_k] = Z[:, ini - H:fv + 1]
        obs[k, :n_k] = pd.Series(q[ini:fv + 1]).interpolate().bfill().ffill().values
        q0[k] = max(q[ini - 1], 0.05)
        tend[k] = m.tendencia_pct(q0[k], q[ini - 25])
        q24[k] = q0[k] if np.isnan(q[ini - 25]) else q[ini - 25]
        qb[k] = np.nanmin(q[max(ini - 168, 0):ini])
        previa0[k] = m.lluvia_previa_ponderada([pa[ini - 24 * (j + 1):ini - 24 * j].sum() for j in range(5)])
        for tau in TAUS_W:
            Wp[tau][k, :H] = Wf[tau][ini]
            Wp[tau][k, H:H + n_k] = Wf[tau][ini:fv + 1]
    # caché por episodio (clave: hora de inicio) con la salida cruda del sistema difuso
    guardado = dict(np.load(ruta_cache)) if os.path.exists(ruta_cache) else {}
    guardado = {k_: v for k_, v in guardado.items() if k_.startswith("e")}
    falta = [k for k, (ini, _, _) in enumerate(ev) if f"e{ini}" not in guardado or guardado[f"e{ini}"].shape != (3, H + te[k])]
    if falta:
        print(f"  calculando la salida del sistema difuso para {len(falta)} episodios nuevos de {E} (solo la primera vez)...", flush=True)
        sys.path.insert(0, os.path.join(AQUI, "estudios"))
        from difuso_vectorizado import crear          # la misma inferencia que scikit-fuzzy, sobre miles de entradas a la vez
        coef = crear(m)
        for k in falta:
            guardado[f"e{ev[k][0]}"] = _cm_evento(coef, m.beta, R[k, :, :H + te[k]], q0[k], tend[k], previa0[k])
        os.makedirs(os.path.dirname(ruta_cache), exist_ok=True)
        np.savez(ruta_cache, **guardado)
    for k, (ini, _, _) in enumerate(ev):
        CM[k, :, :H + te[k]] = guardado[f"e{ini}"]
    return dict(ev=ev, R=R, CM=CM, obs=obs, te=te, q0=q0, qb=qb, tend=tend, q24=q24, previa0=previa0, Wp=Wp, T=T, N=N, fechas=[d.index[i] for i, _, _ in ev])


# ------------------------------------------------------------------ REALIMENTACIÓN: tabla de M1 y simulación hora a hora
def _rejilla(puntos):
    g = np.array(puntos, float)
    return np.sort(np.r_[g, (g[:-1] + g[1:]) / 2])           # los quiebros de los conjuntos y un punto intermedio entre cada dos


REJILLA = [_rejilla(g) for g in (
    [0, .25, .5, .75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 30],        # lluvia mm/h
    [0, 2, 4, 5.5, 7, 8.5, 10, 12, 14, 15, 17, 20, 22, 24, 26, 28, 200],                                       # lluvia previa mm
    [0, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 19, 22, 25, 28, 31, 34, 37, 40, 500],                         # caudal m³/s
    [-60, -20, -8, -6.5, -5, -3.5, -2, -1, 0, 1, 2, 3.5, 5, 6.5, 8, 20, 150])]                                 # tendencia %
PASO = np.cumprod([1] + [len(g) for g in REJILLA[:0:-1]])[::-1]
_TABLA = {}


def tabla_m1(m):
    """Salida de M1 (sin escala ni compuerta) en toda la rejilla; se calcula una vez por proceso, por trozos para no pedir memoria de golpe."""
    if not _TABLA:
        sys.path.insert(0, os.path.join(AQUI, "estudios"))
        from difuso_vectorizado import crear
        exacto = ModeloCaudal(cargar_parametros())
        exacto.PASOS_CACHE = (1e-6,) * 4                     # sin redondear las entradas: la tabla se interpola
        coef = crear(exacto)
        forma = [len(g) for g in REJILLA]
        total = int(np.prod(forma))
        T = np.empty(total)
        for a in range(0, total, 8000):
            ind = np.unravel_index(np.arange(a, min(a + 8000, total)), forma)
            T[a:a + 8000] = coef(*[g[i] for g, i in zip(REJILLA, ind)])
        _TABLA["m1"] = T
    return _TABLA["m1"]


def m1_interpolado(tabla, *entradas):
    """Interpolación lineal en las cuatro dimensiones (lluvia, previa, caudal, tendencia)."""
    ind, peso = [], []
    for g, x in zip(REJILLA, entradas):
        x = np.clip(x, g[0], g[-1])
        i = np.clip(np.searchsorted(g, x, side="right") - 1, 0, len(g) - 2)
        ind.append(i)
        peso.append((x - g[i]) / (g[i + 1] - g[i]))
    base = sum(i * p for i, p in zip(ind, PASO))
    valores = [tabla[base + sum(((c >> dim) & 1) * PASO[dim] for dim in range(4))] for c in range(16)]
    for dim in range(4):                                     # se colapsa una dimensión cada vez
        valores = [a + peso[dim] * (b - a) for a, b in zip(valores[0::2], valores[1::2])]
    return valores[0]


def recortar(P, sel):
    """Solo los episodios de sel (y hasta el más largo): la simulación con realimentación va hora a hora y así tarda menos."""
    guardados = P.setdefault("_recortes", {})
    clave = np.asarray(sel).tobytes()
    if clave not in guardados:
        T = int(P["te"][sel].max())
        guardados[clave] = dict(T=T, te=P["te"][sel], obs=P["obs"][sel][:, :T], R=P["R"][sel][:, :, :H + T], CM=P["CM"][sel][:, :, :H], q0=P["q0"][sel],
                                q24=P["q24"][sel], previa0=P["previa0"][sel], Wp={k: v[sel][:, :H + T] for k, v in P["Wp"].items()})
    return guardados[clave]


def _simular_lazo(P, m, par):
    """Como simular(), pero M1 ve en cada hora el caudal y la tendencia SIMULADOS (la compuerta sigue con el caudal inicial)."""
    tabla = tabla_m1(m)
    E, T = len(P["q0"]), P["T"]
    R = P["R"][:, :, :H + T]
    if "_previa" not in P:                                   # lluvia previa de M1 hora a hora: solo depende de la lluvia
        previa = np.repeat(P["previa0"][:, None], H + T, axis=1)
        for j in range(H + 1, H + T):
            previa[:, j] = m.beta * previa[:, j - 1] + R[:, :, j - 1].mean(axis=1)
        P["_previa"] = previa
    previa = P["_previa"]
    a = par["a_humeda"] + (par["a_seca"] - par["a_humeda"]) * np.clip((10.0 - P["q0"]) / 5.0, 0.0, 1.0)
    G = par["g0"] + (1 - par["g0"]) * np.clip((P["Wp"][par["tau_w"]][:, :H + T] - a[:, None]) / par["ancho"], 0.0, 1.0)
    vol = R * par.get("kr", 1.0) * (m.area / 3.0) / 3.6
    C = np.zeros_like(R)
    C[:, :, :H] = np.minimum(1.0, par["escala_c"] * P["CM"][:, :, :H] ** par["exponente"] * G[:, None, :H])    # agua ya en tránsito: entradas del inicio
    hay = R > UMBRAL_LLUVIA
    serie = np.empty((E, 25 + T))                            # columna 25 + t = caudal de la hora t; las 25 primeras son anteriores
    serie[:, :25] = np.linspace(P["q24"], P["q0"], 25).T
    al = np.exp(-1.0 / par["k_rapido"])
    S = (P["q0"] / m.c) ** (1.0 / m.m)
    r1, r2 = np.zeros(E), np.zeros(E)
    for t in range(T):
        e, z = np.nonzero(hay[:, :, H + t])
        if len(e):
            q_in = serie[:, 24 + t]
            tend = np.clip((q_in - serie[:, t]) / np.maximum(q_in, 0.05) * 100.0, -60, 150)
            bruto = m1_interpolado(tabla, R[e, z, H + t], previa[e, H + t], q_in[e], tend[e])
            C[e, z, H + t] = np.minimum(1.0, par["escala_c"] * bruto ** par["exponente"] * G[e, H + t])
        ent = sum(C[:, z_, H - lag + t] * vol[:, z_, H - lag + t] for z_, lag in enumerate(par["lags"]))
        lenta = par["f"] * ((1 - C[:, :, H + t]) * vol[:, :, H + t]).sum(axis=1)
        r1 = al * r1 + (1 - al) * ent
        r2 = al * r2 + (1 - al) * r1
        S = np.maximum(S + lenta - m.c * S ** m.m, 1e-9)
        serie[:, 25 + t] = r2 + m.c * S ** m.m
    return serie[:, 25:]


# ------------------------------------------------------------------ SIMULACIÓN VECTORIZADA
def simular(P, m, par, caudal_base=False):
    """Caudal horario (episodios x horas) con los parámetros de `par`. Equivale a ModeloCaudal.simular_zonas para cada episodio."""
    if par.get("lazo"):
        return _simular_lazo(P, m, par)
    E, T = len(P["ev"]), P["T"]
    ref = P["qb"] if caudal_base else P["q0"]
    mu_bajo = np.clip((10.0 - ref) / 5.0, 0.0, 1.0)
    a = par["a_humeda"] + (par["a_seca"] - par["a_humeda"]) * mu_bajo
    if par.get("a_def"):        # déficit de largo plazo: pertenencia a «cuenca agotada» = 1 con W90 = 0, 0 con W90 >= w90_ref
        mu_def = np.clip((par["w90_ref"] - P["Wp"][90][:, 0]) / par["w90_ref"], 0.0, 1.0)
        a = a + par["a_def"] * mu_def
    G = par["g0"] + (1 - par["g0"]) * np.clip((P["Wp"][par["tau_w"]] - a[:, None]) / par["ancho"], 0.0, 1.0)
    CM = P["CM"]
    if par.get("constante"):    # línea base A: el mismo C en todas las horas con lluvia (sin sistema difuso)
        c_base = np.where(CM > 0, par["escala_c"], 0.0)
    elif par.get("curva"):        # suelo, techo y forma de C libres: lo en la salida mínima del difuso (0,07), hi en la máxima (0,844)
        u = np.clip((CM - CM_MIN) / (CM_MAX - CM_MIN), 0.0, 1.0)
        c_base = np.where(CM > 0, par["lo"] + (par["hi"] - par["lo"]) * u ** par["gamma"], 0.0)
    else:
        c_base = par["escala_c"] * CM ** par["exponente"]
    C = np.minimum(1.0, c_base * G[:, None, :])
    vol = P["R"] * par.get("kr", 1.0) * (m.area / 3.0) / 3.6
    rapida = C * vol
    ent = sum(rapida[:, z, H - L:H - L + T] for z, L in enumerate(par["lags"]))
    lenta = par["f"] * ((1 - C) * vol)[:, :, H:].sum(axis=1) * G[:, H:] ** par.get("kappa", 0.0)
    al = np.exp(-1.0 / par["k_rapido"])
    S = (P["q0"] / m.c) ** (1.0 / m.m)
    r1 = np.zeros(E)
    r2 = np.zeros(E)
    q = np.empty((E, T))
    for t in range(T):
        r1 = al * r1 + (1 - al) * ent[:, t]
        r2 = al * r2 + (1 - al) * r1
        S = np.maximum(S + lenta[:, t] - m.c * S ** m.m, 1e-9)
        q[:, t] = r2 + m.c * S ** m.m
    return q


def metricas(P, q, sel):
    te, obs = P["te"][sel], P["obs"][sel]
    qs = q[sel]
    mask = np.arange(P["T"])[None, :] < te[:, None]
    o, s = obs[mask], qs[mask]
    nse = 1 - ((s - o) ** 2).sum() / ((o - o.mean()) ** 2).sum()
    lo, ls = np.log(o + 1), np.log(s + 1)
    nse_log = 1 - ((ls - lo) ** 2).sum() / ((lo - lo.mean()) ** 2).sum()
    po = np.nanmax(obs, axis=1)
    ps = np.array([qs[i, :te[i]].max() for i in range(len(te))])
    to = np.array([np.nanargmax(obs[i, :te[i]]) for i in range(len(te))])
    ts = np.array([qs[i, :te[i]].argmax() for i in range(len(te))])
    return dict(n=int(len(te)), NSE=float(nse), NSE_log=float(nse_log), RMSE=float(np.sqrt(((s - o) ** 2).mean())), MAE=float(np.abs(s - o).mean()),
                sesgo=float((s - o).mean()), razon_pico_med=float(np.median(ps / po)), razon_pico_p25=float(np.percentile(ps / po, 25)),
                razon_pico_p75=float(np.percentile(ps / po, 75)), dt_pico_med=float(np.median(ts - to)), dt_pico_abs_med=float(np.median(np.abs(ts - to))),
                pico_en_3h=float((np.abs(ts - to) <= 3).mean()), po=po, ps=ps, dt=ts - to)


def componentes(P, q, sel):
    """Cuatro errores que se combinan en el objetivo: NSE, NSE de ln(Q+1), error relativo del pico por episodio (|ln razón|) y de la hora del pico."""
    te, obs = P["te"][sel], P["obs"][sel]
    qs = q[sel]
    mask = np.arange(P["T"])[None, :] < te[:, None]
    o, s_ = obs[mask], qs[mask]
    nse = 1 - ((s_ - o) ** 2).sum() / ((o - o.mean()) ** 2).sum()
    lo, ls = np.log(o + 1), np.log(s_ + 1)
    nse_log = 1 - ((ls - lo) ** 2).sum() / ((lo - lo.mean()) ** 2).sum()
    qm = np.where(mask, qs, -1.0)
    om = np.where(mask, obs, -1.0)
    po, ps = om.max(axis=1), qm.max(axis=1)
    dt = np.abs(qm.argmax(axis=1) - om.argmax(axis=1))
    return nse, nse_log, float(np.mean(np.abs(np.log(ps / po)))), float(np.mean(np.minimum(dt, 12) / 12.0))


PESOS = (0.35, 0.20, 0.25, 0.20)       # NSE, NSE log, pico relativo por episodio, hora del pico


EQUILIBRADO = False                     # --equilibrado: el objetivo es la media de los de tres clases de caudal previo (seca, media, húmeda)
CLASES_Q0 = ((0.0, 5.0), (5.0, 15.0), (15.0, 1e9))


def _valor(c):
    nse, nse_log, e_pico, e_hora = c
    return PESOS[0] * (1 - nse) + PESOS[1] * (1 - nse_log) + PESOS[2] * e_pico + PESOS[3] * e_hora


def objetivo(x, P, m, sel, caudal_base, con_exponente):
    par = decodificar(x, con_exponente)
    if par.get("lazo"):
        sub = recortar(P, sel)
        return _valor(componentes(sub, _simular_lazo(sub, m, par), np.arange(len(sel))))
    q = simular(P, m, par, caudal_base)
    if EQUILIBRADO:
        q0s, tot, n = P["q0"][sel], 0.0, 0
        for lo, hi in CLASES_Q0:
            s_ = sel[(q0s >= lo) & (q0s < hi)]
            if len(s_) >= 5:
                tot, n = tot + _valor(componentes(P, q, s_)), n + 1
        return tot / n
    return _valor(componentes(P, q, sel))


NOMBRES = ["escala_c", "exponente", "f", "k_rapido", "L_cabecera", "L_medio", "L_final", "tau_w", "a_humeda", "a_seca", "ancho", "g0"]
LIMITES = [(0.05, 1.6), (0.5, 3.0), (0.0, 1.0), (2.0, 8.0), (0, 24), (0, 16), (0, 8), (0, len(TAUS_W) - 1e-6), (0, 60), (0, 300), (10, 150), (0.0, 0.6)]
LAGS_FIJOS = None                       # p. ej. [6, 3, 1]: no se calibran los retardos
CONSTANTE = False                       # --constante: C único en vez de la salida del difuso (línea base)
DEFICIT = False                         # --deficit: x[12] = a_def (mm que sube el umbral con cuenca agotada), x[13] = w90_ref (mm)
LAZO = False                            # --lazo: M1 ve en cada hora el caudal y la tendencia simulados
CURVA = False                           # --curva: x[0]=techo hi, x[1]=forma gamma, x[12]=suelo lo, x[13]=kappa (infiltración ∝ G^kappa)


def decodificar(x, con_exponente=True):
    L = list(LAGS_FIJOS) if LAGS_FIJOS else sorted([int(round(x[4])), int(round(x[5])), int(round(x[6]))], reverse=True)       # la cabecera tarda más que el final
    par = dict(escala_c=x[0], exponente=x[1] if con_exponente else 1.0, f=x[2], k_rapido=x[3], lags=L, tau_w=TAUS_W[int(x[7])],
               a_humeda=x[8], a_seca=max(x[9], x[8]), ancho=x[10], g0=x[11])
    if CONSTANTE:
        par["constante"] = True
    if LAZO:
        par["lazo"] = True
    if DEFICIT and not CURVA:
        par.update(a_def=x[12], w90_ref=x[13])
    if CURVA:
        par.update(curva=True, hi=max(x[0], x[12]), lo=x[12], gamma=x[1], kappa=x[13])
        if len(x) > 14:
            par["kr"] = x[14]
    return par


def vector_actual(base):
    """El modelo en uso, escrito como vector de parámetros (para evaluar su objetivo)."""
    x = [base["escala_c"], 1.0, base["f"], base["k_rapido"], *base["lags"], TAUS_W.index(base["tau_w"]) if base["tau_w"] in TAUS_W else 3,
         base["a_humeda"], base["a_seca"], base["ancho"], base["g0"]]
    if DEFICIT and not CURVA:
        x = x + [0.0, 100.0]
    if CURVA:
        x = [base["escala_c"] * CM_MAX] + x[1:] + [base["escala_c"] * CM_MIN, 0.0] + ([1.0] if len(LIMITES) > 14 else [])
    return np.array(x)


def actuales(p):
    return dict(lazo=bool(p.get("realimentacion")), escala_c=p["escala_c"], exponente=1.0, f=p["f_infiltracion"], k_rapido=p["k_rapido_h"], lags=list(p["retardos_zonas_h"]),
                tau_w=int(round(p["humedad_tau_d"])), a_humeda=p["humedad_a_humeda"], a_seca=p["humedad_a_seca"], ancho=p["humedad_ancho"], g0=p["humedad_g0"])


def par_desde_json(j):
    """Parámetros de un parametros_horarios.json (o parametros.json) en el formato de simular()."""
    par = dict(escala_c=j["escala_c"], exponente=j.get("exponente_c", 1.0), f=j["f_infiltracion"], k_rapido=j["k_rapido_h"], lags=list(j["retardos_zonas_h"]),
               tau_w=int(round(j["humedad_tau_d"])), a_humeda=j["humedad_a_humeda"], a_seca=j["humedad_a_seca"], ancho=j["humedad_ancho"], g0=j["humedad_g0"])
    if j.get("c_constante"):
        par["constante"] = True
    if j.get("realimentacion"):
        par["lazo"] = True
    if "deficit_largo_plazo" in j:
        par.update(a_def=j["deficit_largo_plazo"]["a_def"], w90_ref=j["deficit_largo_plazo"]["w90_ref"])
    if "curva_c" in j:
        par.update(curva=True, lo=j["curva_c"]["suelo"], hi=j["curva_c"]["techo"], gamma=j["curva_c"]["forma"], kappa=j.get("kappa_infiltracion", 0.0), kr=j.get("factor_lluvia", 1.0))
    return par


def avisos(po, ps, umbral):
    a, b, c = int(((po >= umbral) & (ps >= umbral)).sum()), int(((po < umbral) & (ps >= umbral)).sum()), int(((po >= umbral) & (ps < umbral)).sum())
    return a, c, b, (a / (a + c) if a + c else None), (b / (a + b) if a + b else None)


def tabla(nombre, mt, mv):
    f = lambda x: f"{x:7.2f}"
    print(f"{nombre:34s}" + "".join(f(mt[k]) for k in ("NSE", "NSE_log", "RMSE")) + "  |" + "".join(f(mv[k]) for k in ("NSE", "NSE_log", "RMSE", "MAE", "sesgo"))
          + f"  | pico: razón {mv['razon_pico_med']:.2f} [{mv['razon_pico_p25']:.2f}-{mv['razon_pico_p75']:.2f}], |Δt| {mv['dt_pico_abs_med']:.0f} h, ±3h {100 * mv['pico_en_3h']:.0f} %")


def main(salida, con_exponente=True, caudal_base=False):
    t0 = time.time()
    d = pd.read_csv(os.path.join(AQUI, "datos", "datos_horarios.csv"), index_col=0, parse_dates=True)
    P0 = cargar_parametros()
    m = ModeloCaudal(P0)
    os.makedirs(salida, exist_ok=True)
    P = preparar(d, m, os.path.join(salida, "cache_cm.npz"))
    fechas = pd.DatetimeIndex(P["fechas"])
    tr, te = np.where(fechas < CORTE)[0], np.where(fechas >= CORTE)[0]
    print(f"Datos {d.index[0]:%d/%m/%Y} - {d.index[-1]:%d/%m/%Y}: {len(fechas)} episodios (>= {P_MIN:g} mm) -> entrenamiento {len(tr)} (antes de {CORTE:%d/%m/%Y}), validación {len(te)}")
    pers = np.repeat(P["q0"][:, None], P["T"], axis=1)
    base = actuales(P0)
    q_base = simular(P, m, base, caudal_base)

    lim = [tuple(b) for b in LIMITES]
    f = lambda x: objetivo(x, P, m, tr, caudal_base, con_exponente)
    print(f"\nCalibrando ({'con' if con_exponente else 'sin'} exponente, referencia de la compuerta: {'caudal de base' if caudal_base else 'caudal inicial'})...")
    res = optimize.differential_evolution(f, lim, popsize=14, maxiter=90, tol=1e-6, seed=3, polish=False, updating="immediate", mutation=(0.4, 1.0), recombination=0.8)
    par = decodificar(res.x, con_exponente)
    q_cal = simular(P, m, par, caudal_base)
    print(f"  listo en {time.time() - t0:.0f} s; objetivo de entrenamiento {res.fun:.4f} (con los parámetros actuales: {f(vector_actual(base)):.4f})")
    print("  parámetros calibrados:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in par.items()})

    print(f"\n{'':34s}{'ENTRENAMIENTO':>22s}  |{'VALIDACIÓN (desde 2023)':>42s}")
    print(f"{'':34s}{'NSE':>7s}{'NSEln':>7s}{'RMSE':>7s}  |{'NSE':>7s}{'NSEln':>7s}{'RMSE':>7s}{'MAE':>7s}{'sesgo':>7s}")
    res_m = {}
    for nombre, q in (("Persistencia (caudal inicial)", pers), ("Parámetros en uso (parametros.json)", q_base), ("Calibrado con datos horarios", q_cal)):
        mt, mv = metricas(P, q, tr), metricas(P, q, te)
        tabla(nombre, mt, mv)
        res_m[nombre] = (mt, mv)
    # por tamaño de episodio (validación)
    print("\nVALIDACIÓN por tamaño del episodio (pico observado):")
    po = res_m["Calibrado con datos horarios"][1]["po"]
    for nombre_t, lo, hi in (("pico < 10 m³/s", 0, 10), ("10-25", 10, 25), ("25-60", 25, 60), (">= 60 m³/s", 60, 1e9)):
        s_ = te[(po >= lo) & (po < hi)]
        if len(s_) < 3:
            continue
        linea = f"  {nombre_t:16s} n={len(s_):3d} |"
        for nombre, q in (("actual", q_base), ("calibrado", q_cal)):
            mv = metricas(P, q, s_)
            linea += f" {nombre}: razón de pico {mv['razon_pico_med']:.2f}, |Δt| {mv['dt_pico_abs_med']:.0f} h, RMSE {mv['RMSE']:.1f} |"
        print(linea)
    print("\nAVISOS en validación (un caso por episodio, según su pico): aciertos / fallidos / falsas alarmas, POD, FAR")
    for u_nombre, u in UMBRALES_CAUDAL.items():
        for nombre in ("Parámetros en uso (parametros.json)", "Calibrado con datos horarios"):
            mv = res_m[nombre][1]
            a, c_, b, pod, far = avisos(mv["po"], mv["ps"], u)
            print(f"  {u_nombre:16s} {nombre:32s} {a:2d} / {c_:2d} / {b:2d}   POD {'-' if pod is None else f'{pod:.2f}'}   FAR {'-' if far is None else f'{far:.2f}'}")

    # tabla de episodios de validación y gráfica
    mv_c, mv_b = res_m["Calibrado con datos horarios"][1], res_m["Parámetros en uso (parametros.json)"][1]
    pd.DataFrame(dict(inicio=fechas[te], pico_obs=mv_c["po"].round(2), pico_actual=mv_b["ps"].round(2), pico_calibrado=mv_c["ps"].round(2), dt_actual_h=mv_b["dt"], dt_calibrado_h=mv_c["dt"])).to_csv(
        os.path.join(salida, "validacion_episodios.csv"), index=False, date_format="%Y-%m-%d %H:%M")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))
        lim_ = [1, max(mv_c["po"].max(), mv_c["ps"].max(), mv_b["ps"].max()) * 1.2]
        ax[0].scatter(mv_c["po"], mv_b["ps"], s=26, color="#9a9a9a", label="parámetros actuales")
        ax[0].scatter(mv_c["po"], mv_c["ps"], s=26, color="#2a78d6", label="calibrado con datos horarios")
        ax[0].plot(lim_, lim_, "k--", lw=0.8); ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("pico observado (m³/s)"); ax[0].set_ylabel("pico simulado (m³/s)")
        ax[0].set_title("Validación: pico de cada episodio"); ax[0].legend(); ax[0].grid(alpha=.3, which="both")
        ax[1].hist([mv_b["dt"], mv_c["dt"]], bins=np.arange(-24.5, 25.5, 3), color=["#9a9a9a", "#2a78d6"], label=["actual", "calibrado"])
        ax[1].set_xlabel("hora del pico simulado − observada (h)"); ax[1].set_title("Error de la hora del pico (validación)"); ax[1].legend(); ax[1].grid(alpha=.3)
        fig.tight_layout(); fig.savefig(os.path.join(salida, "validacion.png"), dpi=90); plt.close(fig)
    except Exception as exc:
        print("  (sin gráfica:", exc, ")")

    nuevos = dict(P0)
    nuevos.update(escala_c=round(par["escala_c"], 4), f_infiltracion=round(par["f"], 4), k_rapido_h=round(par["k_rapido"], 3), retardos_zonas_h=par["lags"],
                  humedad_tau_d=float(par["tau_w"]), humedad_a_humeda=round(par["a_humeda"], 2), humedad_a_seca=round(par["a_seca"], 2),
                  humedad_ancho=round(par["ancho"], 2), humedad_g0=round(par["g0"], 4), exponente_c=round(par["exponente"], 4), caudal_base_compuerta=bool(caudal_base), realimentacion=bool(par.get("lazo")))
    if par.get("constante"):
        nuevos["c_constante"] = True
    if par.get("a_def"):
        nuevos["deficit_largo_plazo"] = dict(a_def=round(par["a_def"], 2), w90_ref=round(par["w90_ref"], 2))
    if par.get("curva"):
        nuevos.update(curva_c=dict(suelo=round(par["lo"], 4), techo=round(par["hi"], 4), forma=round(par["gamma"], 4)), kappa_infiltracion=round(par["kappa"], 4),
                      factor_lluvia=round(par.get("kr", 1.0), 4))
    nuevos["calibracion_horaria"] = dict(fecha=str(date.today()), datos=f"{d.index[0].date()} a {d.index[-1].date()}", corte_validacion=str(CORTE.date()), episodios_entrenamiento=len(tr),
                                         episodios_validacion=len(te), objetivo="0,35·(1-NSE) + 0,20·(1-NSE ln) + 0,25·media|ln(pico sim/pico obs)| + 0,20·media(|Δt pico|/12 h)",
                                         validacion={k: {kk: (None if isinstance(vv, np.ndarray) else vv) for kk, vv in v[1].items() if not isinstance(vv, np.ndarray)} for k, v in res_m.items()})
    with open(os.path.join(salida, "parametros_horarios.json"), "w", encoding="utf-8") as fh:
        json.dump(nuevos, fh, indent=2, ensure_ascii=False)
    print(f"\nParámetros propuestos en {os.path.join(salida, 'parametros_horarios.json')} (parametros.json NO se ha tocado).  Tiempo total {time.time() - t0:.0f} s")


# ------------------------------------------------------------------ VALIDACIÓN CRUZADA POR AÑOS HIDROLÓGICOS
_CV = {}


def _ajustar(tarea):
    nombre, sel = tarea
    P, m, cb, ce = _CV["P"], _CV["m"], _CV["cb"], _CV["ce"]
    r = optimize.differential_evolution(lambda x: objetivo(x, P, m, sel, cb, ce), [tuple(b) for b in LIMITES], popsize=12, maxiter=80, tol=1e-6, seed=3,
                                        polish=False, updating="immediate", mutation=(0.4, 1.0), recombination=0.8)
    return nombre, r.x, r.fun


def _linea(nombre, mv):
    return (f"  {nombre:30s}{mv['NSE']:7.2f}{mv['NSE_log']:7.2f}{mv['RMSE']:7.2f}{mv['MAE']:7.2f}{mv['sesgo']:7.2f}   pico: razón {mv['razon_pico_med']:.2f} "
            f"[{mv['razon_pico_p25']:.2f}-{mv['razon_pico_p75']:.2f}], |Δt| {mv['dt_pico_abs_med']:.0f} h, ±3h {100 * mv['pico_en_3h']:.0f} %")


def informe(P, qs, sel, titulo):
    print(f"\n{titulo}  (n = {len(sel)} episodios)\n  {'':30s}{'NSE':>7s}{'NSEln':>7s}{'RMSE':>7s}{'MAE':>7s}{'sesgo':>7s}")
    ms = {k: metricas(P, q, sel) for k, q in qs.items()}
    for k, mv in ms.items():
        print(_linea(k, mv))
    po = list(ms.values())[-1]["po"]
    print("  por tamaño del episodio (razón de pico mediana | RMSE):")
    for nombre_t, lo, hi in (("pico < 10 m³/s", 0, 10), ("10-25", 10, 25), ("25-60", 25, 60), (">= 60 m³/s", 60, 1e9)):
        s_ = sel[(po >= lo) & (po < hi)]
        if len(s_) < 3:
            continue
        print(f"    {nombre_t:15s} n={len(s_):3d} | " + " | ".join(f"{k}: {metricas(P, q, s_)['razon_pico_med']:.2f}, {metricas(P, q, s_)['RMSE']:.1f}" for k, q in qs.items()))
    print("  avisos por episodio, según su pico (aciertos / fallidos / falsas alarmas, POD, FAR):")
    for u_nombre, u in UMBRALES_CAUDAL.items():
        print(f"    {u_nombre:14s}" + " | ".join(f"{k}: {a}/{c}/{b} POD {'-' if pod is None else f'{pod:.2f}'} FAR {'-' if far is None else f'{far:.2f}'}"
                                                  for k, mv in ms.items() for a, c, b, pod, far in [avisos(mv['po'], mv['ps'], u)]))
    return ms


def cruzada(salida, folds, con_exponente=True, caudal_base=False, procesos=4, final=False):
    import multiprocessing as mp
    t0 = time.time()
    d = pd.read_csv(os.path.join(AQUI, "datos", "datos_horarios.csv"), index_col=0, parse_dates=True)
    P0 = cargar_parametros()
    m = ModeloCaudal(P0)
    os.makedirs(salida, exist_ok=True)
    P = preparar(d, m, os.path.join(salida, "cache_cm.npz"))
    fechas = pd.DatetimeIndex(P["fechas"])
    E = len(fechas)
    wy = np.where(fechas.month >= 9, fechas.year + 1, fechas.year)           # año hidrológico: 1 sep - 31 ago
    grupo = wy % folds
    print(f"Datos {d.index[0]:%d/%m/%Y} - {d.index[-1]:%d/%m/%Y}: {E} episodios, {folds} grupos de años hidrológicos")
    for g in range(folds):
        print(f"  grupo {g}: años {sorted(set(wy[grupo == g]))}  ({(grupo == g).sum()} episodios)")
    _CV.update(P=P, m=m, cb=caudal_base, ce=con_exponente)
    tareas = [("todos", np.arange(E))] if final else [(f"grupo {g}", np.where(grupo != g)[0]) for g in range(folds)] + [("todos", np.arange(E))]
    sol = {}
    for nombre, x, fun in _mapear(_ajustar, tareas, min(procesos, len(tareas))):
        sol[nombre] = (x, fun)
        print(f"  ajustado {nombre} ({time.time() - t0:.0f} s)", flush=True)

    if final:                      # solo el ajuste con todos los episodios (la validación es la cruzada, ya hecha con la misma estructura)
        par = decodificar(sol["todos"][0], con_exponente)
        nuevos = dict(P0)
        nuevos.update(escala_c=round(par["escala_c"], 4), f_infiltracion=round(par["f"], 4), k_rapido_h=round(par["k_rapido"], 3), retardos_zonas_h=par["lags"],
                      humedad_tau_d=float(par["tau_w"]), humedad_a_humeda=round(par["a_humeda"], 2), humedad_a_seca=round(par["a_seca"], 2),
                      humedad_ancho=round(par["ancho"], 2), humedad_g0=round(par["g0"], 4), exponente_c=round(par["exponente"], 4), caudal_base_compuerta=bool(caudal_base), realimentacion=bool(par.get("lazo")))
        q_f = simular(P, m, par, caudal_base)
        nuevos["calibracion_horaria"] = dict(fecha=str(date.today()), datos=f"{d.index[0].date()} a {d.index[-1].date()}", episodios=E, ajuste="final con todos los episodios",
                                             nse_dentro_de_muestra=round(float(metricas(P, q_f, np.arange(E))["NSE"]), 3), validacion_fuera_de_muestra="ver la validación cruzada por años (--folds 2), misma estructura")
        with open(os.path.join(salida, "parametros_horarios.json"), "w", encoding="utf-8") as fh:
            json.dump(nuevos, fh, indent=2, ensure_ascii=False)
        print("Ajuste final:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in par.items()}, f"| NSE dentro de muestra {nuevos['calibracion_horaria']['nse_dentro_de_muestra']} | {time.time() - t0:.0f} s")
        return
    q_oof = np.zeros((E, P["T"]))
    for g in range(folds):
        idx = np.where(grupo == g)[0]
        q_oof[idx] = simular(P, m, decodificar(sol[f"grupo {g}"][0], con_exponente), caudal_base)[idx]
    par_todos = decodificar(sol["todos"][0], con_exponente)
    q_todos = simular(P, m, par_todos, caudal_base)
    base = actuales(P0)
    q_base = simular(P, m, base, caudal_base)
    pers = np.repeat(P["q0"][:, None], P["T"], axis=1)
    qs = {"persistencia": pers, "actual": q_base, "calibrado (fuera de grupo)": q_oof}

    ms_all = informe(P, qs, np.arange(E), "TODOS LOS EPISODIOS (el calibrado es siempre fuera de muestra; el actual se ajustó con datos diarios 2016-2022)")
    post = np.where(fechas >= CORTE)[0]
    informe(P, qs, post, "SOLO 2023-2026 (fuera de muestra para ambos)")
    informe(P, qs, np.where(fechas < CORTE)[0], "SOLO 2016-2022 (el actual estaba ajustado con estos años)")

    print("\nNSE fuera de muestra por grupo de años (actual | calibrado):")
    for g in range(folds):
        idx = np.where(grupo == g)[0]
        print(f"  grupo {g} ({len(idx):3d} episodios): {metricas(P, q_base, idx)['NSE']:.2f} | {metricas(P, q_oof, idx)['NSE']:.2f}")

    print("\nESTABILIDAD de los parámetros entre grupos (cada fila se ajustó sin ver sus años):")
    filas = {g: decodificar(sol[g][0], con_exponente) for g in sol}
    claves = [k for k in filas["todos"] if k != "lags"] + ["lags"]
    for k in claves:
        v = [filas[g][k] for g in filas if g != "todos"]
        if k == "lags":
            print(f"  {k:10s} todos: {filas['todos'][k]}   grupos: {[tuple(x) for x in v]}")
        else:
            v = np.array(v, float)
            print(f"  {k:10s} todos: {filas['todos'][k]:8.3f}   grupos: media {v.mean():8.3f}  dt {v.std():7.3f}  rango [{v.min():.3f}, {v.max():.3f}]")

    mv_c, mv_b = ms_all["calibrado (fuera de grupo)"], ms_all["actual"]
    pd.DataFrame(dict(inicio=fechas, grupo=grupo, pico_obs=mv_c["po"].round(2), pico_actual=mv_b["ps"].round(2), pico_calibrado=mv_c["ps"].round(2),
                      dt_actual_h=mv_b["dt"], dt_calibrado_h=mv_c["dt"])).to_csv(os.path.join(salida, "validacion_cruzada_episodios.csv"), index=False, date_format="%Y-%m-%d %H:%M")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))
        lim_ = [1, max(mv_c["po"].max(), mv_c["ps"].max(), mv_b["ps"].max()) * 1.2]
        ax[0].scatter(mv_c["po"], mv_b["ps"], s=14, color="#9a9a9a", label="parámetros actuales")
        ax[0].scatter(mv_c["po"], mv_c["ps"], s=14, color="#2a78d6", label="calibrado, fuera de muestra")
        ax[0].plot(lim_, lim_, "k--", lw=0.8); ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("pico observado (m³/s)"); ax[0].set_ylabel("pico simulado (m³/s)")
        ax[0].set_title("Pico de cada episodio (validación cruzada)"); ax[0].legend(); ax[0].grid(alpha=.3, which="both")
        ax[1].hist([mv_b["dt"], mv_c["dt"]], bins=np.arange(-24.5, 25.5, 3), color=["#9a9a9a", "#2a78d6"], label=["actual", "calibrado"])
        ax[1].set_xlabel("hora del pico simulado − observada (h)"); ax[1].set_title("Error de la hora del pico"); ax[1].legend(); ax[1].grid(alpha=.3)
        fig.tight_layout(); fig.savefig(os.path.join(salida, "validacion_cruzada.png"), dpi=90); plt.close(fig)
    except Exception as exc:
        print("  (sin gráfica:", exc, ")")

    par = par_todos
    nuevos = dict(P0)
    nuevos.update(escala_c=round(par["escala_c"], 4), f_infiltracion=round(par["f"], 4), k_rapido_h=round(par["k_rapido"], 3), retardos_zonas_h=par["lags"],
                  humedad_tau_d=float(par["tau_w"]), humedad_a_humeda=round(par["a_humeda"], 2), humedad_a_seca=round(par["a_seca"], 2),
                  humedad_ancho=round(par["ancho"], 2), humedad_g0=round(par["g0"], 4), exponente_c=round(par["exponente"], 4), caudal_base_compuerta=bool(caudal_base), realimentacion=bool(par.get("lazo")))
    if par.get("constante"):
        nuevos["c_constante"] = True
    if par.get("a_def"):
        nuevos["deficit_largo_plazo"] = dict(a_def=round(par["a_def"], 2), w90_ref=round(par["w90_ref"], 2))
    if par.get("curva"):
        nuevos.update(curva_c=dict(suelo=round(par["lo"], 4), techo=round(par["hi"], 4), forma=round(par["gamma"], 4)), kappa_infiltracion=round(par["kappa"], 4),
                      factor_lluvia=round(par.get("kr", 1.0), 4))
    nuevos["calibracion_horaria"] = dict(fecha=str(date.today()), datos=f"{d.index[0].date()} a {d.index[-1].date()}", validacion=f"cruzada por años hidrológicos, {folds} grupos",
                                         episodios=E, objetivo="0,35·(1-NSE) + 0,20·(1-NSE ln) + 0,25·media|ln(pico sim/pico obs)| + 0,20·media(|Δt pico|/12 h)",
                                         metricas_fuera_de_muestra={k: {kk: vv for kk, vv in v.items() if not isinstance(vv, np.ndarray)} for k, v in ms_all.items()})
    nuevos["calibracion_horaria"]["parametros_por_grupo"] = {str(g): decodificar(sol[f"grupo {g}"][0], con_exponente) for g in range(folds)}
    with open(os.path.join(salida, "parametros_horarios.json"), "w", encoding="utf-8") as fh:
        json.dump(nuevos, fh, indent=2, ensure_ascii=False)
    print(f"\nParámetros (ajuste con todos los episodios) en {os.path.join(salida, 'parametros_horarios.json')}; parametros.json NO se ha tocado.  Tiempo total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    args = sys.argv[1:]
    salida = os.path.join(AQUI, "resultados", "horarios")
    if "--salida" in args:
        k = args.index("--salida")
        salida = args[k + 1]
    if "--retardos" in args:
        LAGS_FIJOS = [int(v) for v in args[args.index("--retardos") + 1].split(",")]
    if "--lazo" in args:
        LAZO = True
        assert not {"--constante", "--curva", "--deficit", "--caudal-base", "--equilibrado"} & set(args), "opción no compatible con --lazo"
    if "--equilibrado" in args:
        EQUILIBRADO = True
    if "--deficit" in args:
        DEFICIT = True
        LIMITES += [(0.0, 150.0), (20.0, 200.0)]
    if "--constante" in args:
        CONSTANTE = True
        LIMITES[0], LIMITES[1] = (0.005, 0.8), (1.0, 1.0001)
    if "--sin-compuerta" in args:
        LIMITES[11] = (0.9999, 1.0)                # g0 = 1: la compuerta siempre abierta
    if "--tau-w" in args:
        k_ = TAUS_W.index(int(args[args.index("--tau-w") + 1]))
        LIMITES[7] = (k_, k_ + 1e-4)
    if "--curva" in args:
        CURVA = True
        LIMITES[0], LIMITES[1] = (0.1, 1.5), (0.5, 3.0)
        LIMITES += [(0.0, 0.4), (0.0, 1.0)]
        if "--kr" in args:
            LIMITES.append((0.8, 1.8))
    if "--exponente-1" in args and not CURVA:
        LIMITES[1] = (1.0, 1.0001)
    if "--folds" in args:
        cruzada(salida, int(args[args.index("--folds") + 1]), con_exponente="--sin-exponente" not in args, caudal_base="--caudal-base" in args,
                procesos=int(args[args.index("--procesos") + 1]) if "--procesos" in args else 4, final="--final" in args)
    else:
        main(salida, con_exponente="--sin-exponente" not in args, caudal_base="--caudal-base" in args)

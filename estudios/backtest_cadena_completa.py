"""Backtest de la cadena completa con PREVISIÓN real de lluvia (ICON-EU, Open-Meteo previous-runs) frente a lluvia observada.
Cada día a las 00:00 (hora local) se simula 48 h hacia delante con: caudal inicial y humedad OBSERVADOS en ese instante, y la lluvia de las 48 h siguientes
tomada de (a) los pluviómetros (referencia, 'obs'), (b) la mejor estimación del modelo ('dia0'), (c) la previsión emitida 1, 2 o 3 días antes ('dia1'..'dia3').
Se mide el pico y la hora del pico de cada emisión y los avisos por niveles empíricos (p90, p95, p99 del caudal horario, no oficiales).
Con --corregir, la lluvia prevista se multiplica por el factor de cada estación (lluvia medida / prevista con 1 día de antelación), calculado SIN el año
de cada emisión (validación dejando un año fuera); los factores de la aplicación (parametros.json, "correccion_prevision") son los de todos los años.
Uso: python estudios/backtest_cadena_completa.py [parametros_horarios.json] [--corregir] [--guardar ruta.csv]   (con un modelo de C constante usa un indicador de lluvia; con el difuso M1 recalcula la salida del sistema difuso para cada lluvia prevista, unos minutos más)"""
import json, os, sys
import numpy as np, pandas as pd
AQUI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, AQUI)
import calibracion_horaria as ch
from selectores import ModeloCaudal, cargar_parametros, UMBRAL_LLUVIA

_v = sys.argv[1:]
if "--guardar" in _v:
    del _v[_v.index("--guardar") + 1]
args = [a for a in _v if not a.startswith("--")]
ruta = args[0] if args else os.path.join(AQUI, "resultados", "horarios", "A2", "parametros_horarios.json")
j = json.load(open(ruta, encoding="utf-8")); par = ch.par_desde_json(j)
MODO = "C constante (indicador de lluvia)" if par.get("constante") else "difuso M1 (salida del sistema difuso con la lluvia prevista)"
d = pd.read_csv(os.path.join(AQUI, "datos", "datos_horarios.csv"), index_col=0, parse_dates=True)
f = pd.read_csv(os.path.join(AQUI, "datos", "prevision_historica_icon_eu.csv"), index_col=0, parse_dates=True)
f.index = f.index.tz_localize("UTC").tz_convert("Europe/Madrid").tz_localize(None)
f = f[~f.index.duplicated(keep="first")].reindex(d.index)
m = ModeloCaudal(cargar_parametros())
H, T, V = ch.H, 60, 48
Z = ch.zonas(d); q = d.q.values; n = len(d); pa = Z.mean(axis=0)
Wf = {}
for tau in ch.TAUS_W:
    e = np.exp(-1.0 / (24 * tau)); W = np.zeros(n)
    for t in range(1, n):
        W[t] = W[t - 1] * e + pa[t - 1]
    Wf[tau] = W
cods = ["P018", "M035", "A031"]


def factores_prevision(excluir_anio=None, lead="dia1"):
    """Lluvia medida / lluvia prevista por estación (horas con dato de las dos), sin el año excluir_anio."""
    X = np.vstack([f[f"{c}_{lead}"].values for c in cods])
    ok = ~np.isnan(X).any(axis=0) & ~np.isnan(Z).any(axis=0) & (d.index.year != excluir_anio)
    return Z[:, ok].sum(axis=1) / X[:, ok].sum(axis=1)


CORREGIR = "--corregir" in sys.argv
if CORREGIR:                                     # factor de cada hora: el calculado sin su año
    K = np.ones((3, n))
    for anio in sorted(set(d.index.year)):
        K[:, d.index.year == anio] = factores_prevision(anio)[:, None]
    print("Lluvia prevista corregida; factores con todos los años:", dict(zip(cods, factores_prevision().round(3))))


def escenario(lead):
    if lead == "obs":
        return Z
    if lead == "cero":
        return np.zeros_like(Z), None
    X = np.vstack([f[f"{c}_{lead}"].values for c in cods])
    X = np.where(np.isnan(X), 0.0, X) * (K if CORREGIR else 1.0)
    return X, np.isnan(X).any(axis=0)

emis = pd.date_range("2024-02-05", "2026-11-23", freq="D")
idx = np.array([d.index.get_loc(t) + 1 for t in emis])           # primera hora futura = la siguiente a las 00:00
idx = idx[(idx + T < n) & (idx >= 24 * 40)]
E = len(idx)
obs48 = np.array([q[i:i + V] for i in idx]); po, to = obs48.max(axis=1), obs48.argmax(axis=1)
lluvia_obs48 = np.array([pa[i:i + V].sum() for i in idx])


# --- salida cruda del sistema difuso para las lluvias previstas (solo si el modelo es el difuso M1); vectorizada, ver difuso_vectorizado.py
from difuso_vectorizado import crear as crear_difuso
Q0E = np.maximum(q[idx - 1], 0.05)
M_RAW = ModeloCaudal(cargar_parametros())
COEF = crear_difuso(M_RAW)
TEND = np.array([M_RAW.tendencia_pct(Q0E[k], q[idx[k] - 25]) for k in range(E)])
PREV0 = np.array([M_RAW.lluvia_previa_ponderada([pa[i - 24 * (j + 1):i - 24 * j].sum() for j in range(5)]) for i in idx])


def cm_difuso(R):
    N = R.shape[2]
    previa = np.empty((E, N)); p = PREV0.copy(); areal = R.mean(axis=1)
    for j in range(N):                      # la lluvia previa evoluciona con la lluvia del escenario desde la primera hora futura (j >= H), como en simular_zonas
        previa[:, j] = p
        if j >= H:
            p = M_RAW.beta * p + areal[:, j]
    kk, zz, jj = np.nonzero(R > UMBRAL_LLUVIA)
    CM = np.zeros_like(R)
    CM[kk, zz, jj] = COEF(R[kk, zz, jj], previa[kk, jj], Q0E[kk], TEND[kk])
    return CM


def simular_emisiones(Zesc):
    R = np.zeros((E, 3, H + T)); CM = np.zeros_like(R)
    for k, i in enumerate(idx):
        R[k, :, :H] = Z[:, i - H:i]; R[k, :, H:] = Zesc[:, i:i + T]
    CM = (R > UMBRAL_LLUVIA).astype(float) if par.get("constante") else cm_difuso(R)
    Wp = {}
    for tau in ch.TAUS_W:
        e = np.exp(-1.0 / (24 * tau)); W = np.zeros((E, H + T)); W[:, :H + 1] = Wf[tau][idx][:, None]
        pas = R[:, :, H:].mean(axis=1)
        for t in range(T - 1):
            W[:, H + t + 1] = e * W[:, H + t] + pas[:, t]
        Wp[tau] = W
    PP = dict(ev=[None] * E, T=T, q0=np.maximum(q[idx - 1], 0.05), qb=np.array([q[max(i - 168, 0):i].min() for i in idx]), R=R, CM=CM, Wp=Wp,
              q24=np.where(np.isnan(q[idx - 25]), Q0E, q[idx - 25]), previa0=PREV0)      # los dos últimos solo los usa la realimentación
    return ch.simular(PP, m, par)[:, :V]


UM = {"p90 (27 m³/s)": 27.0, "p95 (42 m³/s)": 42.0, "p99 (96 m³/s)": 96.0}
res = {}
print(f"Modelo: {MODO}")
print(f"{E} emisiones diarias a las 00:00 entre {d.index[idx[0]]:%d/%m/%Y} y {d.index[idx[-1]]:%d/%m/%Y}; modelo: {os.path.basename(os.path.dirname(ruta))}")
print(f"  días con >= 5 mm areales en las 48 h siguientes: {(lluvia_obs48 >= 5).sum()}; picos observados >= 27 / 42 / 96 m³/s: {(po >= 27).sum()} / {(po >= 42).sum()} / {(po >= 96).sum()}\n")
nombres = {"cero": "SIN LLUVIA (solo recesión)", "obs": "lluvia observada (referencia)", "dia0": "mejor estimación del modelo", "dia1": "previsión emitida 1 día antes", "dia2": "2 días antes", "dia3": "3 días antes"}
cab = f"{'lluvia usada':32s}{'RMSE48':>7s}{'MAE48':>7s}{'sesgo':>7s} |{'razón pico (días con lluvia)':>34s} |{'ΔTp med [p25,p75]':>20s} |"
print(cab + "".join(f"{u:>26s}" for u in UM))
print(" " * 100 + "".join(f"{'acierta/falla/falsa  CSI':>26s}" for _ in UM))
for lead, nombre in nombres.items():
    Zesc = escenario(lead)
    if lead != "obs":
        Zesc = Zesc[0]
    qs = simular_emisiones(Zesc); ps, ts = qs.max(axis=1), qs.argmax(axis=1)
    res[lead] = (qs, ps, ts)
    ll = lluvia_obs48 >= 5
    rmse = np.sqrt(((qs - obs48) ** 2).mean()); mae = np.abs(qs - obs48).mean(); sesgo = (qs - obs48).mean()
    rz = ps[ll] / po[ll]; dt = (ts - to)[ll]
    lin = f"{nombre:32s}{rmse:7.2f}{mae:7.2f}{sesgo:7.2f} |{np.median(rz):9.2f} [{np.percentile(rz, 25):4.2f}-{np.percentile(rz, 75):4.2f}] (n={ll.sum():3d}) |{np.median(dt):+4.0f} [{np.percentile(dt, 25):+3.0f},{np.percentile(dt, 75):+3.0f}] h |"
    for u, v in UM.items():
        a, c, b = int(((po >= v) & (ps >= v)).sum()), int(((po >= v) & (ps < v)).sum()), int(((po < v) & (ps >= v)).sum())
        lin += f"{a:6d} /{c:4d} /{b:4d}   {a / max(a + b + c, 1):4.2f}  "
    print(lin)
print("\nSOLO LAS EMISIONES EN QUE EL RÍO PARTE POR DEBAJO DEL UMBRAL (hay que anticipar que lo cruza; la persistencia no vale):")
q0e = q[idx - 1]
print(f"{'lluvia usada':32s}" + "".join(f"{u + '  n(q0<umbral), cruzan':>40s}" for u in UM))
print(" " * 32 + "".join(f"{'acierta/falla/falsa   CSI':>40s}" for _ in UM))
for lead, nombre in nombres.items():
    ps = res[lead][1]; lin = f"{nombre:32s}"
    for u, v in UM.items():
        s_ = q0e < v
        a, c, b = int(((po >= v) & (ps >= v) & s_).sum()), int(((po >= v) & (ps < v) & s_).sum()), int(((po < v) & (ps >= v) & s_).sum())
        lin += f"{s_.sum():9d} {int(((po >= v) & s_).sum()):4d}   {a:3d} /{c:4d} /{b:4d}   {a / max(a + b + c, 1):4.2f}   "
    print(lin)
if "--guardar" in sys.argv:
    out = pd.DataFrame({"emision": d.index[idx - 1], "po": po, "to": to, "lluvia48": lluvia_obs48, "q0": q[idx - 1], **{f"ps_{k}": v[1] for k, v in res.items()}, **{f"ts_{k}": v[2] for k, v in res.items()}})
    out.to_csv(sys.argv[sys.argv.index("--guardar") + 1], index=False); print("guardado", sys.argv[sys.argv.index("--guardar") + 1])

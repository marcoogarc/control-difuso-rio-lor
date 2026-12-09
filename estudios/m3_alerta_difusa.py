"""M3: nivel de alerta difuso a partir del pico previsto relativo al umbral. ¿Mejora a la regla de corte duro?
Entrada: r = pico previsto de las 48 h siguientes / umbral (río parte por debajo del umbral). Conjuntos anclados a la tabla de calibración empírica
(la probabilidad de cruce salta entre 0,8 y 1,0): 'lejos' (r<0,6-0,85), 'cerca' (0,6-1,15, centro 0,9), 'superado' (>0,95-1,2).
Consecuentes: probabilidad de cruce de cada conjunto (se estima con los años de entrenamiento: defuzzificación por altura = Mamdani con singletons).
Comparación por puntuación de Brier (menor = mejor), validación dejando un año fuera (2024, 2025, 2026), los tres niveles (27, 42 y 96 m³/s) reunidos.
Los consecuentes finales (todos los años) son los que lleva selectores.py en 'alerta_m3'; al final se comprueba que alerta.py da el mismo grado que este script.
Uso: python estudios/m3_alerta_difusa.py [backtest.csv] [--json salida.json]   (el JSON lleva las cifras que se publican)."""
import json, os, sys
import numpy as np, pandas as pd
AQUI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FICHERO = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "backtest_BLC.csv"     # backtest del modelo adoptado (con realimentación y lluvia prevista corregida); backtest_BL.csv = sin corregir, backtest_B.csv = sin realimentación, backtest_A2.csv = C constante
b = pd.read_csv(os.path.join(AQUI, "resultados", "horarios", FICHERO), parse_dates=["emision"])
LEADS = ("obs", "dia1", "dia2", "dia3")
def trap(x, a, b_, c, d):
    x = np.asarray(x, float); y = np.zeros_like(x)
    y = np.where((x >= b_) & (x <= c), 1.0, y)
    if b_ > a: y = np.where((x > a) & (x < b_), (x - a) / (b_ - a), y)
    if d > c: y = np.where((x > c) & (x < d), (d - x) / (d - c), y)
    return y
CONJ = {"lejos": (-1, -0.5, 0.6, 0.85), "cerca": (0.6, 0.9, 0.95, 1.15), "superado": (0.95, 1.2, 99, 100)}
def memb(r):
    M = np.vstack([trap(r, *p) for p in CONJ.values()]).T
    return M / np.maximum(M.sum(axis=1, keepdims=True), 1e-9)
def ajustar(M, y):
    # mínimos cuadrados con consecuentes en [0,1] (proyección simple)
    p = np.linalg.lstsq(M, y, rcond=None)[0]; return np.clip(p, 0.0, 1.0)
rows = []
for lead in LEADS:
    for U in (27.0, 42.0, 96.0):
        s = b[b.q0 < U]
        rows.append(pd.DataFrame(dict(lead=lead, U=U, anio=s.emision.dt.year.values, r=(s[f"ps_{lead}"] / U).values, y=(s.po >= U).astype(float).values)))
D = pd.concat(rows)
CIFRAS = dict(fichero=FICHERO, brier={}, fiabilidad=[], consecuentes={})
print(f"{'previsión':14s}{'casos':>7s}{'cruces':>8s} | {'Brier: clima':>13s}{'corte duro':>12s}{'difuso M3':>11s} | {'mejora del difuso sobre corte duro':>36s}")
for lead in LEADS:
    d = D[D.lead == lead]; sc = {"clima": [], "duro": [], "difuso": []}; ys = []
    probs = {}
    for anio in (2024, 2025, 2026):
        tr, te = d[d.anio != anio], d[d.anio == anio]
        p_clima = tr.y.mean()
        k_tr, k_te = (tr.r >= 1.0).values, (te.r >= 1.0).values
        p_duro = np.array([tr.y[~k_tr].mean(), tr.y[k_tr].mean()])
        pc = ajustar(memb(tr.r.values), tr.y.values)
        sc["clima"].append(((te.y - p_clima) ** 2).values); sc["duro"].append(((te.y.values - p_duro[k_te.astype(int)]) ** 2))
        sc["difuso"].append((te.y.values - memb(te.r.values) @ pc) ** 2); ys.append(te.y.values)
    br = {k: np.concatenate(v) for k, v in sc.items()}
    rng = np.random.default_rng(0); n = len(br["duro"]); ix = rng.integers(0, n, (3000, n))
    dif = br["difuso"][ix].mean(axis=1) - br["duro"][ix].mean(axis=1)
    print(f"{lead:14s}{n:7d}{int(np.concatenate(ys).sum()):8d} | {br['clima'].mean():13.4f}{br['duro'].mean():12.4f}{br['difuso'].mean():11.4f} | "
          f"{100 * (1 - br['difuso'].mean() / br['duro'].mean()):+6.1f} %  IC90 de la diferencia [{np.percentile(dif, 5):+.4f}, {np.percentile(dif, 95):+.4f}]")
    CIFRAS["brier"][lead] = dict(casos=int(n), cruces=int(np.concatenate(ys).sum()), clima=float(br["clima"].mean()), duro=float(br["duro"].mean()),
                               difuso=float(br["difuso"].mean()), p5=float(np.percentile(dif, 5)), p95=float(np.percentile(dif, 95)))
cons = {}
for lead in ("dia1", "dia2", "dia3"):
    d = D[D.lead == lead]; cons[lead] = ajustar(memb(d.r.values), d.y.values)
    print(f"Consecuentes con todos los años, previsión {lead}: " + ", ".join(f"{n} {v:.3f}" for n, v in zip(CONJ, cons[lead])))
d = D[D.lead == "dia1"]
print("Frecuencia de cruce observada vs grado del módulo alerta.py (previsión de 1 día, tres niveles reunidos):")
sys.path.insert(0, AQUI)
from selectores import PARAMETROS_POR_DEFECTO
from alerta import AlertaDifusa
a = AlertaDifusa(PARAMETROS_POR_DEFECTO["alerta_m3"])
for lo, hi in ((0, 0.6), (0.6, 0.8), (0.8, 1.0), (1.0, 1.25), (1.25, 99)):
    k = (d.r >= lo) & (d.r < hi)
    g = np.mean([a.grado(x) for x in d.r[k]]) if k.sum() else float("nan")
    print(f"   r {lo:4.2f}-{hi:5.2f}: {int(k.sum()):5d} casos, cruzan {100 * d.y[k].mean():5.1f} %, grado medio del módulo {100 * g:5.1f} %")
    CIFRAS["fiabilidad"].append(dict(desde=lo, hasta=hi, casos=int(k.sum()), cruzan=float(d.y[k].mean()), grado=float(g)))
CIFRAS["consecuentes"] = {lead: {n: float(v) for n, v in zip(CONJ, cons[lead])} for lead in cons}
if "--json" in sys.argv:
    with open(sys.argv[sys.argv.index("--json") + 1], "w", encoding="utf-8") as f:
        json.dump(CIFRAS, f, indent=1)
for n, v in zip(CONJ, cons["dia1"]):
    assert abs(PARAMETROS_POR_DEFECTO["alerta_m3"]["consecuentes_corto"][n] - v) < 0.0015, ("consecuente distinto", n, v)
for n, v in zip(CONJ, cons["dia3"]):
    assert abs(PARAMETROS_POR_DEFECTO["alerta_m3"]["consecuentes_largo"][n] - v) < 0.0015, ("consecuente distinto", n, v)
print("OK: los consecuentes de selectores.py (corto = dia1, largo = dia3) coinciden con los ajustados aquí.")

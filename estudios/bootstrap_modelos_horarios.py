"""Diferencias entre modelos con intervalo de confianza (bootstrap pareado por episodios) sobre la validación.
Uso: python estudios/bootstrap_modelos_horarios.py referencia=ruta.json otro=ruta.json [otro=ruta ...]
Para cada modelo distinto de la referencia: diferencia de RMSE, de NSE y del error relativo medio del pico (|ln razón|); positivo en RMSE/pico = peor que la referencia."""
import json, os, sys
import numpy as np, pandas as pd
AQUI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, AQUI)
import calibracion_horaria as ch
from selectores import ModeloCaudal, cargar_parametros

d = pd.read_csv(os.path.join(AQUI, "datos", "datos_horarios.csv"), index_col=0, parse_dates=True)
P0 = cargar_parametros(); m = ModeloCaudal(P0)
P = ch.preparar(d, m, os.path.join(AQUI, "resultados", "horarios", "cache_cm.npz"))
fechas = pd.DatetimeIndex(P["fechas"]); val = np.where(fechas >= ch.CORTE)[0]
mod = {}
for a in sys.argv[1:]:
    et, ruta = a.split("=", 1); j = json.load(open(ruta, encoding="utf-8"))
    mod[et] = ch.simular(P, m, ch.par_desde_json(j), bool(j.get("caudal_base_compuerta", False)))
mod["actual"] = ch.simular(P, m, ch.actuales(P0))


def por_episodio(q):
    te, obs = P["te"][val], P["obs"][val]
    mask = np.arange(P["T"])[None, :] < te[:, None]
    e2 = np.where(mask, (q[val] - obs) ** 2, 0).sum(axis=1)
    var = np.where(mask, obs, 0).sum() / mask.sum()
    sst = np.where(mask, (obs - var) ** 2, 0).sum(axis=1)
    po = np.where(mask, obs, -1).max(axis=1); ps = np.where(mask, q[val], -1).max(axis=1)
    return e2, sst, mask.sum(axis=1), np.abs(np.log(ps / po))


ref = list(mod)[0]
E = {k: por_episodio(q) for k, q in mod.items()}
rng = np.random.default_rng(1); n = len(val)
idx = rng.integers(0, n, (4000, n))
def rmse(e, k): return np.sqrt(e[0][k].sum(axis=1) / e[2][k].sum(axis=1))
def nse(e, k): return 1 - e[0][k].sum(axis=1) / e[1][k].sum(axis=1)
print(f"Referencia: {ref}  ({n} episodios de validación; IC 90 % por bootstrap pareado)")
print(f"{'modelo':12s}{'RMSE':>7s}{'NSE':>7s} |{'ΔRMSE vs ref':>26s} |{'ΔNSE vs ref':>24s} |{'Δ|ln razón pico|':>24s}   ref mejor en")
base = E[ref]
for k, e in E.items():
    full_r = np.sqrt(e[0].sum() / e[2].sum()); full_n = 1 - e[0].sum() / e[1].sum()
    if k == ref:
        print(f"{k:12s}{full_r:7.2f}{full_n:7.3f}"); continue
    dr = rmse(e, idx) - rmse(base, idx); dn = nse(e, idx) - nse(base, idx); dp = e[3][idx].mean(axis=1) - base[3][idx].mean(axis=1)
    f = lambda x: f"{x.mean():+.2f} [{np.percentile(x,5):+.2f},{np.percentile(x,95):+.2f}]"
    print(f"{k:12s}{full_r:7.2f}{full_n:7.3f} |{f(dr):>26s} |{f(dn):>24s} |{f(dp):>24s}   {100*(dr>0).mean():.0f} % (RMSE)")

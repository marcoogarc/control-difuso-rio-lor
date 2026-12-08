"""¿Hay información en los datos que explique los errores de pico del modelo simple (A2: C constante + compuerta)?
Residuo de cada episodio: ln(pico observado / pico simulado). Variables conocidas al EMPEZAR el episodio (o de la lluvia que cae durante él, que en
operación es la prevista). Se ajusta con 2016-2022 y se mide en 2023-2026: R² fuera de muestra y correlación de rango por variable."""
import json, os, sys
import numpy as np, pandas as pd
AQUI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, AQUI)
import calibracion_horaria as ch
from selectores import ModeloCaudal, cargar_parametros

ruta = sys.argv[1] if len(sys.argv) > 1 else os.path.join(AQUI, "resultados", "horarios", "A2", "parametros_horarios.json")
d = pd.read_csv(os.path.join(AQUI, "datos", "datos_horarios.csv"), index_col=0, parse_dates=True)
P0 = cargar_parametros(); m = ModeloCaudal(P0)
P = ch.preparar(d, m, os.path.join(AQUI, "resultados", "horarios", "cache_cm.npz"))
j = json.load(open(ruta, encoding="utf-8"))
q = ch.simular(P, m, ch.par_desde_json(j))
fechas = pd.DatetimeIndex(P["fechas"]); E = len(fechas)
po = np.nanmax(P["obs"], axis=1)
ps = np.array([q[k, :P["te"][k]].max() for k in range(E)])
y = np.log(po / ps)
Z = ch.zonas(d); pa = Z.mean(axis=0)
cum = np.concatenate([[0], np.cumsum(pa)])
F = {}
for k, (ini, fin, fv) in enumerate(P["ev"]):
    R = P["R"][k, :, ch.H:ch.H + (fin - ini + 1)]; ra = R.mean(axis=0)
    zon = R.sum(axis=1)
    F.setdefault("ln_mm", []).append(np.log(ra.sum()))
    F.setdefault("duracion_h", []).append(np.log(fin - ini + 1))
    F.setdefault("ln_imax", []).append(np.log(ra.max() + 0.1))
    F.setdefault("frac_cabecera", []).append(zon[0] / max(zon.sum(), 1e-9))
    F.setdefault("frac_rafaga>3mm/h", []).append(ra[ra > 3].sum() / max(ra.sum(), 1e-9))
    F.setdefault("ln_q0", []).append(np.log(P["q0"][k]))
    F.setdefault("ln_qbase7", []).append(np.log(P["qb"][k]))
    F.setdefault("tendencia", []).append(P["tend"][k])
    for tau in (10, 30, 90):
        F.setdefault(f"ln_W{tau}", []).append(np.log(P["Wp"][tau][k, 0] + 5))
    F.setdefault("lluvia_prev24h", []).append(np.log(cum[ini] - cum[ini - 24] + 1))
    F.setdefault("lluvia_prev7d", []).append(np.log(cum[ini] - cum[ini - 168] + 1))
    doy = fechas[k].dayofyear
    F.setdefault("estac_sin", []).append(np.sin(2 * np.pi * doy / 365.25)); F.setdefault("estac_cos", []).append(np.cos(2 * np.pi * doy / 365.25))
    F.setdefault("hora_inicio_sin", []).append(np.sin(2 * np.pi * fechas[k].hour / 24))
X = pd.DataFrame(F)
tr, te = np.where(fechas < ch.CORTE)[0], np.where(fechas >= ch.CORTE)[0]
print(f"Residuo ln(pico obs / pico sim) del modelo {os.path.basename(os.path.dirname(ruta))}: media {y[tr].mean():+.2f} (entrenamiento), {y[te].mean():+.2f} (validación); desviación típica {y[tr].std():.2f} / {y[te].std():.2f}")
print(f"  (ln razón de ±0,2 = ±22 %).  Dispersión del residuo que habría que explicar: error cuadrático medio {np.sqrt((y[te]**2).mean()):.2f} en validación\n")
print(f"{'variable':22s}{'rho entren.':>12s}{'rho valid.':>12s}")
from scipy.stats import spearmanr
res = []
for c in X.columns:
    r1, r2 = spearmanr(X[c].values[tr], y[tr])[0], spearmanr(X[c].values[te], y[te])[0]
    res.append((c, r1, r2))
for c, r1, r2 in sorted(res, key=lambda t: -abs(t[1])):
    marca = "  <- consistente" if abs(r1) > 0.15 and abs(r2) > 0.15 and np.sign(r1) == np.sign(r2) else ""
    print(f"{c:22s}{r1:12.2f}{r2:12.2f}{marca}")


def ridge(Xa, ya, lam):
    mu, sd = Xa.mean(0), Xa.std(0) + 1e-9
    A = np.hstack([np.ones((len(Xa), 1)), (Xa - mu) / sd]); I = np.eye(A.shape[1]); I[0, 0] = 0
    w = np.linalg.solve(A.T @ A + lam * I, A.T @ ya)
    return lambda Xb: np.hstack([np.ones((len(Xb), 1)), (Xb - mu) / sd]) @ w


def r2(ytrue, ypred): return 1 - ((ytrue - ypred) ** 2).sum() / ((ytrue - ytrue.mean()) ** 2).sum()
print("\nR² fuera de muestra del residuo con regresión regularizada (0 = nada explicable; 1 = todo):")
Xv = X.values
for lam in (1, 10, 50):
    mod = ridge(Xv[tr], y[tr], lam)
    print(f"  lineal con todas las variables, lambda={lam:3d}:  entrenamiento {r2(y[tr], mod(Xv[tr])):.2f}   validación {r2(y[te], mod(Xv[te])):.2f}")
for nombre, cols in (("solo humedad y caudal (W10,W30,W90,q0,qbase)", ["ln_W10", "ln_W30", "ln_W90", "ln_q0", "ln_qbase7"]),
                     ("solo la lluvia del episodio (mm, duración, imax, ráfaga, cabecera)", ["ln_mm", "duracion_h", "ln_imax", "frac_rafaga>3mm/h", "frac_cabecera"]),
                     ("solo estación", ["estac_sin", "estac_cos"])):
    ix = [list(X.columns).index(c) for c in cols]
    mod = ridge(Xv[tr][:, ix], y[tr], 10)
    print(f"  {nombre}:  validación {r2(y[te], mod(Xv[te][:, ix])):.2f}")
# errores por tercio de cada variable clave: ¿sesgo sistemático?
print("\nSesgo medio del residuo por tercil de la variable (entrenamiento+validación juntos, n por tercil ~150):")
for c in ("ln_imax", "ln_W90", "ln_q0", "frac_cabecera", "lluvia_prev7d"):
    t = pd.qcut(X[c], 3, labels=["bajo", "medio", "alto"])
    print(f"  {c:15s}", {g: round(float(y[t == g].mean()), 2) for g in ("bajo", "medio", "alto")})

"""Sistema difuso M1 vectorizado con numpy: la MISMA inferencia que scikit-fuzzy (pertenencias por interpolación lineal de la rejilla, Y = mínimo,
implicación por recorte, agregación por máximo, centroide por tramos de scikit-fuzzy) pero sobre miles de entradas a la vez. Sirve para los backtests,
donde el modelo debe evaluar el difuso cientos de miles de veces. El modelo en producción (selectores.py) sigue usando scikit-fuzzy.
Uso:  python estudios/difuso_vectorizado.py     (comprueba la equivalencia con ModeloCaudal.coef_escorrentia sobre 6.000 entradas)"""
import os, sys
import numpy as np
AQUI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, AQUI)
from selectores import ModeloCaudal, tabla_reglas, NIVELES_C

TERMINOS = {"lluvia": ("debil", "moderada", "fuerte"), "previa": ("seca", "humeda", "saturada"), "caudal": ("bajo", "medio", "alto"), "tendencia": ("bajando", "estable", "subiendo")}


def crear(m):
    """Devuelve coef(lluvia, previa, caudal, tendencia) -> C bruto de M1 (sin escala ni compuerta), con el mismo redondeo de entradas que la caché de scikit-fuzzy."""
    lluvia, previa, caudal, tendencia, C = m.variables
    var = {"lluvia": lluvia, "previa": previa, "caudal": caudal, "tendencia": tendencia}
    lim = {"lluvia": (0, 30), "previa": (0, 200), "caudal": (0, 500), "tendencia": (-60, 150)}
    paso = dict(zip(("lluvia", "previa", "caudal", "tendencia"), m.PASOS_CACHE))
    reglas = tabla_reglas()
    idx = {n: np.array([TERMINOS[n].index(r[i]) for r in reglas]) for i, n in enumerate(("caudal", "previa", "lluvia", "tendencia"))}
    niv = np.array([NIVELES_C.index(r[4]) for r in reglas])
    mfC = np.array([C[n].mf for n in NIVELES_C]); xC = C.universe
    dx = np.diff(xC)

    def coef(ll, pr, qq, te, trozo=40000):
        entradas = {"lluvia": np.asarray(ll, float).ravel(), "previa": np.asarray(pr, float).ravel(), "caudal": np.asarray(qq, float).ravel(), "tendencia": np.asarray(te, float).ravel()}
        n = len(entradas["lluvia"]); salida = np.empty(n)
        for a in range(0, n, trozo):
            sl = slice(a, a + trozo); mu = {}
            for nombre, v in var.items():
                x = np.clip(np.round(entradas[nombre][sl] / paso[nombre]) * paso[nombre], *lim[nombre])
                mu[nombre] = np.stack([np.interp(x, v.universe, v[t].mf) for t in TERMINOS[nombre]], axis=1)
            fuerza = np.minimum.reduce([mu["caudal"][:, idx["caudal"]], mu["previa"][:, idx["previa"]], mu["lluvia"][:, idx["lluvia"]], mu["tendencia"][:, idx["tendencia"]]])
            act = np.stack([fuerza[:, niv == k].max(axis=1) for k in range(len(NIVELES_C))], axis=1)
            agg = np.max(np.minimum(act[:, :, None], mfC[None, :, :]), axis=1)
            y1, y2 = agg[:, :-1], agg[:, 1:]
            area = 0.5 * dx * (y1 + y2)
            suma = y1 + y2
            momento = xC[:-1] + np.divide(2.0 / 3.0 * dx * (y2 + 0.5 * y1), suma, out=np.zeros_like(suma), where=suma > 0)
            salida[sl] = (momento * area).sum(axis=1) / np.fmax(area.sum(axis=1), np.finfo(float).eps)
        return salida
    return coef


if __name__ == "__main__":
    import time
    m = ModeloCaudal(); coef = crear(m)
    rng = np.random.default_rng(3)
    N = 6000
    X = np.column_stack([rng.uniform(0, 35, N), rng.uniform(0, 220, N), np.exp(rng.uniform(np.log(0.2), np.log(600), N)), rng.uniform(-80, 160, N)])
    m.escala_c = 1.0
    t0 = time.time(); ref = np.array([m.coef_escorrentia(*x) for x in X]); t1 = time.time() - t0
    t0 = time.time(); rap = coef(*X.T); t2 = time.time() - t0
    print(f"{N} entradas (incluidas algunas fuera de rango): scikit-fuzzy {t1:.1f} s, vectorizado {t2:.3f} s ({t1 / t2:.0f}x más rápido)")
    print(f"diferencia máxima |C_vectorizado - C_scikit-fuzzy| = {np.abs(rap - ref).max():.2e}")

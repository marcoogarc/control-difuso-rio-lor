"""¿Añade algo a la decisión de aviso, además del pico previsto, lo que sabemos en la emisión (tendencia del río, humedad, lluvia prevista, plazo del pico)?
Casos: emisiones diarias donde el caudal parte POR DEBAJO del umbral; objetivo: ¿el pico de las 48 h siguientes lo supera? Se compara el AUC del pico previsto solo
con el de una regresión logística con más variables, ajustada con 2024-2025 y medida en 2026 (fuera de muestra), para la previsión emitida 1 día antes."""
import os, sys
import numpy as np, pandas as pd
AQUI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FICHERO = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "backtest_BL.csv"      # backtest del modelo adoptado (con realimentación); backtest_B.csv = sin ella, backtest_A2.csv = C constante
b = pd.read_csv(os.path.join(AQUI, "resultados", "horarios", FICHERO), parse_dates=["emision"])
d = pd.read_csv(os.path.join(AQUI, "datos", "datos_horarios.csv"), index_col=0, parse_dates=True)
f = pd.read_csv(os.path.join(AQUI, "datos", "prevision_historica_icon_eu.csv"), index_col=0, parse_dates=True)
f.index = f.index.tz_localize("UTC").tz_convert("Europe/Madrid").tz_localize(None); f = f[~f.index.duplicated()].reindex(d.index)
q = d.q
pos = [d.index.get_loc(t) for t in b.emision]
b["tend24"] = [(q.iloc[i] - q.iloc[i - 24]) / max(q.iloc[i], 0.5) for i in pos]
b["tend6"] = [(q.iloc[i] - q.iloc[i - 6]) / max(q.iloc[i], 0.5) for i in pos]
pw = (d.p_P018 + d.p_A031) / 2
b["W10"] = [np.log(pw.iloc[max(i - 240, 0):i].sum() + 5) for i in pos]
for lead in ("dia1",):
    fa = (f[f"P018_{lead}"] + f[f"A031_{lead}"]) / 2
    b["llu_prev48"] = [np.log(fa.iloc[i:i + 48].sum() + 1) for i in pos]
    b["llu_prev12"] = [np.log(fa.iloc[i:i + 12].sum() + 1) for i in pos]
b["mes_sin"] = np.sin(2 * np.pi * b.emision.dt.dayofyear / 365.25); b["mes_cos"] = np.cos(2 * np.pi * b.emision.dt.dayofyear / 365.25)


def auc(y, s):
    o = np.argsort(s); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    # rangos medios para empates
    s_sorted = np.asarray(s)[o]; i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        r[o[i:j + 1]] = (i + j + 2) / 2; i = j + 1
    n1, n0 = y.sum(), (1 - y).sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def logit(Xa, ya, lam=3.0, it=300):
    mu, sd = Xa.mean(0), Xa.std(0) + 1e-9; A = np.hstack([np.ones((len(Xa), 1)), (Xa - mu) / sd]); w = np.zeros(A.shape[1])
    for _ in range(it):
        p = 1 / (1 + np.exp(-A @ w)); g = A.T @ (p - ya) + lam * np.r_[0, w[1:]]; Hh = (A.T * (p * (1 - p))) @ A + lam * np.eye(len(w)); w -= np.linalg.solve(Hh, g)
    return lambda Xb: np.hstack([np.ones((len(Xb), 1)), (Xb - mu) / sd]) @ w


print("ZONA GRIS: emisiones en que el río parte por debajo del umbral y el pico previsto (1 día antes) llega al menos al 40 % del umbral")
for U in (27.0, 42.0):
    s = b[(b.q0 < U) & (b.ps_dia1 >= 0.4 * U)].copy(); y = (s.po >= U).astype(int)
    r = s.ps_dia1 / U
    print(f"  umbral {U:.0f} m³/s: {len(s)} emisiones, {y.sum()} cruzan realmente; fracción que cruza según el pico previsto / umbral:")
    for lo, hi in ((0.4, 0.6), (0.6, 0.8), (0.8, 1.0), (1.0, 1.25), (1.25, 9)):
        k = (r >= lo) & (r < hi)
        if k.sum():
            print(f"     {lo:4.2f}-{hi:4.2f}: {k.sum():3d} emisiones, cruzan {int(y[k].sum()):3d} ({100 * y[k].mean():3.0f} %)")
    # AUC dentro de la zona gris, validación cruzada por años
    s["x_ps"] = np.log(s.ps_dia1 / U); s["x_q0"] = np.log(s.q0 / U)
    ext = ["x_ps", "x_q0", "tend24", "tend6", "W10", "llu_prev48", "llu_prev12"]
    aucs = {"solo pico previsto": [], "más variables": []}; ys, sc1, sc2 = [], [], []
    for anio in (2024, 2025, 2026):
        te = (s.emision.dt.year == anio).values; tr = ~te
        if y[te].sum() < 2 or y[tr].sum() < 4:
            continue
        m = logit(s[ext].values[tr], y.values[tr], lam=5.0)
        ys.append(y.values[te]); sc1.append(s.x_ps.values[te]); sc2.append(m(s[ext].values[te]))
    ys, sc1, sc2 = np.concatenate(ys), np.concatenate(sc1), np.concatenate(sc2)
    print(f"     AUC en la zona gris (validación dejando un año fuera): pico previsto solo {auc(ys, sc1):.2f}; con tendencia, humedad y lluvia prevista {auc(ys, sc2):.2f}  (n={len(ys)}, cruces={int(ys.sum())})")
print()
print(f"{'umbral':>8s}{'casos':>7s}{'cruces':>8s} | {'AUC pico previsto solo':>24s} {'AUC con más variables':>24s}   (fuera de muestra: entrena 2024-25, mide 2026; n cruces en 2026)")
for U in (27.0, 42.0):
    s = b[b.q0 < U].copy(); y = (s.po >= U).astype(int).values
    tr, te = (s.emision < "2026-01-01").values, (s.emision >= "2026-01-01").values
    s["x_ps"] = np.log(s.ps_dia1 / U + 0.05); s["x_q0"] = np.log(s.q0 / U)
    base = ["x_ps"]; ext = ["x_ps", "x_q0", "tend24", "tend6", "W10", "llu_prev48", "llu_prev12", "mes_sin", "mes_cos"]
    out = []
    for cols in (base, ext):
        X = s[cols].values
        m = logit(X[tr], y[tr]) if len(cols) > 1 else None
        sc = (m(X[te]) if m else X[te][:, 0])
        out.append(auc(y[te], sc))
    print(f"{U:8.0f}{len(s):7d}{y.sum():8d} | {out[0]:24.2f} {out[1]:24.2f}   (cruces en 2026: {y[te].sum()}, entrenamiento: {y[tr].sum()})")
print("\nAUC = probabilidad de que un cruce real reciba mayor puntuación que un no-cruce (0,5 = azar; 1 = separación perfecta).")

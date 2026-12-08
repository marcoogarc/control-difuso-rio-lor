"""
Análisis del histórico horario 2016-2026 (CHMS): catálogo de episodios de lluvia, efecto de los incendios de 2022 y señales de nieve.
Uso:  python estudios/analisis_eventos_horarios.py        (lee datos/datos_horarios.csv; escribe resultados/historico/)

Catálogo: un episodio = lluvia areal separada por >= 12 h secas, con >= 5 mm. Para cada uno: lluvia, caudal previo, humedad acumulada,
pico, hora del pico respecto a la lluvia y coeficiente de escorrentía observado C_obs = volumen escurrido por encima de la recesión
que habría seguido el río sin lluvia / volumen de lluvia (cota inferior: la ventana acaba 72 h tras la lluvia o al empezar otro episodio).
"""
import os
import sys

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SALIDA = os.path.join(RAIZ, "resultados", "historico")
AREA = 366.99
A_REC, B_REC = 0.000244, 1.894            # recesión de parametros.json (horas)
P_MIN, SECO, UMBRAL, COLA = 5.0, 12, 0.1, 72
INCENDIO = pd.Timestamp("2022-07-14")


def cargar():
    d = pd.read_csv(os.path.join(RAIZ, "datos", "datos_horarios.csv"), index_col=0, parse_dates=True)
    d = d["2016-09-01":]
    p = d.p_areal.fillna(0).values
    e = np.exp(-1.0 / (24 * 30))
    W = np.zeros(len(d))
    for t in range(1, len(d)):
        W[t] = W[t - 1] * e + p[t - 1]
    d["W30"] = W
    return d


def recesion(q0, n):
    q = np.empty(n)
    q[0] = q0
    for t in range(1, n):
        q[t] = max(q[t - 1] - A_REC * q[t - 1] ** B_REC, 0.05)
    return q


def catalogo(d):
    p, q = d.p_areal.fillna(0).values, d.q.values
    n = len(d)
    tramos, i = [], 0
    while i < n:
        if p[i] < UMBRAL:
            i += 1
            continue
        ini = fin = i
        j = i + 1
        while j < n and j - fin <= SECO:
            if p[j] >= UMBRAL:
                fin = j
            j += 1
        tramos.append((ini, fin))
        i = j
    filas = []
    for k, (ini, fin) in enumerate(tramos):
        mm = p[ini:fin + 1].sum()
        if mm < P_MIN or ini < 24 * 40 or np.isnan(q[ini - 1]):
            continue
        sig = tramos[k + 1][0] if k + 1 < len(tramos) else n
        fv = min(fin + COLA, sig - 1, n - 1)
        if fv - fin < 36 or np.isnan(q[ini:fv + 1]).mean() > 0.05:
            continue
        w = slice(ini, fv + 1)
        qq = pd.Series(q[w]).interpolate().values
        base = recesion(q[ini - 1], len(qq))
        exc = np.clip(qq - base, 0, None)
        h = np.arange(ini, fin + 1)
        centro = float((h * p[ini:fin + 1]).sum() / mm)
        ipk = int(np.argmax(qq)) + ini
        filas.append(dict(
            inicio=d.index[ini], fin=d.index[fin], mm=mm, horas=fin - ini + 1, imax=p[ini:fin + 1].max(),
            mm_P018=d.p_P018.iloc[ini:fin + 1].sum(), mm_A031=d.p_A031.iloc[ini:fin + 1].sum(),
            q0=q[ini - 1], qmin7=np.nanmin(q[max(ini - 168, 0):ini]), W30=d.W30.iloc[ini],
            pico=qq.max(), dq=qq.max() - q[ini - 1], t_pico=d.index[ipk], retardo_pico_h=ipk - centro, retardo_fin_h=ipk - fin,
            vexc_hm3=exc.sum() * 3600 / 1e6, c_obs=exc.sum() * 3600 / (mm * AREA * 1000), ventana_h=fv - ini + 1, cola_h=fv - fin))
    c = pd.DataFrame(filas)
    c["mes"] = c.inicio.dt.month
    c["anio"] = c.inicio.dt.year
    c["post"] = c.inicio >= INCENDIO
    c["anios_tras"] = np.where(c.post, (c.inicio - INCENDIO).dt.days / 365.25, np.nan)
    return c


def ajuste(c, cols):
    X = np.column_stack([np.ones(len(c))] + [c[k].values for k in cols])
    beta, *_ = np.linalg.lstsq(X, c.y.values, rcond=None)
    return beta, X


def bootstrap(c, cols, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        s = c.iloc[rng.integers(0, len(c), len(c))]
        out.append(ajuste(s, cols)[0])
    return np.array(out)


def fuego(c):
    print("\n" + "=" * 100 + "\nEFECTO DE LOS INCENDIOS (julio de 2022: 27 % de la cuenca)\n" + "=" * 100)
    c = c[(c.c_obs > 0.0005)].copy()
    c["lmm"], c["lq0"], c["lW"] = np.log(c.mm), np.log(c.q0 + 0.5), np.log(c.W30 + 10)
    c["limax"] = np.log(c.imax + 0.1)
    c["s1"], c["s2"] = np.sin(2 * np.pi * c.inicio.dt.dayofyear / 365.25), np.cos(2 * np.pi * c.inicio.dt.dayofyear / 365.25)
    c["y"] = np.log(c.c_obs)
    pre, post = c[~c.post], c[c.post]
    print(f"Episodios con respuesta: {len(c)} (antes del incendio {len(pre)}, después {len(post)})")
    print(f"C observado mediano: antes {pre.c_obs.median():.3f}, después {post.c_obs.median():.3f}   (sin ajustar por condiciones)")
    cov = ["lmm", "lq0", "lW", "limax", "s1", "s2"]
    # 1) modelo ajustado solo con episodios ANTERIORES: ¿se desvían los posteriores?
    b0, X0 = ajuste(pre, cov)
    pred = lambda df: np.column_stack([np.ones(len(df))] + [df[k].values for k in cov]) @ b0
    res_pre, res_post = pre.y.values - pred(pre), post.y.values - pred(post)
    print(f"\n1) Modelo ln(C_obs) ~ lluvia, caudal previo, humedad, intensidad, estación (ajustado con 2016-2022): R² = {1 - res_pre.var() / pre.y.var():.2f}")
    print(f"   Residuo medio de los episodios POSTERIORES: {res_post.mean():+.3f} (±{res_post.std(ddof=1) / np.sqrt(len(res_post)):.3f})  -> factor x{np.exp(res_post.mean()):.2f} sobre la escorrentía esperada")
    print(f"   Mann-Whitney (residuos posteriores > anteriores): p = {stats.mannwhitneyu(res_post, res_pre, alternative='greater').pvalue:.3f}")
    # 2) por periodos desde el incendio
    c["res"] = c.y.values - pred(c)
    bins = [("antes (2016-09 a 2022-07)", ~c.post), ("0-12 meses tras el incendio", c.anios_tras < 1), ("1-2 años", (c.anios_tras >= 1) & (c.anios_tras < 2)),
            ("2-3 años", (c.anios_tras >= 2) & (c.anios_tras < 3)), ("3-4 años", (c.anios_tras >= 3) & (c.anios_tras < 4)), (">4 años", c.anios_tras >= 4)]
    print("\n2) Residuo por periodo (ln, 0 = igual que antes del incendio):")
    print(f"   {'periodo':28s}{'n':>5s}{'residuo medio':>15s}{'IC 90 %':>20s}{'factor':>8s}")
    rng = np.random.default_rng(1)
    for nombre, m in bins:
        r = c.res[m].values
        if len(r) < 3:
            continue
        bs = [r[rng.integers(0, len(r), len(r))].mean() for _ in range(2000)]
        print(f"   {nombre:28s}{len(r):5d}{r.mean():+15.3f}{f'[{np.percentile(bs, 5):+.2f}, {np.percentile(bs, 95):+.2f}]':>20s}{np.exp(r.mean()):8.2f}")
    # 3) modelo conjunto con indicador posterior y bootstrap
    cc = c.assign(post_i=c.post.astype(float))
    beta, _ = ajuste(cc, cov + ["post_i"])
    bs = bootstrap(cc, cov + ["post_i"])
    print(f"\n3) Modelo conjunto con indicador «tras el incendio»: coeficiente {beta[-1]:+.3f}  IC 90 % [{np.percentile(bs[:, -1], 5):+.2f}, {np.percentile(bs[:, -1], 95):+.2f}]"
          f"  (factor x{np.exp(beta[-1]):.2f}; positivo = más escorrentía)")
    # 4) pico y retardo
    c["ydq"] = np.log(c.dq.clip(lower=0.2))
    pre_, post_ = c[~c.post], c[c.post]
    print("\n4) Respuesta rápida (retardo del pico respecto al centro de la lluvia):")
    print(f"   mediana antes {pre_.retardo_pico_h.median():.1f} h | después {post_.retardo_pico_h.median():.1f} h | Mann-Whitney (después < antes) p = "
          f"{stats.mannwhitneyu(post_.retardo_pico_h, pre_.retardo_pico_h, alternative='less').pvalue:.3f}")
    g = c[(c.mm >= 15) & (c.q0 < 8)]
    print(f"   Episodios de >= 15 mm con caudal previo < 8 m³/s: antes n={(~g.post).sum()}, pico mediano {g[~g.post].pico.median():.1f}; después n={g.post.sum()}, pico mediano {g[g.post].pico.median():.1f}")
    # 5) estrato emparejado: misma estación y condiciones parecidas
    c["estr"] = pd.cut(c.mm, [5, 10, 20, 40, 400]).astype(str) + "|" + pd.cut(c.q0, [0, 4, 10, 30, 400]).astype(str) + "|" + np.where(c.mes.isin([10, 11, 12, 1, 2, 3]), "frío", "cálido")
    filas = []
    for e, g in c.groupby("estr"):
        a, b = g[~g.post].c_obs, g[g.post].c_obs
        if len(a) >= 4 and len(b) >= 4:
            filas.append((e, len(a), len(b), a.median(), b.median()))
    t = pd.DataFrame(filas, columns=["estrato", "n_antes", "n_despues", "C_antes", "C_despues"])
    if len(t):
        w = t.n_antes + t.n_despues
        print(f"\n5) Estratos comparables (lluvia x caudal previo x estación): {len(t)}; en {int((t.C_despues > t.C_antes).sum())} el C mediano es mayor después, "
              f"en {int((t.C_despues < t.C_antes).sum())} menor.  Razón media ponderada después/antes: {np.exp((np.log(t.C_despues / t.C_antes) * w).sum() / w.sum()):.2f}")
    # figura
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
    ax[0].scatter(c.inicio, c.res, s=10, c=np.where(c.post, "#eb6834", "#2a78d6"), alpha=0.6)
    for a_, g_ in c.groupby(c.inicio.dt.year):
        ax[0].plot([g_.inicio.min(), g_.inicio.max()], [g_.res.median()] * 2, color="k", lw=2)
    ax[0].axvline(INCENDIO, color="#8a8a85", ls="--"); ax[0].axhline(0, color="#8a8a85", lw=0.8)
    ax[0].set_ylabel("residuo de ln(C_obs)  (>0: más escorrentía de la esperada)"); ax[0].set_title("Escorrentía observada frente a la esperada por episodio (línea negra: mediana anual)"); ax[0].grid(alpha=.3)
    ax[1].boxplot([c.res[m] for _, m in bins if m.sum() > 2], tick_labels=[n.split(" (")[0].replace("tras el incendio", "") for n, m in bins if m.sum() > 2], showfliers=False)
    ax[1].axhline(0, color="#8a8a85"); ax[1].tick_params(axis="x", rotation=20); ax[1].set_title("Por periodo desde el incendio de julio de 2022"); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(SALIDA, "incendios.png"), dpi=90); plt.close(fig)
    return c


def fuego_sensibilidad(c):
    print("\n" + "-" * 100 + "\nSENSIBILIDAD DEL RESULTADO SOBRE LOS INCENDIOS\n" + "-" * 100)
    inc = pd.read_csv(os.path.join(RAIZ, "datos", "incendios_lor.csv"), parse_dates=["fecha"])
    c = c[c.c_obs > 0.0005].copy()
    c["lmm"], c["lq0"], c["lW"], c["limax"] = np.log(c.mm), np.log(c.q0 + 0.5), np.log(c.W30 + 10), np.log(c.imax + 0.1)
    c["s1"], c["s2"] = np.sin(2 * np.pi * c.inicio.dt.dayofyear / 365.25), np.cos(2 * np.pi * c.inicio.dt.dayofyear / 365.25)
    cov = ["lmm", "lq0", "lW", "limax", "s1", "s2"]
    c["post_i"] = c.post.astype(float)

    def coef(df, y, extra="post_i", nombre=""):
        df = df.assign(y=df[y])
        beta, _ = ajuste(df, cov + [extra])
        bs = bootstrap(df, cov + [extra], n=1500)
        print(f"   {nombre:52s} n={len(df):4d}  coef {beta[-1]:+.3f}  IC90 [{np.percentile(bs[:, -1], 5):+.2f}, {np.percentile(bs[:, -1], 95):+.2f}]  -> x{np.exp(beta[-1]):.2f}")
        return beta[-1], bs[:, -1]

    c["ldq"] = np.log(c.dq.clip(lower=0.2))
    c["lc"] = np.log(c.c_obs)
    print("Efecto «tras el incendio» (positivo = más respuesta), ajustando por lluvia, caudal previo, humedad, intensidad y estación:")
    coef(c, "lc", nombre="C observado (todos los episodios)")
    coef(c[c.cola_h >= 72], "lc", nombre="C observado, solo ventanas completas (72 h de cola)")
    coef(c[c.mes.isin([10, 11, 12, 1, 2, 3])], "lc", nombre="C observado, solo octubre-marzo")
    coef(c[c.mes.isin([9, 10, 11, 12])], "lc", nombre="C observado, solo septiembre-diciembre")
    coef(c, "ldq", nombre="Subida del caudal en el pico (ln dQ)")
    coef(c[c.q0 < 10], "lc", nombre="C observado, solo caudal previo < 10 m³/s")
    c["lret"] = np.log(c.retardo_pico_h.clip(lower=1))
    coef(c, "lret", nombre="Retardo del pico (ln h; negativo = respuesta más rápida)")
    print("\nFracción quemada que decae con los años: ln C = ... + beta·F(t), F = suma de fracción de cuenca de cada incendio · exp(-años/tau)")
    for tau in (1, 2, 4, 8):
        F = np.zeros(len(c))
        for _, x in inc.iterrows():
            a = (c.inicio - x.fecha).dt.days.values / 365.25
            F += np.where(a >= 0, x.fraccion_cuenca * np.exp(-np.maximum(a, 0) / tau), 0.0)
        c["F"] = F
        b, bs = coef(c, "lc", extra="F", nombre=f"tau = {tau} años")
        print(f"      efecto con la cuenca recién quemada al 27 %: x{np.exp(b * 0.27):.2f}  IC90 [x{np.exp(np.percentile(bs, 5) * 0.27):.2f}, x{np.exp(np.percentile(bs, 95) * 0.27):.2f}]")
    # solo antes de 2022, un efecto del incendio de 2021 (3,9 %)? no hay potencia; se omite


def nieve(d, c):
    print("\n" + "=" * 100 + "\nSEÑALES DE NIEVE (sin temperatura: solo indicios indirectos)\n" + "=" * 100)
    mm_q = d.q * 3600 / (AREA * 1e6) * 1000                   # mm de escorrentía en cada hora
    m = pd.DataFrame({"lluvia": d.p_areal, "esc": mm_q, "P018": d.p_P018, "A031": d.p_A031}).resample("MS").sum()
    m = m["2016-10":"2026-08"]
    m["C"] = m.esc / m.lluvia
    m["mes"] = m.index.month
    print("1) Coeficiente de escorrentía mensual (escorrentía/lluvia), mediana por mes sobre 10 años, y lluvia mensual media:")
    tab = m.groupby("mes").agg(lluvia=("lluvia", "mean"), esc=("esc", "mean"), C=("C", "median"), Cmin=("C", "min"), Cmax=("C", "max"))
    print(tab.round(2).T.to_string())
    print("\n   Meses con escorrentía > lluvia (liberan agua almacenada: acuífero o nieve):")
    ex = m[m.C > 1.0]
    print("   ", [f"{i:%Y-%m} (C={r.C:.2f})" for i, r in ex.iterrows()])
    # ratio P018/A031 por mes: la nieve infraestima el pluviómetro de cabecera (a 1 147 m)
    r = m.groupby("mes").apply(lambda g: g.P018.sum() / g.A031.sum())
    print("\n2) Cociente de lluvia P018 (1 147 m) / A031 por mes (si la nieve no se registra bien en la cabecera, baja en invierno):")
    print("   ", {k: round(v, 2) for k, v in r.items()})
    # subidas de caudal sin lluvia
    q, p, p18, p31 = d.q.values, d.p_areal.fillna(0).values, d.p_P018.fillna(0).values, d.p_A031.fillna(0).values
    crece = (pd.Series(q).shift(-12) - pd.Series(q)).values            # cambio a 12 h vista
    seca = pd.Series(p).rolling(48, min_periods=48).sum().values < 0.8    # <0,8 mm areal en las 48 h anteriores
    seca18 = pd.Series(p18).rolling(48, min_periods=48).sum().values < 1.5
    sub = seca & seca18 & (crece > np.maximum(0.25 * q, 1.5))
    # cada subida se cuenta una vez (hora inicial de cada racha)
    ini = sub & ~np.r_[False, sub[:-1]]
    s = pd.Series(ini, index=d.index)
    cuenta = s.groupby(s.index.month).sum()
    horas = pd.Series(1, index=d.index).groupby(d.index.month).sum() / 8760.0
    print("\n3) Subidas de caudal >=25 % en 12 h sin lluvia en las 48 h previas (por año y mes), nº de subidas por año:")
    print("   ", {int(k): round(float(v / horas[k] / 10.1), 1) for k, v in cuenta.items()})
    sin_lluvia = d[ini]
    if len(sin_lluvia):
        print("    primeras 12 (fecha, caudal, subida a 12 h):", [(f"{i:%Y-%m-%d}", round(float(r.q), 1), round(float(crece[d.index.get_loc(i)]), 1)) for i, r in sin_lluvia.head(12).iterrows()])
    # ciclo diario en periodos secos
    seco72 = pd.Series(p).rolling(72, min_periods=72).sum().values < 0.3
    qs = pd.Series(q, index=d.index)
    rel = qs / qs.rolling(25, center=True).mean() - 1
    ok = seco72 & rel.notna().values & (q > 1.0)
    ciclo = rel[ok].groupby([rel[ok].index.month, rel[ok].index.hour]).mean().unstack() * 100
    amp = (ciclo.max(axis=1) - ciclo.min(axis=1))
    print("\n4) Amplitud del ciclo diario del caudal en periodos secos (>=72 h sin lluvia), % del caudal, por mes:")
    print("   ", {int(k): round(float(v), 2) for k, v in amp.items()})
    print("    hora del máximo por mes:", {int(k): int(v) for k, v in ciclo.idxmax(axis=1).items()})
    # respuesta de episodios por estación (residuo del modelo de C ajustado fuera del invierno)
    c = c[c.c_obs > 0.0005].copy()
    c["lmm"], c["lq0"], c["lW"], c["limax"] = np.log(c.mm), np.log(c.q0 + 0.5), np.log(c.W30 + 10), np.log(c.imax + 0.1)
    c["y"] = np.log(c.c_obs)
    cov = ["lmm", "lq0", "lW", "limax"]
    ref = c[c.mes.isin([4, 5, 6, 7, 8, 9, 10, 11])]
    b, _ = ajuste(ref, cov)
    c["res"] = c.y.values - np.column_stack([np.ones(len(c))] + [c[k].values for k in cov]) @ b
    print("\n5) Residuo de ln(C_obs) por mes de un modelo ajustado con abril-noviembre (negativo = el río responde menos de lo esperado):")
    g = c.groupby("mes").res.agg(["median", "count"])
    print("   ", {int(k): (round(float(r["median"]), 2), int(r["count"])) for k, r in g.iterrows()})
    for ms, nombre in (([12, 1, 2, 3], "dic-mar"), ([4, 5], "abr-may"), ([6, 7, 8, 9], "jun-sep"), ([10, 11], "oct-nov")):
        x = c.res[c.mes.isin(ms)]
        print(f"    {nombre}: mediana {x.median():+.2f}, n={len(x)}")
    # figura
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    ax[0].bar(tab.index, tab.C, color="#2a78d6"); ax[0].set_title("Coeficiente de escorrentía mensual (mediana 2016-2026)"); ax[0].set_xlabel("mes"); ax[0].axhline(1, color="#8a8a85", ls="--"); ax[0].grid(alpha=.3)
    ax[1].plot(amp.index, amp.values, "o-", color="#eb6834"); ax[1].set_title("Amplitud del ciclo diario del caudal en periodos secos (%)"); ax[1].set_xlabel("mes"); ax[1].grid(alpha=.3)
    ax[2].plot(r.index, r.values, "o-", color="#1baf7a"); ax[2].set_title("Lluvia P018 / A031 por mes"); ax[2].set_xlabel("mes"); ax[2].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(SALIDA, "nieve.png"), dpi=90); plt.close(fig)


if __name__ == "__main__":
    os.makedirs(SALIDA, exist_ok=True)
    d = cargar()
    c = catalogo(d)
    c.to_csv(os.path.join(SALIDA, "eventos_catalogo.csv"), index=False, date_format="%Y-%m-%d %H:%M")
    print(f"Datos: {d.index[0]:%d/%m/%Y} a {d.index[-1]:%d/%m/%Y}.  Episodios (>= {P_MIN:g} mm): {len(c)}  |  por año:", c.groupby("anio").size().to_dict())
    print(f"Percentiles del caudal horario: p50 {d.q.quantile(.5):.1f}, p90 {d.q.quantile(.9):.1f}, p95 {d.q.quantile(.95):.1f}, p99 {d.q.quantile(.99):.1f}, máx {d.q.max():.1f} m³/s")
    c = fuego(c)
    fuego_sensibilidad(c)
    nieve(d, c)

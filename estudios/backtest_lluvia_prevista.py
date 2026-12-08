"""Backtest de la lluvia PREVISTA (ICON-EU, Open-Meteo) frente a cada pluviómetro, por zona y por plazo de la previsión.
Plazos: dia0 = mejor estimación de cada hora (primeras horas de cada pasada), dia1..dia4 = la previsión emitida 1..4 días antes de esa hora.
Uso: python estudios/backtest_lluvia_prevista.py     (necesita datos/prevision_historica_icon_eu.csv, ver descarga_previsiones_historicas.py)"""
import os
import numpy as np, pandas as pd
AQUI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = pd.read_csv(os.path.join(AQUI, "datos", "datos_horarios.csv"), index_col=0, parse_dates=True)
f = pd.read_csv(os.path.join(AQUI, "datos", "prevision_historica_icon_eu.csv"), index_col=0, parse_dates=True)
f.index = f.index.tz_localize("UTC").tz_convert("Europe/Madrid").tz_localize(None)       # como hace el código operativo
f = f[~f.index.duplicated(keep="first")].reindex(d.index)
PERIODOS = {"P018": ("2024-02-01", "2026-09-30"), "A031": ("2024-02-01", "2026-09-30"), "M035": ("2026-06-15", "2026-11-27")}
NOM = {"P018": "cabecera (1147 m)", "M035": "tramo medio (633 m)", "A031": "final (231 m)"}
LEADS = [("dia0", "mejor estimación"), ("dia1", "emitida 1 día antes"), ("dia2", "2 días antes"), ("dia3", "3 días antes"), ("dia4", "4 días antes")]


def bloque(x, n):
    k = len(x) // n * n
    return x[:k].reshape(-1, n).sum(axis=1)


print(f"{'zona':22s}{'plazo':22s}{'horas':>7s}{'Σprev/Σobs':>11s}{'r hora':>8s}{'r 6 h':>7s}{'r 24 h':>8s}{'RMSE24':>8s}  {'días>=10 mm: acierta/falla/falsa':>34s}  {'días>=25 mm':>20s}")
for cod, (a, b) in PERIODOS.items():
    obs = d[f"p_{cod}"].loc[a:b]
    for lead, nombre in LEADS:
        pr = f[f"{cod}_{lead}"].loc[a:b]
        ok = pr.notna() & obs.notna()
        o, p = obs[ok].values, pr[ok].values
        if len(o) < 500:
            continue
        # bloques de 24 h completos: se descartan los incompletos
        ok24 = ok.values[: len(ok) // 24 * 24].reshape(-1, 24).all(axis=1)
        o24, p24 = bloque(obs.values, 24)[ok24], bloque(pr.values, 24)[ok24]
        ok6 = ok.values[: len(ok) // 6 * 6].reshape(-1, 6).all(axis=1)
        o6, p6 = bloque(obs.values, 6)[ok6], bloque(pr.values, 6)[ok6]
        celdas = []
        for u in (10, 25):
            ac, fa, fl = int(((o24 >= u) & (p24 >= u)).sum()), int(((o24 < u) & (p24 >= u)).sum()), int(((o24 >= u) & (p24 < u)).sum())
            celdas.append(f"{ac:3d} / {fl:3d} / {fa:3d}")
        print(f"{cod + ' ' + NOM[cod]:22s}{nombre:22s}{len(o):7d}{p.sum() / max(o.sum(), 1e-9):11.2f}{np.corrcoef(o, p)[0, 1]:8.2f}{np.corrcoef(o6, p6)[0, 1]:7.2f}{np.corrcoef(o24, p24)[0, 1]:8.2f}"
              f"{np.sqrt(((o24 - p24) ** 2).mean()):8.1f}  {celdas[0]:>34s}  {celdas[1]:>20s}")
    print()
# lluvia areal (media de las tres zonas) donde existen las tres: 2026-06-15 en adelante, y de dos zonas para el periodo largo
a, b = "2024-02-01", "2026-09-30"
areal_o = (d.p_P018 + d.p_A031).loc[a:b] / 2
print("Lluvia areal aproximada (media de P018 y A031), 2024-02 a 2026-09: acumulados de 24 h")
for lead, nombre in LEADS:
    pr = ((f[f"P018_{lead}"] + f[f"A031_{lead}"]) / 2).loc[a:b]
    ok = pr.notna() & areal_o.notna()
    ok24 = ok.values[: len(ok) // 24 * 24].reshape(-1, 24).all(axis=1)
    o24, p24 = bloque(areal_o.values, 24)[ok24], bloque(pr.values, 24)[ok24]
    umb = 10
    print(f"  {nombre:22s} r={np.corrcoef(o24, p24)[0, 1]:.2f}  sesgo Σ={p24.sum() / o24.sum():.2f}  RMSE={np.sqrt(((o24 - p24) ** 2).mean()):.1f} mm  "
          f"días>=10 mm: acierta {int(((o24 >= umb) & (p24 >= umb)).sum())}, falla {int(((o24 >= umb) & (p24 < umb)).sum())}, falsa alarma {int(((o24 < umb) & (p24 >= umb)).sum())}")

"""
Qué dicen la lluvia y el caudal sobre el agua que el modelo no reproduce en las crecidas de invierno (sin temperatura).

Pregunta: las crecidas que el modelo se queda cortas, ¿son agua que los pluviómetros no ven, o agua que ya estaba en la cuenca y sale después
(deshielo, suelo, acuífero)? Con lluvia y caudal horarios no se puede ver la nieve, pero sí tres cosas:

  1. Balance de cada episodio: escorrentía sobre la recesión / lluvia medida (C). Si faltara lluvia, habría episodios con C > 1.
  2. Calendario: ¿dónde se concentran las mayores subestimaciones del pico (validación cruzada de 448 episodios)?
  3. Forma del episodio: en esas crecidas el río casi no responde a los primeros milímetros y devuelve después de golpe lo que no soltó.
     Se mide con la curva de masa (escorrentía acumulada frente a lluvia acumulada) del 22-26 de febrero de 2024.
  4. Contraste por altitud: si la nieve de la cabecera (P018, 1 147 m) retuviera agua, a más lluvia de cabecera saldría menos por milímetro.

Uso:  python estudios/estudio_nieve_episodios.py       (lee datos/datos_horarios.csv y resultados/horarios/produccion/; escribe resultados/nieve/)
"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SALIDA = os.path.join(RAIZ, "resultados", "nieve")
AREA = 366.99                           # km²
A_REC, B_REC = 0.000244, 1.894          # recesión de parametros.json (horas)
MM_POR_M3S_H = 3600 / (AREA * 1e6) * 1000
FRIO = [11, 12, 1, 2, 3, 4]             # meses en que puede haber nieve en las cotas altas
CASO = ("2024-02-22 10:00", "2024-02-29 10:00")       # episodio del 25 de febrero de 2024 (164 m³/s)
FASES = (("22-24 feb: llueve y el río casi no sube", "2024-02-22 10:00", "2024-02-25 00:00"),
         ("25-26 feb: la crecida", "2024-02-25 00:00", "2024-02-27 00:00"),
         ("27-29 feb: sin lluvia, el río sigue entregando", "2024-02-27 00:00", "2024-02-29 10:00"))


def recesion(q0, n):
    q = np.empty(n)
    q[0] = max(q0, 0.05)
    for t in range(1, n):
        q[t] = max(q[t - 1] - A_REC * q[t - 1] ** B_REC, 0.05)
    return q


def cargar():
    d = pd.read_csv(os.path.join(RAIZ, "datos", "datos_horarios.csv"), index_col=0, parse_dates=True)
    z = np.load(os.path.join(RAIZ, "resultados", "horarios", "produccion", "series.npz"), allow_pickle=True)
    e = pd.read_csv(os.path.join(RAIZ, "resultados", "horarios", "produccion", "episodios.csv"), parse_dates=["inicio"])
    return d, z, e


def tabla_episodios(d, z, e):
    """Una fila por episodio: lluvia, escorrentía sobre la recesión (observada y simulada en validación cruzada) y pico observado / simulado."""
    pa, q = d.p_areal.fillna(0).values, d.q.values
    filas = []
    for k in range(len(e)):
        ini, te = int(z["inicio"][k]), int(z["te"][k])
        base = recesion(q[ini - 1], te)
        P = pa[ini:ini + te].sum()
        Qo = np.clip(z["obs"][k, :te] - base, 0, None).sum() * MM_POR_M3S_H
        Qs = np.clip(z["cruzada"][k, :te] - base, 0, None).sum() * MM_POR_M3S_H
        filas.append(dict(inicio=e.inicio[k], mes=e.inicio[k].month, P=P, Qo=Qo, Qs=Qs, C=Qo / P, q0=q[ini - 1],
                          P18=d.p_P018.fillna(0).values[ini:ini + te].sum(), A31=d.p_A031.fillna(0).values[ini:ini + te].sum(),
                          razon_pico=e.pico_obs[k] / e.pico_cruzada[k]))
    r = pd.DataFrame(filas)
    r["frio"] = r.mes.isin(FRIO)
    return r


def curva_masa(d, z, e, inicio):
    """Lluvia, caudal observado y simulado (modelo adoptado) y escorrentía acumulada sobre la recesión, hora a hora, del episodio que empieza en `inicio`."""
    k = int(np.flatnonzero(e.inicio == pd.Timestamp(inicio))[0])
    ini, te = int(z["inicio"][k]), int(z["te"][k])
    base = recesion(d.q.values[ini - 1], te)
    o, s = z["obs"][k, :te], z["final"][k, :te]            # el modelo adoptado, el que ejecuta la aplicación
    c = pd.DataFrame({"lluvia": d.p_areal.fillna(0).values[ini:ini + te], "q_obs": o, "q_sim": s, "q_base": base}, index=d.index[ini:ini + te])
    c["lluvia_acum"] = c.lluvia.cumsum()
    c["esc_obs_acum"] = np.clip(o - base, 0, None).cumsum() * MM_POR_M3S_H
    c["esc_sim_acum"] = np.clip(s - base, 0, None).cumsum() * MM_POR_M3S_H
    return c


def fases(c):
    """Lluvia y escorrentía de cada fase del episodio. Cada hora pertenece a una sola fase: [inicio, fin)."""
    corte = [0] + [int(c.index.get_indexer([pd.Timestamp(a)], method="nearest")[0]) for _, a, _ in FASES[1:]] + [len(c)]
    out = []
    for k, (nombre, a, b) in enumerate(FASES):
        i0, i1 = corte[k], corte[k + 1] - 1             # primera y última hora de la fase
        ant = lambda col: c[col].iloc[i0 - 1] if i0 else 0.0
        out.append(dict(fase=nombre, inicio=str(c.index[i0]), fin=str(c.index[i1]),
                        lluvia_mm=float(c.lluvia_acum.iloc[i1] - ant("lluvia_acum")),
                        escorrentia_obs_mm=float(c.esc_obs_acum.iloc[i1] - ant("esc_obs_acum")),
                        escorrentia_sim_mm=float(c.esc_sim_acum.iloc[i1] - ant("esc_sim_acum"))))
    return out


def contraste_altitud(r, semilla=3):
    """ln(C) frente a la parte de la lluvia que cayó en la cabecera, a igual lluvia y caudal previo (mínimos cuadrados, intervalo por bootstrap)."""
    g = r[(r.P >= 15) & (r.P18 + r.A31 > 0)].copy()
    g["cuota"] = g.P18 / (g.P18 + g.A31)
    g["y"] = np.log(g.C + 0.02)
    g["lP"], g["lq0"] = np.log(g.P), np.log(g.q0 + 0.5)
    rng = np.random.default_rng(semilla)

    def ajuste(x):
        X = np.column_stack([np.ones(len(x)), x.cuota, x.lP, x.lq0])
        return np.linalg.lstsq(X, x.y.values, rcond=None)[0][1]
    out = {}
    for nombre, m in (("frío (nov-abr)", g.frio), ("cálido (may-oct)", ~g.frio)):
        x = g[m]
        bs = [ajuste(x.iloc[rng.integers(0, len(x), len(x))]) for _ in range(1500)]
        out[nombre] = dict(n=int(len(x)), efecto=float(ajuste(x)), ic90=[float(np.percentile(bs, 5)), float(np.percentile(bs, 95))])
    return out


def main():
    os.makedirs(SALIDA, exist_ok=True)
    d, z, e = cargar()
    r = tabla_episodios(d, z, e)
    res = {}
    print("=" * 100 + "\n1) BALANCE DE CADA EPISODIO: escorrentía sobre la recesión / lluvia medida (C)\n" + "=" * 100)
    res["balance"] = dict(episodios=len(r), C_max=float(r.C.max()), mayores_que_1=int((r.C > 1).sum()),
                          mayores_que_0_5_frio=int(((r.C > 0.5) & r.frio).sum()), n_frio=int(r.frio.sum()),
                          mayores_que_0_5_calido=int(((r.C > 0.5) & ~r.frio).sum()), n_calido=int((~r.frio).sum()))
    b = res["balance"]
    print(f"   {b['episodios']} episodios; C máximo {b['C_max']:.2f}; episodios con C > 1: {b['mayores_que_1']}")
    print(f"   C > 0,5 en nov-abr: {b['mayores_que_0_5_frio']} de {b['n_frio']}; en may-oct: {b['mayores_que_0_5_calido']} de {b['n_calido']}")
    print("\n2) DÓNDE SE CONCENTRAN LAS SUBESTIMACIONES DEL PICO (pico observado / simulado en validación cruzada > 1,5)")
    sub = r.razon_pico > 1.5
    tab = pd.crosstab(r.frio, sub)
    p = stats.fisher_exact(tab.values)[1]
    res["subestimacion"] = dict(frio=int((sub & r.frio).sum()), n_frio=int(r.frio.sum()), calido=int((sub & ~r.frio).sum()), n_calido=int((~r.frio).sum()), p_fisher=float(p))
    s = res["subestimacion"]
    print(f"   nov-abr: {s['frio']} de {s['n_frio']} ({100 * s['frio'] / s['n_frio']:.1f} %); may-oct: {s['calido']} de {s['n_calido']} ({100 * s['calido'] / s['n_calido']:.1f} %); Fisher p = {p:.4f}")
    top = r.sort_values("razon_pico", ascending=False).head(10)
    res["mayores_subestimaciones"] = [dict(inicio=str(x.inicio), lluvia_mm=float(x.P), C=float(x.C), caudal_previo=float(x.q0), razon_pico=float(x.razon_pico)) for x in top.itertuples()]
    print("   las 10 mayores: " + "; ".join(f"{x.inicio:%d-%m-%Y} (q0 {x.q0:.1f} m³/s, C {x.C:.2f}, ×{x.razon_pico:.1f})" for x in top.itertuples()))
    print(f"   de ellas, con la cuenca seca al empezar (q0 < 7 m³/s): {int((top.q0 < 7).sum())}; el suelo y el acuífero explican el retraso sin nieve")
    humedas = top[top.q0 >= 7]
    print(f"   con la cuenca más húmeda (q0 ≥ 7 m³/s): {len(humedas)}, " + ", ".join(f"{x.inicio:%d-%m-%Y}" for x in humedas.itertuples()) + " (los que mejor encajan con el deshielo)")
    res["mayores_subestimaciones_resumen"] = dict(arranque_seco=int((top.q0 < 7).sum()), ene_mar=int(top.mes.isin([1, 2, 3]).sum()))

    print("\n3) CURVA DE MASA DEL EPISODIO DEL 25-feb-2024 (164 m³/s observados; el modelo adoptado, unos 57)")
    c = curva_masa(d, z, e, CASO[0])
    c.to_csv(os.path.join(SALIDA, "episodio_2024-02-22.csv"), float_format="%.3f", index_label="hora")
    f = fases(c)
    for x in f:
        print(f"   {x['fase']:46s} lluvia {x['lluvia_mm']:5.1f} mm | escorrentía observada {x['escorrentia_obs_mm']:5.1f} mm | simulada {x['escorrentia_sim_mm']:5.1f} mm")
    tot_p, tot_o, tot_s = c.lluvia_acum.iloc[-1], c.esc_obs_acum.iloc[-1], c.esc_sim_acum.iloc[-1]
    print(f"   total: lluvia {tot_p:.1f} mm; escorrentía observada {tot_o:.1f} mm ({100 * tot_o / tot_p:.0f} %); simulada {tot_s:.1f} mm ({100 * tot_s / tot_p:.0f} %)")
    res["episodio_2024_02_22"] = dict(fases=f, lluvia_mm=float(tot_p), escorrentia_obs_mm=float(tot_o), escorrentia_sim_mm=float(tot_s),
                                      caudal_previo=float(d.q.loc[:CASO[0]].iloc[-2]), pico_obs=float(c.q_obs.max()), pico_sim=float(c.q_sim.max()))

    print("\n4) CONTRASTE POR ALTITUD (efecto sobre ln C de pasar de 0 % a 100 % de la lluvia en la cabecera, a igual lluvia y caudal previo)")
    res["altitud"] = contraste_altitud(r)
    for k, v in res["altitud"].items():
        print(f"   {k:18s} n = {v['n']:3d}  efecto {v['efecto']:+.2f}  IC 90 % [{v['ic90'][0]:+.2f}, {v['ic90'][1]:+.2f}]")
    print("   (si la nieve de la cabecera retuviera agua, en los meses fríos saldría negativo)")
    with open(os.path.join(SALIDA, "resumen.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    print(f"\nGuardado en {os.path.relpath(SALIDA, RAIZ)}/ (resumen.json y la curva horaria del episodio)")


if __name__ == "__main__":
    main()

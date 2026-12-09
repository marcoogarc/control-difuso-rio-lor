"""
Prueba de estrés del modelo (selectores.py) con escenarios "trampa".
Uso:  python estudios/prueba_estres.py [datos/Datos.xlsx]
Guarda las gráficas en resultados/prueba_estres/ e imprime los resultados.

  1. Escenarios sintéticos extremos: sin verdad conocida, se juzga la coherencia física
     (no crear agua, más lluvia => más caudal, valores fuera de rango, entradas contradictorias).
  2. Pruebas de monotonía: se varía una sola entrada y el pico debe crecer (o no bajar).
  3. Crecidas reales 2016-2026: se reproducen los peores días con su lluvia diaria real
     (repartida en H horas, H = 6/12/24) y se comparan con el caudal medio observado.
  4. Tormentas mayores que las observadas: los episodios más lluviosos de datos/datos_horarios.csv con la lluvia
     multiplicada hasta por 3. Con realimentación el caudal simulado vuelve a M1: se comprueba que no se dispara.
     Admite los parámetros de otra versión del modelo para compararlos (--frente-a fichero.json).
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)          # los módulos del modelo están en la carpeta de arriba

from selectores import ModeloCaudal, UMBRALES, HORAS_EXTRA, cargar_parametros, escenarios_estres, serie

SALIDA = os.path.join(RAIZ, "resultados", "prueba_estres")


# ------------------------------------------------------------------ 1. ESCENARIOS SINTÉTICOS
# Los mismos que el menú de selectores.py (opciones 6-14):
# (nombre, lluvia mm/h, q_inicial, q_hace_24h, lluvia de los 5 días previos, qué se espera)
ESCENARIOS = list(escenarios_estres().values())


def balance(modelo, lluvia, q, q0):
    """Fracción de la lluvia que sale como caudal extra sobre la recesión sin lluvia."""
    base = modelo.simular(np.zeros(len(lluvia) - HORAS_EXTRA), q0, [0] * 5, horas_extra=HORAS_EXTRA)[1]
    vol_lluvia = lluvia.sum() * modelo.area / 3.6        # m³/s·h
    return (q - base).sum() / vol_lluvia if vol_lluvia > 0 else float("nan")


def probar_escenarios(modelo):
    print("=" * 100 + "\n1. ESCENARIOS SINTÉTICOS\n" + "=" * 100)
    print(f"{'escenario':28s}{'lluvia':>8s}{'q0':>7s}{'pico':>8s}{'hora':>6s}{'C máx':>7s}{'escurre':>9s}{'q final':>9s}  avisos")
    fig, axs = plt.subplots(3, 3, figsize=(17, 11))
    filas = []
    for ax, (nombre, ll, q0, q24, prev, espera) in zip(axs.flat, ESCENARIOS):
        lluvia, q, c = modelo.simular(ll, q0, prev, q_hace_24h=q24)
        rc = balance(modelo, lluvia, q, max(q0, 0.05))
        sup = [n for n, (v, _) in UMBRALES.items() if q.max() >= v]
        problemas = []
        if not np.all(np.isfinite(q)) or q.min() < 0:
            problemas.append("VALORES NO VÁLIDOS")
        if rc > 1:
            problemas.append("CREA AGUA")
        filas.append((nombre, q.max(), rc))
        print(f"{nombre:28s}{lluvia.sum():8.1f}{q0:7.1f}{q.max():8.1f}{q.argmax() + 1:6d}{c.max():7.2f}{rc:9.1%}{q[-1]:9.1f}"
              f"  {sup[-1] if sup else '-':8s}{' '.join(problemas)}")
        print(f"{'':28s}  esperado: {espera}")

        h = np.arange(1, len(q) + 1)
        ax.plot(h, q, color="#08519C", lw=2)
        ax.axhline(q0, color="k", ls=":", lw=0.8)
        ax.set_title(f"{nombre}\npico {q.max():.0f} m³/s, escurre {rc:.0%}", fontsize=9)
        ax.set_ylim(0, max(q.max() * 1.25, 10)); ax.grid(alpha=0.3)
        ax2 = ax.twinx()
        ax2.bar(h, lluvia, width=1, color="#6BAED6", alpha=0.6)
        ax2.set_ylim(max(lluvia.max(), 1) * 3, 0)
    fig.suptitle("Escenarios sintéticos (azul oscuro: caudal m³/s; barras: lluvia mm/h; punteado horizontal: caudal inicial)")
    fig.tight_layout()
    fig.savefig(os.path.join(SALIDA, "escenarios.png"), dpi=90)
    return dict((n, (p, r)) for n, p, r in filas)


# ------------------------------------------------------------------ 2. MONOTONÍA
def probar_monotonia(modelo):
    print("\n" + "=" * 100 + "\n2. MONOTONÍA (se varía una entrada; el pico no debería bajar)\n" + "=" * 100)
    tormenta = serie((0, 2), (6, 6), (0, 40))
    base = dict(q0=15, q24=None, prev=[10, 5, 0, 0, 0], ll=tormenta)
    pruebas = {
        "intensidad (x)": ("ll", [tormenta * k for k in (0.25, 0.5, 1, 2, 4)], [0.25, 0.5, 1, 2, 4]),
        "lluvia ayer (mm)": ("prev", [[p, 5, 0, 0, 0] for p in (0, 5, 15, 30, 60)], [0, 5, 15, 30, 60]),
        "caudal inicial": ("q0", [2, 8, 15, 40, 100], [2, 8, 15, 40, 100]),
        "caudal hace 24 h": ("q24", [30, 18, 15, 12, 8], [30, 18, 15, 12, 8]),   # de bajando a subiendo
    }
    fallos = 0
    fig, axs = plt.subplots(1, 4, figsize=(17, 3.8))
    for ax, (nombre, (clave, valores, etiquetas)) in zip(axs, pruebas.items()):
        picos = []
        for v in valores:
            a = dict(base, **{clave: v})
            picos.append(modelo.simular(a["ll"], a["q0"], a["prev"], q_hace_24h=a["q24"])[1].max())
        ok = all(b >= a - 1e-6 for a, b in zip(picos, picos[1:]))
        fallos += not ok
        print(f"  {nombre:20s} {etiquetas} -> picos {np.round(picos, 1).tolist()}  {'OK' if ok else 'NO MONÓTONO'}")
        ax.plot([str(e) for e in etiquetas], picos, "o-"); ax.set_title(nombre); ax.set_ylabel("pico m³/s"); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(SALIDA, "monotonia.png"), dpi=90)
    return fallos


# ------------------------------------------------------------------ 3. CRECIDAS REALES
FECHAS_TRAMPA = {   # fecha: por qué es interesante
    "2020-12-11": "máximo de la serie (147 m³/s)",
    "2019-01-31": "mayor subida en un día (+94)",
    "2023-10-26": "mayor lluvia diaria (74 mm)",
    "2025-01-27": "subida +76 con 34 mm",
    "2026-01-27": "subida +65 con 33 mm",
    "2019-12-13": "subida +74 con solo 2,7 mm en Parada",
    "2018-10-14": "45 mm con el río seco (q=3)",
    "2019-10-19": "61 mm tras el verano",
    "2024-09-26": "70 mm a final de verano",
    "2017-12-10": "66 mm en invierno",
}


def probar_reales(modelo, ruta_excel):
    from calibracion import cargar_datos
    d = cargar_datos(ruta_excel)
    print("\n" + "=" * 100 + "\n3. CRECIDAS REALES (predicción a 24 h del caudal medio del día)\n" + "=" * 100)
    print(f"{'fecha':12s}{'lluvia':>7s}{'q ayer':>8s}{'q real':>8s}{'H=24h':>8s}{'H=12h':>8s}{'H=6h':>8s}{'pico 6h':>9s}  motivo")
    resumen = []
    for f, motivo in FECHAS_TRAMPA.items():
        t = d.index.get_loc(f)
        q_ayer, q_ante, q_real, p = d.q.iloc[t - 1], d.q.iloc[t - 2], d.q.iloc[t], d.p.iloc[t]
        previos = d.p.iloc[t - 5:t].values[::-1]
        humedad = float(sum(x * np.exp(-(k + 0.5) / modelo.hum_tau) for k, x in enumerate(d.p.iloc[:t].values[::-1])))   # toda la serie anterior
        preds = {}
        for h in (24, 12, 6):
            hor = np.zeros(24)
            ini = (24 - h) // 2
            hor[ini:ini + h] = p / h
            q = modelo.simular(hor, q_ayer, previos, q_hace_24h=q_ante, horas_extra=0, humedad_mm=humedad)[1]
            preds[h] = q.mean()
            pico = q.max()
        resumen.append((f, q_real, preds[12], q_ayer))
        print(f"{f:12s}{p:7.1f}{q_ayer:8.1f}{q_real:8.1f}{preds[24]:8.1f}{preds[12]:8.1f}{preds[6]:8.1f}{pico:9.1f}  {motivo}")

    fig, ax = plt.subplots(figsize=(11, 4.5))
    x = np.arange(len(resumen))
    ax.bar(x - 0.27, [r[3] for r in resumen], 0.27, label="caudal día anterior (persistencia)", color="#BDBDBD")
    ax.bar(x, [r[2] for r in resumen], 0.27, label="modelo (H=12 h)", color="#3182BD")
    ax.bar(x + 0.27, [r[1] for r in resumen], 0.27, label="real", color="#E6550D")
    ax.set_xticks(x, [r[0] for r in resumen], rotation=30, ha="right"); ax.set_ylabel("caudal medio diario m³/s")
    ax.legend(); ax.grid(axis="y", alpha=0.3); ax.set_title("Crecidas reales: modelo frente a lo observado")
    fig.tight_layout()
    fig.savefig(os.path.join(SALIDA, "crecidas_reales.png"), dpi=90)
    return resumen


# ------------------------------------------------------------------ 4. TORMENTAS MAYORES QUE LAS OBSERVADAS
def probar_extrapolacion(modelo, otro=None, n=4, factores=(1.0, 1.5, 2.0, 3.0)):
    from evaluar_modelo_en_produccion import Episodios
    ep = Episodios()
    lluvia = np.array([ep.pa[ini:fv + 1].sum() for ini, _, fv in ep.ev])
    pico = np.nanmax(ep.obs, axis=1)
    elegidos = list(dict.fromkeys([*np.argsort(pico)[::-1][:n], *np.argsort(lluvia)[::-1][:n]]))
    print("\n" + "=" * 100 + "\n4. TORMENTAS MAYORES QUE LAS OBSERVADAS (lluvia del episodio x factor; pico en m³/s)\n" + "=" * 100)
    print(f"{'episodio':12s}{'lluvia':>7s}{'q0':>6s}{'real':>6s}" + "".join(f"{'x' + format(f, 'g'):>8s}" for f in factores)
          + ("   | otro modelo:" + "".join(f"{'x' + format(f, 'g'):>7s}" for f in factores) if otro else "") + f"{'C máx':>8s}")
    problemas = []
    techo = modelo.escala_c * 0.8445                              # el centroide de M1 no pasa de 0,844
    for k in elegidos:
        ini, _, fv = ep.ev[k]
        picos, de_otro, c_max = [], [], 0.0
        for modelo_, destino in ((modelo, picos), (otro, de_otro)):
            if modelo_ is None:
                continue
            for f in factores:
                _, q, c = modelo_.simular_zonas(ep.Z[:, ini:fv + 1] * f, ep.q0[k], ep.dias[k], q_hace_24h=ep.q24[k],
                                                humedad_mm=ep.humedad(modelo_.hum_tau)[ini], hist_zonas=ep.Z[:, ini - 24:ini], horas_extra=0)
                destino.append(q.max())
                if modelo_ is modelo:
                    c_max = max(c_max, c.max())
                    if not np.all(np.isfinite(q)) or q.min() < 0:
                        problemas.append(f"valores no válidos en {ep.fechas[k]:%d/%m/%Y} x{f:g}")
        if any(b < a - 1e-6 for a, b in zip(picos, picos[1:])):
            problemas.append(f"el pico baja al llover más en {ep.fechas[k]:%d/%m/%Y}")
        if c_max > techo + 1e-9:
            problemas.append(f"C supera su techo en {ep.fechas[k]:%d/%m/%Y}")
        print(f"{ep.fechas[k]:%d/%m/%Y}  {lluvia[k]:7.0f}{ep.q0[k]:6.0f}{pico[k]:6.0f}" + "".join(f"{v:8.0f}" for v in picos)
              + ("   |             " + "".join(f"{v:7.0f}" for v in de_otro) if otro else "") + f"{c_max:8.2f}")
    print(f"  techo de C: escala_c x 0,844 = {techo:.2f}.  " + ("Sin problemas: el pico crece con la lluvia y C queda acotado." if not problemas else "PROBLEMAS: " + "; ".join(problemas)))
    return problemas


if __name__ == "__main__":
    otro = None
    if "--frente-a" in sys.argv:
        i = sys.argv.index("--frente-a")
        otro = ModeloCaudal(dict(cargar_parametros(sys.argv[i + 1]), realimentacion=False))
        del sys.argv[i:i + 2]
    os.makedirs(SALIDA, exist_ok=True)
    modelo = ModeloCaudal()
    print(f"Parámetros: escala_c={modelo.escala_c}  f_infiltracion={modelo.f_inf}\n")
    probar_escenarios(modelo)
    fallos = probar_monotonia(modelo)
    probar_reales(modelo, sys.argv[1] if len(sys.argv) > 1 else os.path.join(RAIZ, "datos", "Datos.xlsx"))
    probar_extrapolacion(modelo, otro)
    print(f"\nPruebas de monotonía fallidas: {fallos}.  Gráficas en {SALIDA}/")

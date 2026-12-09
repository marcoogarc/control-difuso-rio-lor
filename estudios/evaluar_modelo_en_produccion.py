"""
Las cifras que se publican, calculadas con el MODELO EN PRODUCCIÓN (ModeloCaudal.simular_zonas), episodio a episodio.

    python estudios/evaluar_modelo_en_produccion.py [--prueba BL] [--cruzada CV2L]      (carpetas de resultados/horarios/)

La simulación es la de la aplicación. La salida de M1, que scikit-fuzzy calcula de una en una (unos 36.000 casos por pasada), se obtiene con
difuso_vectorizado (la misma inferencia; diferencia máxima de unas diezmilésimas), y al final se repiten con scikit-fuzzy las mayores crecidas.
Con ese código evalúa:
  prueba    parámetros ajustados solo con 2016-2022 (carpeta --prueba), medidos en 2023-2026
  cruzada   cada episodio con los parámetros ajustados sin ver su año hidrológico (carpeta --cruzada)
  final     parámetros ajustados con todos los episodios (carpeta --cruzada), dentro de muestra
y las compara (bootstrap pareado por episodios) con la persistencia, la calibración diaria anterior, el coeficiente constante con y sin
compuerta y M1 sin realimentación. También mide cuánto se separa del modelo en producción la simulación vectorizada con la que se calibra
(tabla interpolada de M1). Escribe resultados/horarios/produccion/.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
import calibracion_horaria as ch
from difuso_vectorizado import crear
from selectores import ModeloCaudal, cargar_parametros

HOR = os.path.join(RAIZ, "resultados", "horarios")
SALIDA = os.path.join(HOR, "produccion")
CLAVES = ("escala_c", "f_infiltracion", "k_rapido_h", "retardos_zonas_h", "humedad_tau_d", "humedad_a_humeda", "humedad_a_seca", "humedad_ancho", "humedad_g0")


def leer(ruta):
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)


def para_produccion(j):
    """Parámetros de un JSON de calibración (o de un grupo de la validación cruzada) en el formato de ModeloCaudal."""
    P = dict(cargar_parametros())
    if "f_infiltracion" in j:
        P.update({k: j[k] for k in CLAVES}, realimentacion=bool(j.get("realimentacion")))
        assert abs(j.get("exponente_c", 1.0) - 1.0) < 1e-3, "el modelo en producción no tiene exponente"
    else:                                                   # formato de calibracion_horaria.decodificar()
        P.update(escala_c=j["escala_c"], f_infiltracion=j["f"], k_rapido_h=j["k_rapido"], retardos_zonas_h=j["lags"], humedad_tau_d=float(j["tau_w"]),
                 humedad_a_humeda=j["a_humeda"], humedad_a_seca=j["a_seca"], humedad_ancho=j["ancho"], humedad_g0=j["g0"], realimentacion=bool(j.get("lazo")))
        assert abs(j.get("exponente", 1.0) - 1.0) < 1e-3
    return P


class SimVectorizada:
    """Sustituye al simulador de scikit-fuzzy de ModeloCaudal: mismas entradas y salida, pero calculada con difuso_vectorizado."""
    def __init__(self, modelo):
        self.coef, self.input, self.output = crear(modelo), {}, {}

    def compute(self):
        x = [np.array([self.input[k]]) for k in ("lluvia", "previa", "caudal", "tendencia")]
        self.output["C"] = float(self.coef(*x)[0])


class Episodios:
    def __init__(self):
        d = pd.read_csv(os.path.join(RAIZ, "datos", "datos_horarios.csv"), index_col=0, parse_dates=True)
        self.d, self.Z, self.q = d, ch.zonas(d), d.q.values
        self.pa = self.Z.mean(axis=0)
        self.ev = ch.detectar(self.pa, self.q)
        self.E = len(self.ev)
        self.fechas = pd.DatetimeIndex([d.index[i] for i, _, _ in self.ev])
        self.te = np.array([fv - ini + 1 for ini, _, fv in self.ev])
        self.T = int(self.te.max())
        self.obs = np.full((self.E, self.T), np.nan)
        for k, (ini, _, fv) in enumerate(self.ev):
            self.obs[k, :self.te[k]] = pd.Series(self.q[ini:fv + 1]).interpolate().bfill().ffill().values
        self.q0 = np.array([max(self.q[ini - 1], 0.05) for ini, _, _ in self.ev])
        self.q24 = [None if np.isnan(self.q[ini - 25]) else float(self.q[ini - 25]) for ini, _, _ in self.ev]
        self.dias = [[self.pa[ini - 24 * (j + 1):ini - 24 * j].sum() for j in range(5)] for ini, _, _ in self.ev]
        anio = np.where(self.fechas.month >= 9, self.fechas.year + 1, self.fechas.year)
        self.grupo = anio % 2
        self.prueba = np.where(self.fechas >= ch.CORTE)[0]
        self.todos = np.arange(self.E)
        self._W = {}

    def humedad(self, tau):
        if tau not in self._W:
            e, W = np.exp(-1.0 / (24 * tau)), np.zeros(len(self.q))
            for t in range(1, len(W)):
                W[t] = W[t - 1] * e + self.pa[t - 1]
            self._W[tau] = W
        return self._W[tau]

    def produccion(self, parametros, indices, cache, salida, vectorizado=True):
        """Rellena salida[k] con el caudal que da el modelo en producción en cada episodio de indices."""
        m = ModeloCaudal(parametros)
        m._cache = cache                                    # la salida cruda de M1 no depende de los parámetros: se comparte
        if vectorizado:
            m.sim = SimVectorizada(m)
        assert m.realimentacion, "este script evalúa el modelo con realimentación"
        W = self.humedad(m.hum_tau)
        for k in indices:
            ini, _, fv = self.ev[k]
            _, qs, _ = m.simular_zonas(self.Z[:, ini:fv + 1], self.q0[k], self.dias[k], q_hace_24h=self.q24[k], humedad_mm=W[ini],
                                       hist_zonas=self.Z[:, ini - ch.H:ini], horas_extra=0)
            salida[k, :self.te[k]] = qs

    def por_episodio(self, q):
        mask = np.arange(self.T)[None, :] < self.te[:, None]
        err = np.where(mask, q - self.obs, 0.0)
        lerr = np.where(mask, np.log(np.where(mask, q, 0) + 1) - np.log(np.where(mask, self.obs, 0) + 1), 0.0)
        po = np.nanmax(self.obs, axis=1)
        ps = np.where(mask, q, -1.0).max(axis=1)
        dt = np.where(mask, q, -1.0).argmax(axis=1) - np.where(mask, self.obs, -1.0).argmax(axis=1)
        return dict(e2=(err ** 2).sum(1), ae=np.abs(err).sum(1), sesgo=err.sum(1), le2=(lerr ** 2).sum(1), n=self.te.astype(float), po=po, ps=ps, dt=dt)

    def resumen(self, x, sel):
        mask = np.arange(self.T)[None, :] < self.te[:, None]
        o = self.obs[sel][mask[sel]]
        lo = np.log(o + 1)
        n = x["n"][sel].sum()
        po, ps = x["po"][sel], x["ps"][sel]
        g, av = po >= 60, po >= 95
        r = dict(episodios=int(len(sel)), NSE=1 - x["e2"][sel].sum() / ((o - o.mean()) ** 2).sum(), RMSE=np.sqrt(x["e2"][sel].sum() / n),
                 pico_grandes=float(np.median(ps[g] / po[g])) if g.any() else None, detectadas=int((ps[av] >= 95).sum()), crecidas=int(av.sum()),
                 falsas=int(((ps >= 95) & ~av).sum()))
        if "ae" in x:                                       # los resultados guardados del experimento solo traen e2, n y picos
            r.update(MAE=x["ae"][sel].sum() / n, sesgo=x["sesgo"][sel].sum() / n, NSE_log=1 - x["le2"][sel].sum() / ((lo - lo.mean()) ** 2).sum(),
                     razon_pico=float(np.median(ps / po)), razon_pico_p25=float(np.percentile(ps / po, 25)), razon_pico_p75=float(np.percentile(ps / po, 75)),
                     desviacion_ln_pico=float(np.std(np.log(ps / po))), dt_pico=float(np.median(x["dt"][sel])), dt_pico_abs=float(np.median(np.abs(x["dt"][sel]))))
        return {k: (float(v) if isinstance(v, np.floating) else v) for k, v in r.items()}


def bootstrap(a, b, sel, n=4000, semilla=1):
    """RMSE(a) - RMSE(b) remuestreando episodios: (diferencia, percentil 5, percentil 95)."""
    azar = np.random.default_rng(semilla).integers(0, len(sel), size=(n, len(sel)))
    rmse = lambda x, i: np.sqrt(x["e2"][i].sum(-1) / x["n"][i].sum(-1))
    d = rmse(a, sel[azar]) - rmse(b, sel[azar])
    return [float(rmse(a, sel) - rmse(b, sel)), float(np.percentile(d, 5)), float(np.percentile(d, 95))]


def main(carpeta_prueba="BL", carpeta_cruzada="CV2L"):
    t0 = time.time()
    ep = Episodios()
    j_prueba = leer(os.path.join(HOR, carpeta_prueba, "parametros_horarios.json"))
    j_final = leer(os.path.join(HOR, carpeta_cruzada, "parametros_horarios.json"))
    grupos = j_final["calibracion_horaria"]["parametros_por_grupo"]
    print(f"{ep.E} episodios ({len(ep.prueba)} de prueba)", flush=True)

    cache = {}
    series = {k: np.zeros((ep.E, ep.T)) for k in ("prueba", "cruzada", "final")}
    ep.produccion(para_produccion(j_final), ep.todos, cache, series["final"])
    print(f"  final   {time.time() - t0:5.0f} s, {len(cache)} entradas distintas de M1", flush=True)
    for g in (0, 1):
        ep.produccion(para_produccion(grupos[str(g)]), np.where(ep.grupo == g)[0], cache, series["cruzada"])
    print(f"  cruzada {time.time() - t0:5.0f} s", flush=True)
    ep.produccion(para_produccion(j_prueba), ep.todos, cache, series["prueba"])
    print(f"  prueba  {time.time() - t0:5.0f} s", flush=True)

    # referencias sin realimentación: no cambian con esta versión (simulación vectorizada, que reproduce el modelo sin lazo)
    d = ep.d
    m0 = ModeloCaudal(cargar_parametros())
    P = ch.preparar(d, m0, os.path.join(HOR, carpeta_prueba, "cache_cm.npz"))
    assert [e[0] for e in P["ev"]] == [e[0] for e in ep.ev]
    refs = {"persistencia": np.repeat(ep.q0[:, None], ep.T, axis=1)}
    for nombre, ruta in (("diaria", os.path.join(RAIZ, "resultados", "estudio", "parametros_diario_antes_de_la_calibracion_horaria.json")),
                         ("constante", os.path.join(HOR, "A1", "parametros_horarios.json")),
                         ("constante+compuerta", os.path.join(HOR, "A2", "parametros_horarios.json")),
                         ("M1 sin realimentación", os.path.join(HOR, "B", "parametros_horarios.json"))):
        par = ch.par_desde_json(leer(ruta))
        par.pop("lazo", None)
        refs[nombre] = ch.simular(P, m0, par)
    X = {k: ep.por_episodio(v) for k, v in {**refs, **series}.items()}

    res = dict(fecha=time.strftime("%Y-%m-%d"), parametros_prueba=carpeta_prueba, parametros_cruzada=carpeta_cruzada)
    res["prueba_2023_2026"] = {k: ep.resumen(X[k], ep.prueba) for k in ("persistencia", "diaria", "constante", "constante+compuerta", "M1 sin realimentación", "prueba")}
    res["diferencias_prueba"] = {f"{a} - {b}": bootstrap(X[a], X[b], ep.prueba) for a, b in
                                 (("prueba", "M1 sin realimentación"), ("prueba", "constante+compuerta"), ("constante+compuerta", "constante"), ("prueba", "diaria"))}

    # validación cruzada: las dos referencias vienen del experimento guardado (mismos episodios y grupos)
    for v, nombre in (("constante", "cv constante+compuerta"), ("fijo", "cv M1 sin realimentación")):
        x = {k: np.zeros(ep.E) for k in ("e2", "n", "po", "ps")}
        for g in (0, 1):
            j = leer(os.path.join(RAIZ, "resultados", "lazo", f"cv_{v}_{g}.json"))
            i = np.array(j["indices"])
            assert (ep.grupo[i] == g).all() and np.allclose(j["test"]["po"], X["persistencia"]["po"][i], atol=0.05)
            for k in x:
                x[k][i] = j["test"][k]
        X[nombre] = x
    nombres_cv = ("persistencia", "diaria", "cv constante+compuerta", "cv M1 sin realimentación", "cruzada")
    res["cruzada_448"] = {k: ep.resumen(X[k], ep.todos) for k in nombres_cv}
    res["cruzada_2023_2026"] = {k: ep.resumen(X[k], ep.prueba) for k in nombres_cv}
    res["diferencias_cruzada"] = {f"{a} - {b}": bootstrap(X[a], X[b], ep.todos) for a, b in
                                  (("cruzada", "cv M1 sin realimentación"), ("cruzada", "cv constante+compuerta"), ("cv M1 sin realimentación", "cv constante+compuerta"))}
    res["final_dentro_de_muestra"] = ep.resumen(X["final"], ep.todos)
    secos = np.where(ep.q0 < 5)[0]
    res["cuenca_seca_cruzada"] = ep.resumen(X["cruzada"], secos)

    # cuánto se separa la simulación con la que se calibra (tabla interpolada) del modelo en producción
    q_tabla = ch.simular(P, m0, ch.par_desde_json(j_final))
    mask = np.arange(ep.T)[None, :] < ep.te[:, None]
    dif = np.abs(q_tabla - series["final"])[mask]
    res["tabla_frente_a_produccion"] = dict(media=float(dif.mean()), p99=float(np.percentile(dif, 99)), maxima=float(dif.max()),
                                            rmse_tabla=ep.resumen(ep.por_episodio(q_tabla), ep.todos)["RMSE"], rmse_produccion=res["final_dentro_de_muestra"]["RMSE"])

    # comprobación con scikit-fuzzy (el de la aplicación) en las mayores crecidas
    mayores = np.argsort(np.nanmax(ep.obs, axis=1))[::-1][:4]
    con_scikit = np.zeros((ep.E, ep.T))
    ep.produccion(para_produccion(j_final), mayores, {}, con_scikit, vectorizado=False)
    res["comprobacion_scikit_fuzzy"] = dict(crecidas=len(mayores), diferencia_maxima=float(np.abs(con_scikit - series["final"])[mayores][mask[mayores]].max()))

    os.makedirs(SALIDA, exist_ok=True)
    with open(os.path.join(SALIDA, "resumen.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    np.savez_compressed(os.path.join(SALIDA, "series.npz"), obs=ep.obs, te=ep.te, inicio=np.array([e[0] for e in ep.ev]), **series,
                        **{k.replace(" ", "_").replace("+", "_"): v for k, v in refs.items()})
    pd.DataFrame(dict(inicio=ep.fechas, grupo=ep.grupo, caudal_inicial=ep.q0.round(2), pico_obs=X["final"]["po"].round(2), pico_final=X["final"]["ps"].round(2),
                      pico_cruzada=X["cruzada"]["ps"].round(2), pico_prueba=X["prueba"]["ps"].round(2),
                      pico_sin_lazo=X["M1 sin realimentación"]["ps"].round(2), pico_constante=X["constante+compuerta"]["ps"].round(2))).to_csv(
        os.path.join(SALIDA, "episodios.csv"), index=False, date_format="%Y-%m-%d %H:%M")

    for bloque in ("prueba_2023_2026", "cruzada_448", "cruzada_2023_2026"):
        print(f"\n{bloque}")
        for k, r in res[bloque].items():
            print(f"  {k:26s} NSE {r['NSE']:.3f} | RMSE {r['RMSE']:5.2f} | MAE {r.get('MAE', float('nan')):5.2f} | pico >=60 {100 * r['pico_grandes']:3.0f} % "
                  f"| >=95: {r['detectadas']}/{r['crecidas']}, falsas {r['falsas']}")
    for bloque in ("diferencias_prueba", "diferencias_cruzada"):
        print(f"\n{bloque} (RMSE, intervalo del 90 %)")
        for k, (d_, lo, hi) in res[bloque].items():
            print(f"  {k:55s} {d_:+.2f} [{lo:+.2f}, {hi:+.2f}]")
    print("\nfinal dentro de muestra:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res["final_dentro_de_muestra"].items()})
    print("cuenca seca (q0 < 5), cruzada:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res["cuenca_seca_cruzada"].items()})
    print("tabla frente a producción:", {k: round(v, 4) for k, v in res["tabla_frente_a_produccion"].items()})
    print(f"con scikit-fuzzy en las {res['comprobacion_scikit_fuzzy']['crecidas']} mayores crecidas: diferencia máxima {res['comprobacion_scikit_fuzzy']['diferencia_maxima']:.4f} m³/s")
    print(f"\n{time.time() - t0:.0f} s; resultados en {SALIDA}")


if __name__ == "__main__":
    args = sys.argv[1:]
    main(args[args.index("--prueba") + 1] if "--prueba" in args else "BL", args[args.index("--cruzada") + 1] if "--cruzada" in args else "CV2L")

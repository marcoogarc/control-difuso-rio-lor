"""
M3 - Nivel de SEGUIMIENTO difuso del río Lor en Parada (no oficial).

Qué hace: convierte el pico de caudal previsto en la probabilidad de que el río cruce cada uno de tres niveles de referencia del propio Lor.
Por qué difuso: el pico previsto tiene un error de unos ±30 % (modelo hidrológico y lluvia prevista), de modo que "pico >= umbral" no es una frontera
sino una transición. En 1.023 emisiones diarias de 2024-2026 (backtest con previsiones reales de lluvia, estudios/backtest_cadena_completa.py) el río, partiendo
por debajo del nivel, lo cruzó en las 48 h siguientes casi nunca (~0,4 %) si el pico previsto quedaba lejos (menos del 60-85 % del nivel), ~20 % si quedaba cerca
(60-115 %) y ~85 % si lo superaba (más del 95-120 %). La transición entre esos tres casos es gradual, y una regla de corte duro la ignora.

Regla (una entrada, tres conjuntos, consecuentes singleton, defuzzificación por altura = Mamdani de consecuentes puntuales):
    SI el pico previsto / nivel es LEJOS     ENTONCES la probabilidad de cruzar es MUY BAJA   (~0,5 %)
    SI el pico previsto / nivel es CERCA     ENTONCES la probabilidad de cruzar es MEDIA      (~20 %)
    SI el pico previsto / nivel es SUPERADO  ENTONCES la probabilidad de cruzar es ALTA       (~80-85 %)
Los consecuentes se estimaron con el backtest de 2024-2026 del modelo en uso (con realimentación) y se validaron dejando un año fuera: la puntuación de Brier mejora
un 5 % respecto a la regla de corte duro con la previsión de 1-2 días (intervalo del 90 % que roza el cero) y un 9 % con la de 3 días. Hay dos juegos de consecuentes: para el pico de las primeras 48 h (previsión emitida ~1 día antes) y para el resto del horizonte (~3 días).

Los NIVELES NO SON OFICIALES: son los percentiles 90, 95 y 99 del caudal horario de 2016-2026 en A031 (27, 42 y 96 m³/s). Los umbrales oficiales de la
CHMS (200, 280 y 480 m³/s) no se han alcanzado en 10 años de datos horarios (máximo 176 m³/s) y siguen existiendo aparte, sin cambios.
"""
import numpy as np
import skfuzzy as fuzz

CATEGORIAS = ("improbable", "posible", "probable")


class AlertaDifusa:
    def __init__(self, cfg):
        self.cfg = cfg
        self.conjuntos = {n: [float(x) for x in p] for n, p in cfg["conjuntos"].items()}

    # ---------------------------------------------------------------- inferencia
    def pertenencias(self, r):
        """Grado de pertenencia de r = pico previsto / nivel a cada conjunto (lejos, cerca, superado)."""
        x = np.array([float(np.clip(r, 0.0, 50.0))])
        return {n: float(fuzz.trapmf(x, p)[0]) for n, p in self.conjuntos.items()}

    def grado(self, r, largo=False):
        """Probabilidad de cruzar el nivel (defuzzificación por altura de los consecuentes)."""
        mu = self.pertenencias(r)
        cons = self.cfg["consecuentes_largo" if largo else "consecuentes_corto"]
        total = sum(mu.values())
        return sum(mu[n] * cons[n] for n in mu) / total if total > 0 else 0.0

    def categoria(self, g):
        if g >= self.cfg["umbral_probable"]:
            return "probable"
        return "posible" if g >= self.cfg["umbral_posible"] else "improbable"

    # ---------------------------------------------------------------- evaluación de una previsión
    def evaluar(self, q, q0, tiempo=None):
        """q: caudal horario previsto desde la emisión (m³/s); q0: caudal observado al emitir.
        Devuelve un dict con una entrada por nivel y un resumen en texto."""
        q = np.asarray(q, float)
        corte = int(self.cfg["ventana_corta_h"])
        corto, largo = q[:corte], q[corte:]
        niveles = []
        for nv in self.cfg["niveles"]:
            U = float(nv["caudal"])
            e = dict(nombre=nv["nombre"], caudal=U, percentil=nv["percentil"], pico_corto=float(corto.max()), r_corto=float(corto.max()) / U,
                     pico_largo=float(largo.max()) if len(largo) else None, r_largo=float(largo.max()) / U if len(largo) else None,
                     ya_superado=bool(q0 >= U))
            if e["ya_superado"]:
                e.update(grado_corto=1.0, grado_largo=1.0 if len(largo) else None, cat="en curso", cat_corto="en curso", cat_largo="en curso" if len(largo) else None)
            else:
                e["grado_corto"] = self.grado(e["r_corto"], False)
                e["grado_largo"] = self.grado(e["r_largo"], True) if len(largo) else None
                e["cat_corto"] = self.categoria(e["grado_corto"])
                e["cat_largo"] = self.categoria(e["grado_largo"]) if len(largo) else None
                orden = [c for c in (e["cat_corto"], e["cat_largo"]) if c]
                e["cat"] = max(orden, key=CATEGORIAS.index)
            if tiempo is not None:
                e["cuando"] = tiempo[int(np.argmax(q))]            # hora del pico de toda la previsión
            niveles.append(e)
        return dict(niveles=niveles, resumen=self.resumen(niveles), maximo=self.maximo(niveles))

    @staticmethod
    def maximo(niveles):
        """Nivel más alto con categoría 'posible', 'probable' o 'en curso' (None si ninguno)."""
        for e in reversed(niveles):
            if e["cat"] in ("posible", "probable", "en curso"):
                return e
        return None

    @staticmethod
    def resumen(niveles):
        m = AlertaDifusa.maximo(niveles)
        if m is None:
            return "sin seguimiento (ningún nivel de referencia es probable)"
        if m["cat"] == "en curso":
            return f"{m['nombre']}: el río ya está por encima de {m['caudal']:g} m³/s"
        g = max(x for x in (m["grado_corto"], m["grado_largo"]) if x is not None)
        return f"{m['nombre']} {m['cat']} ({100 * g:.0f} % de cruzar {m['caudal']:g} m³/s)"

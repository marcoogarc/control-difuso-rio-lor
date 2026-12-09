"""
Predicción de caudales - Río Lor en Parada (Cuenca Miño-Sil)
Control difuso (Mamdani) + tránsito hidrológico dual (superficial rápido + subterráneo lento NO lineal).

CAMBIOS RESPECTO A LA V1 (calibrados con 10 años de caudal medio diario de la CHMS, ver calibracion.py):
  - 13,33 m³/s (caudal MEDIO INTERANUAL) ya no actúa como suelo de la recesión ni se dibuja:
    el 76 % de los días el caudal real está por debajo.
  - Embalse lento no lineal  -dQ/dt = a·Q^b  con a y b ajustados a las recesiones reales
    (la constante de vaciado crece al bajar el caudal: de ~100 h en crecida a >2000 h en estiaje).
  - El estado de la cuenca entra al difuso con el caudal previo (3.ª entrada), que en los datos es
    el mejor predictor de cuánto reacciona el río a la lluvia. La humedad del suelo manual sale del
    núcleo difuso: no hay serie de suelo para validarla.
  - 4.ª entrada difusa: tendencia del caudal (bajando / estable / subiendo, en %/día), calculada con el
    caudal de hace 24 h. 'Estable' deja las reglas como estaban; 'bajando' baja y 'subiendo' sube
    medio nivel el coeficiente C. Si no se conoce el caudal de hace 24 h se asume estable.
  - Realimentación (parámetro 'realimentacion'): en cada hora M1 recibe como caudal previo y tendencia los que el
    propio modelo va simulando, no los del inicio del episodio; así "ve" que el río está creciendo. La compuerta de
    humedad sigue usando el caudal inicial. Se ajusta con calibracion_horaria.py --lazo y se evalúa con
    estudios/evaluar_modelo_en_produccion.py.
  - Conjuntos de 'previa' y 'caudal' anclados a los cuantiles de los datos; 'escala_c', 'f_infiltracion' y la
    compuerta se calibran con los datos horarios (calibracion_horaria.py).
  - Compuerta difusa de humedad (estudio_compuerta_caudal.py): el C de M1 se multiplica por el grado en que
    la cuenca está "recargada", según la lluvia acumulada con memoria de 10 días (W). Con caudal bajo hace
    falta mucha más lluvia acumulada para recargarla. Corrige la sobrestimación con la cuenca seca.
"""
import json
import os

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

AQUI = os.path.dirname(os.path.abspath(__file__))
RUTA_PARAMETROS = os.path.join(AQUI, "parametros.json")

# ------------------------------------------------------------------ PARÁMETROS
# Valores por defecto; calibracion.py los sobrescribe en parametros.json
PARAMETROS_POR_DEFECTO = {
    "area_km2": 366.99,                # km², cuenca en la estación de Parada
    "recesion_a": 0.00024,             # -dQ/dt = a·Q^b   (Q en m³/s, t en horas)
    "recesion_b": 1.894,
    "k_rapido_h": 5.0,                 # h, embalses superficiales (NO identificable con datos diarios)
    "tau_humedad_h": 72.0,             # h que "recuerda" la cuenca la lluvia caída
    "escala_c": 0.4,                   # factor sobre el C difuso (calibrado)
    "f_infiltracion": 0.2,             # fracción del agua no escurrida que recarga el embalse lento
    # Compuerta de humedad: G = g0 si W <= a, 1 si W >= a + ancho, con a = a_humeda + (a_seca - a_humeda)·mu_bajo(caudal)
    "humedad_tau_d": 30.0,             # días de memoria de la lluvia acumulada W
    "humedad_a_humeda": 0.0,           # mm de W a partir de los que empieza a recargarse si el caudal NO es bajo
    "humedad_a_seca": 100.0,           # ídem si el caudal es bajo (conjunto 'bajo' de M1)
    "humedad_ancho": 80.0,             # mm de W entre "sin recargar" y "recargada"
    "humedad_g0": 0.1,                 # fracción de C que queda con la cuenca sin recargar
    "retardos_zonas_h": [6, 3, 1],     # h que tarda en llegar a Parada la escorrentía rápida de cada zona (cabecera, tramo medio, final).
                                       # Prudente: retardos mayores (12/5/1, 18/8/4) ajustan mejor las olas modestas pero retrasan 4-8 h el pico de las crecidas
    "realimentacion": True,            # M1 ve en cada hora el caudal y la tendencia simulados (False: los del inicio, fijos durante el episodio)
    # La previsión de ICON-EU se queda corta en los tres pluviómetros, sobre todo en la cabecera. Factor = lluvia medida / prevista con 1 día de
    # antelación (2024-2026); estable entre años. Se aplica a la lluvia prevista antes de simular (estudios/backtest_cadena_completa.py --corregir).
    "correccion_prevision": {"P018": 1.32, "M035": 1.05, "A031": 1.13},
    # M3 (alerta.py): niveles de SEGUIMIENTO no oficiales = percentiles 90/95/99 del caudal horario de A031, 2016-2026 (datos CHMS, 88.370 h), y el difuso que
    # pasa del pico previsto / nivel a la probabilidad de cruzarlo. Conjuntos y consecuentes de estudios/m3_alerta_difusa.py (backtest 2024-2026, ICON-EU corregida, con el modelo adoptado).
    "alerta_m3": {
        "niveles": [{"nombre": "Seguimiento I", "caudal": 27.0, "percentil": 90},
                    {"nombre": "Seguimiento II", "caudal": 42.0, "percentil": 95},
                    {"nombre": "Seguimiento III", "caudal": 96.0, "percentil": 99}],
        "ventana_corta_h": 48,         # el pico de las primeras 48 h usa los consecuentes de la previsión de ~1 día; el resto del horizonte, los de ~3 días
        "conjuntos": {"lejos": [-1, -0.5, 0.6, 0.85], "cerca": [0.6, 0.9, 0.95, 1.15], "superado": [0.95, 1.2, 99, 100]},   # sobre r = pico previsto / nivel
        "consecuentes_corto": {"lejos": 0.003, "cerca": 0.137, "superado": 0.786},
        "consecuentes_largo": {"lejos": 0.005, "cerca": 0.135, "superado": 0.756},
        "umbral_posible": 0.10,        # grado desde el que se habla de "posible" (unas 2-5 veces la frecuencia habitual de cruce, 2-5 %)
        "umbral_probable": 0.50,       # "probable": más probable que no
    },
}
HORAS_EXTRA = 72        # horas sin lluvia tras un escenario sintético para ver la recesión
                        # (con la previsión real no se añaden: la simulación acaba donde acaba la previsión)
DIAS_PREVIOS = 5
UMBRAL_LLUVIA = 0.01    # mm/h por debajo del cual no se evalúa el difuso
UMBRALES = {"Amarillo": (200, "#FFC107"), "Naranja": (280, "#FD7E14"), "Rojo": (480, "#DC3545")}


def cargar_parametros(ruta=RUTA_PARAMETROS):
    p = dict(PARAMETROS_POR_DEFECTO)
    if os.path.exists(ruta):
        with open(ruta, encoding="utf-8") as f:
            p.update({k: v for k, v in json.load(f).items() if k in p})
    return p


# ------------------------------------------------------------------ SISTEMA DIFUSO
NIVELES_C = ("bajo", "medio", "alto", "muy_alto")


def tabla_reglas():
    """Las 81 reglas de M1 como tuplas (caudal, previa, lluvia, tendencia, nivel de C). Las usan el sistema difuso y la explicación de la app."""
    reglas = []
    for t, nt in enumerate(("bajando", "estable", "subiendo")):
        for q, nq in enumerate(("bajo", "medio", "alto")):
            for p, npv in enumerate(("seca", "humeda", "saturada")):
                for l, nl in enumerate(("debil", "moderada", "fuerte")):
                    reglas.append((nq, npv, nl, nt, NIVELES_C[min(3, max(0, (q + p + l + t - 1) // 2))]))
    return reglas


def construir_sistema_difuso():
    lluvia = ctrl.Antecedent(np.arange(0, 30.1, 0.1), "lluvia")    # mm/h
    previa = ctrl.Antecedent(np.arange(0, 201, 1), "previa")       # mm ponderados
    caudal = ctrl.Antecedent(np.arange(0, 501, 1), "caudal")       # m³/s antes de la lluvia
    tendencia = ctrl.Antecedent(np.arange(-60, 151, 1), "tendencia")  # % de cambio del caudal en 24 h
    C      = ctrl.Consequent(np.arange(0, 1.001, 0.01), "C")

    lluvia["debil"]    = fuzz.trapmf(lluvia.universe, [0, 0, 1, 2.5])
    lluvia["moderada"] = fuzz.trimf(lluvia.universe,  [1.5, 4, 7])
    lluvia["fuerte"]   = fuzz.trapmf(lluvia.universe, [5, 8, 30, 30])

    # Ancladas a los datos: la reacción por mm pasa de ~0,03 (previa < 4 mm) a ~1 (previa > 23 mm)
    previa["seca"]     = fuzz.trapmf(previa.universe, [0, 0, 4, 10])
    previa["humeda"]   = fuzz.trimf(previa.universe,  [4, 14, 28])
    previa["saturada"] = fuzz.trapmf(previa.universe, [15, 28, 200, 200])

    # Ancladas a los datos: reacción por mm ~0,03 (< 5 m³/s), ~0,08 (5-12), ~0,3 (12-32), ~0,8 (> 32)
    caudal["bajo"]  = fuzz.trapmf(caudal.universe, [0, 0, 5, 10])
    caudal["medio"] = fuzz.trapmf(caudal.universe, [5, 12, 25, 40])
    caudal["alto"]  = fuzz.trapmf(caudal.universe, [25, 40, 500, 500])

    # Anclados a los cuantiles del cambio diario del caudal en días de lluvia (mediana ≈ -0,5 %/día, p75 ≈ +9 %/día)
    tendencia["bajando"]  = fuzz.trapmf(tendencia.universe, [-60, -60, -8, -2])
    tendencia["estable"]  = fuzz.trimf(tendencia.universe,  [-5, 0, 5])
    tendencia["subiendo"] = fuzz.trapmf(tendencia.universe, [2, 8, 150, 150])

    C["bajo"]     = fuzz.trapmf(C.universe, [0, 0, 0.05, 0.2])
    C["medio"]    = fuzz.trimf(C.universe,  [0.1, 0.3, 0.5])
    C["alto"]     = fuzz.trimf(C.universe,  [0.35, 0.55, 0.75])
    C["muy_alto"] = fuzz.trapmf(C.universe, [0.6, 0.8, 1, 1])

    # Regla: nivel de C = mitad (entera) de la suma de niveles de caudal, previa y lluvia (0..2 cada una),
    # más un ajuste de tendencia: bajando -1, estable 0, subiendo +1 (con 'estable' son las 27 reglas de antes).
    reglas = [ctrl.Rule(caudal[nq] & previa[npv] & lluvia[nl] & tendencia[nt], C[nivel]) for nq, npv, nl, nt, nivel in tabla_reglas()]

    return ctrl.ControlSystemSimulation(ctrl.ControlSystem(reglas)), (lluvia, previa, caudal, tendencia, C)


# ------------------------------------------------------------------ MODELO
class ModeloCaudal:
    PASOS_CACHE = (0.05, 0.5, 0.25, 2.0)   # redondeo de (lluvia mm/h, previa mm, caudal m³/s, tendencia %) para memorizar el difuso

    def __init__(self, params=None):
        P = params or cargar_parametros()
        self.area = P["area_km2"]
        self.recesion_a, self.recesion_b, self.k_rapido = P["recesion_a"], P["recesion_b"], P["k_rapido_h"]
        self.escala_c = P["escala_c"]
        self.f_inf = P["f_infiltracion"]
        self.alfa_rapido = np.exp(-1.0 / P["k_rapido_h"])
        self.beta = np.exp(-1.0 / P["tau_humedad_h"])
        self.tau = P["tau_humedad_h"]
        # Embalse lento Q = c·S^m. De -dQ/dt = a·Q^b  =>  m = 1/(2-b),  c = (a/m)^m
        self.m = 1.0 / (2.0 - P["recesion_b"])
        self.c = (P["recesion_a"] / self.m) ** self.m
        self.retardos = [int(x) for x in P["retardos_zonas_h"]]
        self.realimentacion = bool(P.get("realimentacion", True))
        self.alerta_cfg = P["alerta_m3"]
        self.correccion = dict(P.get("correccion_prevision") or {})
        self.hum_tau, self.hum_g0 = P["humedad_tau_d"], P["humedad_g0"]
        self.hum_a_humeda, self.hum_a_seca, self.hum_ancho = P["humedad_a_humeda"], P["humedad_a_seca"], P["humedad_ancho"]
        self.sim, self.variables = construir_sistema_difuso()
        self._cache = {}

    def corregir_prevision(self, prevision, estaciones):
        """Lluvia prevista (DataFrame, una columna por estación) multiplicada por el factor de cada estación: ICON-EU se queda corto."""
        return prevision.assign(**{e.nombre: prevision[e.nombre] * self.correccion.get(e.codigo, 1.0) for e in estaciones})

    def humedad_acumulada(self, lluvias_dias):
        """W (mm): lluvia de los días anteriores (ayer primero) con peso exp(-edad / humedad_tau_d).
        Con pocos días de historia queda por debajo de su valor real."""
        return float(sum(p * np.exp(-(d + 0.5) / self.hum_tau) for d, p in enumerate(lluvias_dias)))

    def grado_recarga(self, humedad_mm, caudal_m3s):
        """Grado de pertenencia a 'cuenca recargada' (entre g0 y 1). El umbral sube si el caudal es bajo."""
        mu_bajo = float(fuzz.trapmf(np.array([float(caudal_m3s)]), [0, 0, 5, 10])[0])      # conjunto 'bajo' de M1
        a = self.hum_a_humeda + (self.hum_a_seca - self.hum_a_humeda) * mu_bajo
        return self.hum_g0 + (1 - self.hum_g0) * float(np.clip((humedad_mm - a) / self.hum_ancho, 0, 1))

    def coef_escorrentia(self, lluvia_mmh, previa_mm, caudal_m3s, tendencia_pct=0.0, humedad_mm=None, caudal_compuerta=None):
        """C difuso escalado y, si se da la humedad acumulada, multiplicado por el grado de recarga.
        La salida de M1 se memoriza por entradas redondeadas a PASOS_CACHE. caudal_compuerta: caudal con el que se decide
        la recarga si no es el mismo que entra en M1 (con realimentación M1 ve el simulado y la compuerta el inicial)."""
        pl, pp, pq, pt = self.PASOS_CACHE
        clave = (round(lluvia_mmh / pl), round(previa_mm / pp), round(caudal_m3s / pq), round(tendencia_pct / pt))
        if clave not in self._cache:
            self.sim.input["lluvia"] = float(np.clip(clave[0] * pl, 0, 30))
            self.sim.input["previa"] = float(np.clip(clave[1] * pp, 0, 200))
            self.sim.input["caudal"] = float(np.clip(clave[2] * pq, 0, 500))
            self.sim.input["tendencia"] = float(np.clip(clave[3] * pt, -60, 150))
            self.sim.compute()
            self._cache[clave] = self.sim.output["C"]
        recarga = 1.0 if humedad_mm is None else self.grado_recarga(humedad_mm, caudal_m3s if caudal_compuerta is None else caudal_compuerta)
        return min(1.0, self.escala_c * self._cache[clave] * recarga)

    def lluvia_previa_ponderada(self, lluvias_dias):
        edades_h = [24 * (d + 1) - 12 for d in range(len(lluvias_dias))]
        return sum(p * np.exp(-e / self.tau) for p, e in zip(lluvias_dias, edades_h))

    @staticmethod
    def tendencia_pct(q_inicial, q_hace_24h):
        """Cambio relativo del caudal en 24 h (%). Sin dato, se asume estable (0)."""
        if q_hace_24h is None:
            return 0.0
        return float(np.clip((q_inicial - q_hace_24h) / max(q_inicial, 0.05) * 100.0, -60, 150))

    @staticmethod
    def historia_previa(q0, q_hace_24h):
        """Caudal de las 25 horas anteriores al inicio (de la -25 a la -1): la recta entre el de hace 24 h y el actual; sin dato, constante."""
        return list(np.linspace(q0 if q_hace_24h is None else float(q_hace_24h), q0, 25))

    def entradas_caudal(self, q, q_inicial, q_hace_24h=None):
        """Caudal previo y tendencia que vio M1 en cada hora de una simulación q ya hecha (para explicarla)."""
        q0 = max(float(q_inicial), 0.05)
        if not self.realimentacion:
            return np.full(len(q), q0), np.full(len(q), self.tendencia_pct(q0, q_hace_24h))
        serie = np.concatenate([self.historia_previa(q0, q_hace_24h), q])
        q_in = serie[24:24 + len(q)]                    # el de la hora anterior
        return q_in, np.array([self.tendencia_pct(a, b) for a, b in zip(q_in, serie[:len(q)])])

    def simular(self, lluvia_mmh, q_inicial, lluvias_dias, q_hace_24h=None, horas_extra=HORAS_EXTRA, humedad_mm=None):
        """lluvia_mmh: lluvia horaria (mm/h) sobre toda la cuenca. Devuelve (lluvia, caudal, C) por hora.
        humedad_mm: lluvia acumulada W al empezar; sin ella se estima con lluvias_dias (queda corta si son pocos días)."""
        lluvia = np.append(np.asarray(lluvia_mmh, float), np.zeros(horas_extra))
        previa = self.lluvia_previa_ponderada(lluvias_dias)
        q0 = max(float(q_inicial), 0.05)
        tend = self.tendencia_pct(q0, q_hace_24h)
        W = self.humedad_acumulada(lluvias_dias) if humedad_mm is None else float(humedad_mm)
        e_w = np.exp(-1.0 / (24.0 * self.hum_tau))

        # Todo el caudal inicial está en el embalse lento: la recesión ajustada a los datos ya
        # incluye la cola de las crecidas. El embalse rápido arranca vacío.
        S = (q0 / self.c) ** (1.0 / self.m)
        r1 = r2 = 0.0
        serie = self.historia_previa(q0, q_hace_24h)        # caudal hora a hora; las 25 primeras son anteriores al inicio
        coefs = []
        for i in lluvia:
            C = 0.0
            if i > UMBRAL_LLUVIA:
                q_in, t_in = (serie[-1], self.tendencia_pct(serie[-1], serie[-25])) if self.realimentacion else (q0, tend)
                C = self.coef_escorrentia(i, previa, q_in, t_in, W, caudal_compuerta=q0)
            previa = self.beta * previa + i
            W = W * e_w + i

            volumen = i * self.area / 3.6                 # mm/h sobre km² -> m³/s
            entrada_rapida = C * volumen
            entrada_lenta = self.f_inf * (1 - C) * volumen

            # Tránsito rápido: dos embalses lineales en cascada
            r1 = self.alfa_rapido * r1 + (1 - self.alfa_rapido) * entrada_rapida
            r2 = self.alfa_rapido * r2 + (1 - self.alfa_rapido) * r1
            # Tránsito lento no lineal (balance de masa: recarga - descarga)
            S = max(S + entrada_lenta - self.c * S ** self.m, 1e-9)

            serie.append(r2 + self.c * S ** self.m)
            coefs.append(C)
        return lluvia, np.array(serie[25:]), np.array(coefs)

    def simular_zonas(self, lluvia_zonas, q_inicial, lluvias_dias, q_hace_24h=None, humedad_mm=None, hist_zonas=None, horas_extra=None):
        """Como simular, pero con la lluvia de cada zona (una por pluviómetro, mismo peso de área) y un retardo del camino rápido por
        zona (retardos_zonas_h): el agua de la cabecera tarda horas en llegar a Parada, la del final de cuenca casi nada, de modo que
        el pico llega DESPUÉS de la lluvia. hist_zonas: lluvia de las horas anteriores al inicio (zonas x horas), cuya agua aún está en
        tránsito. horas_extra: horas sin lluvia añadidas al final (por defecto, el mayor retardo, para ver llegar el agua en tránsito).
        Devuelve (lluvia areal, caudal, C ponderado por la lluvia) por hora."""
        R = np.asarray(lluvia_zonas, float)
        nz = R.shape[0]
        lags = self.retardos[:nz]
        H = max(lags)
        R = np.hstack([R, np.zeros((nz, max(lags) if horas_extra is None else horas_extra))])
        hist = np.zeros((nz, 0)) if hist_zonas is None else np.asarray(hist_zonas, float)[:, -H:]
        hist = np.hstack([np.zeros((nz, H - hist.shape[1])), hist])
        T = R.shape[1]
        q0 = max(float(q_inicial), 0.05)
        tend = self.tendencia_pct(q0, q_hace_24h)
        previa = self.lluvia_previa_ponderada(lluvias_dias)
        W = self.humedad_acumulada(lluvias_dias) if humedad_mm is None else float(humedad_mm)
        e_w = np.exp(-1.0 / (24.0 * self.hum_tau))
        todo = np.hstack([hist, R])                              # columna j = H + t
        C = np.zeros_like(todo)
        vol = todo * (self.area / nz) / 3.6                      # m³/s equivalentes de cada zona
        for j in range(H):                                       # agua que ya está en tránsito: con las entradas del inicio
            for z in range(nz):
                if todo[z, j] > UMBRAL_LLUVIA:
                    C[z, j] = self.coef_escorrentia(todo[z, j], previa, q0, tend, W)
        S = (q0 / self.c) ** (1.0 / self.m)
        r1 = r2 = 0.0
        serie = self.historia_previa(q0, q_hace_24h)
        for j in range(H, H + T):                                # el C de cada hora y el tránsito avanzan juntos
            q_in, t_in = (serie[-1], self.tendencia_pct(serie[-1], serie[-25])) if self.realimentacion else (q0, tend)
            for z in range(nz):
                if todo[z, j] > UMBRAL_LLUVIA:
                    C[z, j] = self.coef_escorrentia(todo[z, j], previa, q_in, t_in, W, caudal_compuerta=q0)
            ia = float(todo[:, j].mean())
            previa, W = self.beta * previa + ia, W * e_w + ia
            entrada = sum(C[z, j - lags[z]] * vol[z, j - lags[z]] for z in range(nz))
            r1 = self.alfa_rapido * r1 + (1 - self.alfa_rapido) * entrada
            r2 = self.alfa_rapido * r2 + (1 - self.alfa_rapido) * r1
            S = max(S + self.f_inf * float(((1 - C[:, j]) * vol[:, j]).sum()) - self.c * S ** self.m, 1e-9)
            serie.append(r2 + self.c * S ** self.m)
        q = np.array(serie[25:])
        lluvia = R.mean(axis=0)
        peso = (C[:, H:] * R).sum(axis=0)
        return lluvia, q, np.divide(peso, R.sum(axis=0), out=np.zeros(T), where=R.sum(axis=0) > 0)


# ------------------------------------------------------------------ ESCENARIOS (sintéticos, para probar el sistema)
def escenarios():
    return {
        "1": ("Dos tormentas", np.array([0.5, 1, 2, 3, 4, 3, 2, 1, 0.5] + [0] * 11 + [1, 2, 4, 6, 5, 3, 1.5, 0.5] + [0] * 20)),
        "2": ("Frente frío (corto e intenso)", np.array([0] * 4 + [0.5, 2, 4, 6, 4, 2, 1, 0.5] + [0] * 36)),
        "3": ("Lluvia persistente", np.array([0] * 2 + [1.5] * 35 + [1.0, 0.5, 0.0] + [0] * 8)),
        "4": ("Calma (recesión pura)", np.zeros(48)),
    }


def serie(*tramos):
    """serie((valor, horas), ...) -> array horario de lluvia."""
    return np.concatenate([np.full(h, v, float) for v, h in tramos])


def escenarios_estres():
    """Pruebas de estrés: la lluvia Y el estado de la cuenca vienen fijados (no se piden datos).
    (nombre, lluvia mm/h, caudal inicial, caudal hace 24 h, lluvia de los 5 días previos, qué se espera)"""
    tormenta = serie((0, 4), (20, 4), (0, 40))
    return {
        "6": ("Caos total", serie((0, 3), (8, 2), (0, 5), (0.3, 6), (25, 1), (0, 4), (2, 10), (0, 3), (12, 3), (0.5, 11)),
              15, 10, [20, 0, 35, 0, 5], "picos separados, sin valores raros"),
        "7": ("Sequía + tormenta brutal", tormenta,
              1.5, 1.8, [0, 0, 0, 0, 0], "respuesta pequeña: suelo seco (cf. 14-oct-2018: 45 mm, q=3)"),
        "8": ("Saturado + misma tormenta", tormenta,
              60, 40, [40, 30, 25, 20, 10], "respuesta mucho mayor que el anterior"),
        "9": ("Diluvio histórico", serie((0, 2), (15, 12), (5, 12), (0, 22)),
              120, 90, [60, 50, 40, 30, 20], "¿llega a umbral amarillo?"),
        "10": ("Río alto sin lluvia", np.zeros(48),
               100, 60, [50, 40, 0, 0, 0], "solo puede bajar (la tendencia no crea agua)"),
        "11": ("Llovizna eterna", np.full(48, 0.3),
               8, 8, [3, 3, 3, 3, 3], "subida lenta y suave"),
        "12": ("Fuera de rango", serie((0, 2), (60, 3), (0, 43)),
               0.0, None, [300, 300, 0, 0, 0], "q=0, 60 mm/h (> universo 30), previa enorme: no debe romper"),
        "13": ("Datos contradictorios", serie((0, 2), (10, 6), (0, 40)),
               10, 40, [0, 0, 0, 0, 0], "río cayendo 300 %/día y sin lluvia previa"),
        "14": ("Lluvia al final", serie((0, 40), (10, 8)),
               10, 10, [10, 5, 0, 0, 0], "el pico cae tras la previsión: ¿se ve?"),
    }


# ------------------------------------------------------------------ ENTRADA POR TERMINAL
def leer(texto, obligatorio, maximo=None):
    while True:
        t = input(texto).strip().replace(",", ".")
        if not t and not obligatorio:
            return 0.0
        try:
            v = float(t)
            if v >= 0 and (maximo is None or v <= maximo):
                return v
        except ValueError:
            pass
        print("  Valor no válido.")


# ------------------------------------------------------------------ PRINCIPAL
# La salida detallada (tablas, hidrograma, funciones de pertenencia) va al informe HTML de informe.py;
# el terminal solo muestra el menú y un resumen de una línea por escenario.
#   python selectores.py              -> abre el informe en el navegador al terminar
#   python selectores.py --no-abrir   -> solo lo guarda en resultados/informes/
if __name__ == "__main__":
    import sys
    from datetime import timedelta

    import informe
    from alerta import AlertaDifusa
    from fuentes import ESTACIONES, ErrorFuente, estado_cuenca_chms, lluvia_areal, prevision_lluvia_horaria

    prevision = None
    try:
        prevision = prevision_lluvia_horaria(ESTACIONES)
        total = sum(e.peso * prevision[e.nombre].sum() for e in ESTACIONES)
        print(f"\nPrevisión Open-Meteo: {total:.1f} mm sobre la cuenca en {len(prevision)} h, antes de corregirla "
              f"(hasta el {prevision.index[-1].tz_convert('Europe/Madrid'):%d/%m %H:%M}). Detalle por día y estación en el informe.")
    except ErrorFuente as exc:
        print(f"\n  [!] {exc}: sin previsión de lluvia.")

    lista = escenarios()
    estres = escenarios_estres()
    print("\nLluvia:  " + "  ".join(f"{k}) {n}" for k, (n, _) in lista.items()) + "  5) Previsión real (~5 días)")
    print("Estrés:  " + "  ".join(f"{k}) {n}" for k, (n, *_) in estres.items()) + "  T) Todas")
    op = input(f"Opción [1-{max(map(int, estres))}, T] (Enter = 1): ").strip().upper()

    extra, inicio, estado = HORAS_EXTRA, None, None
    if op == "T" or op in estres:
        casos = list(estres.values()) if op == "T" else [estres[op]]
        modelo, humedad = ModeloCaudal(), None        # pruebas de estrés: la humedad sale de sus 5 días previos
    else:
        nombre, lluvia_in = lista.get(op, lista["1"])
        if op == "5":
            if prevision is not None:
                lluvia_in = lluvia_areal({e.nombre: prevision[e.nombre].values for e in ESTACIONES})
                zonas_in = np.array([prevision[e.nombre].values for e in ESTACIONES])
                nombre = "Previsión Open-Meteo (ICON-EU)"
                extra = 0
                inicio = prevision.index[0].tz_convert("Europe/Madrid").tz_localize(None)
            else:
                print("  [!] Sin previsión de Open-Meteo. Se usa el escenario 1.")

        modelo = ModeloCaudal()
        if op == "5" and prevision is not None:
            prevision = modelo.corregir_prevision(prevision, ESTACIONES)
            lluvia_in = lluvia_areal({e.nombre: prevision[e.nombre].values for e in ESTACIONES})
            zonas_in = np.array([prevision[e.nombre].values for e in ESTACIONES])
        print("Consultando el SAIH de la CHMS (navegador en segundo plano, alrededor de 1 minuto)...")
        estado = estado_cuenca_chms(DIAS_PREVIOS, tau_humedad_d=modelo.hum_tau)
        if estado and len(estado[2]) == DIAS_PREVIOS:
            q0, q24, dias, t, humedad, historia, obs48 = estado
            dias = [round(x, 1) for x in dias]
            estado = (q0, q24, dias, t, humedad, historia, obs48)
        else:
            print("\nDatos obligatorios:")
            q0 = estado[0] if estado else leer("  Caudal inicial actual (m³/s): ", True)
            estado = None
            t24 = input("  Caudal hace 24 h (m³/s) [Enter = no lo sé, se asume estable]: ").strip().replace(",", ".")
            try:
                q24 = float(t24) if t24 else None
            except ValueError:
                q24 = None
            print("Lluvia de días previos en mm (Enter = menos de 1 mm):")
            dias = [leer(f"  Hace {d} día{'s' if d > 1 else ''}{' (ayer)' if d == 1 else ''}: ", False)
                    for d in range(1, DIAS_PREVIOS + 1)]
            mes = leer("  Lluvia total de los últimos 30 días, en mm (Enter = solo los 5 días anteriores): ", False)
            # el resto del mes se sitúa hacia la mitad del periodo que falta (unos 17 días atrás)
            humedad = modelo.humedad_acumulada(dias) + max(mes - sum(dias), 0.0) * np.exp(-17.0 / modelo.hum_tau)
        casos = [(nombre, lluvia_in, q0, q24, dias, "")]

    resultados = []
    for nombre, lluvia_in, q0, q24, dias, esperado in casos:
        W0 = modelo.humedad_acumulada(dias) if humedad is None else humedad
        if op == "5" and prevision is not None and estado is not None:       # previsión real: retardo por zonas
            hist = np.array([estado[6][f"p_{e.codigo}"].fillna(0).values for e in ESTACIONES]) if f"p_{ESTACIONES[0].codigo}" in estado[6] else None
            lluvia, q, coefs = modelo.simular_zonas(zonas_in, q0, dias, q_hace_24h=q24, humedad_mm=W0, hist_zonas=hist)
        else:
            lluvia, q, coefs = modelo.simular(lluvia_in, q0, dias, q_hace_24h=q24, horas_extra=extra, humedad_mm=W0)
        tiempo = ([inicio + timedelta(hours=h) for h in range(len(q))] if inicio is not None
                  else list(range(1, len(q) + 1)))
        superados = [n for n, (v, _) in UMBRALES.items() if q.max() >= v]
        m3 = AlertaDifusa(modelo.alerta_cfg).evaluar(q, q0, tiempo)
        print(f"  {nombre}: caudal {q0:g} -> pico {q.max():.1f} m³/s (hora {q.argmax() + 1}), "
              f"lluvia {lluvia.sum():.1f} mm, aviso CHMS: {superados[-1] if superados else 'ninguno'}; seguimiento: {m3['resumen']}")
        resultados.append(dict(nombre=nombre, esperado=esperado, q0=q0, q24=q24, dias=dias, lluvia=lluvia, q=q, m3=m3,
                               coefs=coefs, tiempo=tiempo, tendencia=modelo.tendencia_pct(q0, q24),
                               humedad=W0, recarga=modelo.grado_recarga(W0, max(q0, 0.05)),
                               obs=estado[6] if (estado and inicio is not None) else None, ahora=estado[3] if estado else None))

    con_prevision = prevision if not (op == "T" or op in estres) else None    # la previsión real no pinta nada en las pruebas
    ruta = informe.generar(resultados, modelo, UMBRALES, con_prevision, ESTACIONES, estado, abrir="--no-abrir" not in sys.argv)
    print(f"Informe: {ruta}")

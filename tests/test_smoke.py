"""Pruebas rápidas del sistema: modelo hidrológico, lógica difusa, seguimiento M3 y API de la aplicación.
    python -m unittest discover -s tests -v
"""
import json
import os
import sys
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
sys.path.insert(0, os.path.join(RAIZ, "estudios"))

import app
from alerta import AlertaDifusa
from difuso_vectorizado import crear
from selectores import ModeloCaudal, tabla_reglas

TORMENTA = [2, 5, 9, 12, 9, 5, 2]          # mm/h


class ModeloTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = ModeloCaudal()

    def pico(self, lluvia, q0, humedad):
        _, q, _ = self.m.simular(lluvia, q0, [10, 5, 0, 0, 0], q_hace_24h=q0, humedad_mm=humedad)
        self.assertTrue(np.all(np.isfinite(q)) and np.all(q >= 0))
        return q.max()

    def test_mas_lluvia_no_baja_el_pico(self):
        picos = [self.pico([x * f for x in TORMENTA], 10, 80) for f in (0.5, 1, 2)]
        self.assertTrue(picos[0] <= picos[1] <= picos[2], picos)

    def test_cuenca_seca_responde_menos_que_humeda(self):
        self.assertLess(self.pico(TORMENTA, 2, 5), self.pico(TORMENTA, 25, 150))

    def test_lluvia_prevista_corregida_por_estacion(self):
        import pandas as pd
        from fuentes import ESTACIONES
        prevision = pd.DataFrame({e.nombre: np.ones(3) for e in ESTACIONES})
        corregida = self.m.corregir_prevision(prevision, ESTACIONES)
        for e in ESTACIONES:
            self.assertAlmostEqual(corregida[e.nombre].iloc[0], self.m.correccion[e.codigo])
        self.assertGreater(self.m.correccion["P018"], 1.0)            # ICON-EU se queda corto en la cabecera
        self.assertEqual(prevision.iloc[0].tolist(), [1.0] * len(ESTACIONES))

    def test_sin_lluvia_el_rio_solo_baja(self):
        _, q, _ = self.m.simular([0] * 24, 30, [0] * 5, q_hace_24h=33, humedad_mm=20)
        self.assertTrue(np.all(np.diff(q) <= 1e-9))


class DifusoTest(unittest.TestCase):
    def test_base_de_reglas_completa(self):
        reglas = tabla_reglas()
        self.assertEqual(len(reglas), 81)
        self.assertEqual(len({r[:4] for r in reglas}), 81)

    def test_version_vectorizada_igual_que_scikit_fuzzy(self):
        m = ModeloCaudal()
        m.escala_c = 1.0
        rng = np.random.default_rng(0)
        X = np.column_stack([rng.uniform(0, 30, 25), rng.uniform(0, 200, 25), rng.uniform(0.3, 300, 25), rng.uniform(-60, 150, 25)])
        referencia = np.array([m.coef_escorrentia(*x) for x in X])
        self.assertLess(np.abs(crear(m)(*X.T) - referencia).max(), 1e-3)


class SeguimientoTest(unittest.TestCase):
    def setUp(self):
        self.a = AlertaDifusa(ModeloCaudal().alerta_cfg)

    def test_probabilidad_creciente_y_acotada(self):
        g = [self.a.grado(r) for r in (0.2, 0.7, 0.9, 1.05, 1.5)]
        self.assertTrue(all(0 <= x <= 1 for x in g))
        self.assertEqual(g, sorted(g))

    def test_nivel_ya_superado(self):
        r = self.a.evaluar(np.full(60, 50.0), 50.0)
        self.assertEqual(r["maximo"]["cat"], "en curso")


class ApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.servidor = ThreadingHTTPServer(("127.0.0.1", 0), app.Manejador)
        cls.base = f"http://127.0.0.1:{cls.servidor.server_address[1]}"
        threading.Thread(target=cls.servidor.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.servidor.shutdown()
        cls.servidor.server_close()

    def pedir(self, ruta, cuerpo=None):
        datos = None if cuerpo is None else json.dumps(cuerpo).encode()
        with urllib.request.urlopen(urllib.request.Request(self.base + ruta, data=datos), timeout=120) as r:
            self.assertEqual(r.status, 200)
            return r.read()

    def test_pagina_y_ficheros(self):
        for ruta in ("/", "/app.js", "/estilo.css", "/plotly.js"):
            self.assertGreater(len(self.pedir(ruta)), 1000, ruta)

    def test_datos_de_las_pestanas(self):
        self.assertEqual(len(json.loads(self.pedir("/api/difuso"))["reglas"]), 81)
        self.assertEqual(len(json.loads(self.pedir("/api/validacion"))["secciones"]), 5)
        self.assertGreater(json.loads(self.pedir("/api/datos"))["horas"], 80000)
        self.assertTrue(json.loads(self.pedir("/api/estado"))["hay"])

    def test_simulador(self):
        r = json.loads(self.pedir("/api/simular", dict(lluvia_mm=60, duracion_h=18, q0=8, humedad_mm=60)))
        self.assertGreater(r["resumen"]["pico"], 8)
        self.assertEqual(len(r["m3"]["niveles"]), 3)
        self.assertGreater(r["inspector"]["n_reglas_activas"], 0)


if __name__ == "__main__":
    unittest.main()

"""
Genera las figuras del proyecto (memoria, guía y README) a partir del propio modelo: si cambia la calibración, se vuelven a generar.

    python diagramas/generar.py                    # SVG de todas en diagramas/salida/
    python diagramas/generar.py --png              # además PNG
    python diagramas/generar.py --readme           # las del README, en docs/figuras/ (solo PNG)

Los PNG necesitan Playwright: pip install playwright && playwright install chromium

El estilo común, con las referencias en que se apoya, está en diagramas/estilo.py.
"""
import argparse
import os
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(AQUI)
sys.path[:0] = [AQUI, RAIZ]

import esquema
import graficas


def figuras(c):
    """(nombre del fichero, lienzo, texto alternativo)."""
    esquema_alt = "Esquema del sistema, de la lluvia prevista a la probabilidad de crecida"
    conjuntos_alt = "Conjuntos difusos de las cuatro entradas y de la salida de M1"
    for tema in ("claro", "oscuro"):
        yield f"arquitectura-{tema}", esquema.arquitectura(c, tema), esquema_alt
        yield f"arquitectura-movil-{tema}", esquema.arquitectura_movil(c, tema), esquema_alt
        yield f"conjuntos-{tema}", graficas.conjuntos(c, tema), conjuntos_alt
        yield f"conjuntos-movil-{tema}", graficas.conjuntos(c, tema, movil=True), conjuntos_alt
        for sufijo, movil in (("", False), ("movil-", True)):
            yield f"compuerta-{sufijo}{tema}", graficas.compuerta(c, tema, movil), "Grado de cuenca recargada según la humedad y el caudal"
            yield f"m3-{sufijo}{tema}", graficas.m3(c, tema, movil), "Conjuntos de M3 y probabilidad de cruzar un nivel"
    if graficas.capturas():
        for tema in ("claro", "oscuro"):
            for sufijo, movil in (("", False), ("movil-", True)):
                yield f"pantallas-{sufijo}{tema}", graficas.pantallas(c, tema, movil), "Cuatro pestañas de la aplicación"
    yield "arquitectura-documento", esquema.arquitectura(c, "claro", titulo=False), esquema_alt
    yield "formas-documento", graficas.formas(c), "Función de pertenencia triangular y trapezoidal"
    yield "conjuntos-documento", graficas.conjuntos(c), conjuntos_alt
    yield "centroide-documento", graficas.centroide(c), "Dos reglas activadas, su unión y el centroide"
    yield "compuerta-documento", graficas.compuerta(c), "Grado de cuenca recargada según la humedad y el caudal"
    if os.path.exists(os.path.join(RAIZ, "resultados", "nieve", "resumen.json")):
        yield "nieve-documento", graficas.nieve_episodio(), "Lluvia, caudal y agua acumulada del episodio de febrero de 2024"
    if os.path.exists(os.path.join(RAIZ, "datos", "cuenca_incendios.json")):
        yield "mapa-documento", graficas.mapa(c), "Mapa de la cuenca con pluviómetros y áreas quemadas"


def main():
    ap = argparse.ArgumentParser(description="Genera las figuras del proyecto a partir del modelo")
    ap.add_argument("--salida", default=os.path.join(AQUI, "salida"))
    ap.add_argument("--png", action="store_true", help="rasterizar también (necesita Playwright)")
    ap.add_argument("--solo", help="solo las figuras cuyo nombre contenga este texto")
    ap.add_argument("--readme", action="store_true", help="las del README (claro, oscuro y móvil) como PNG en docs/figuras/")
    args = ap.parse_args()
    if args.readme:
        args.salida, args.png = os.path.join(RAIZ, "docs", "figuras"), True
    os.makedirs(args.salida, exist_ok=True)
    c = esquema.Contexto()
    rutas = []
    for nombre, lienzo, alternativo in figuras(c):
        if (args.solo and args.solo not in nombre) or (args.readme and nombre.endswith("documento")):
            continue
        ruta = os.path.join(args.salida, nombre + ".svg")
        with open(ruta, "w", encoding="utf-8") as f:
            f.write(lienzo.svg(alternativo))
        rutas.append(ruta)
    print(f"{len(rutas)} figuras en {args.salida}")
    if args.png:
        from rasterizar import rasterizar
        rasterizar(rutas)
        if args.readme:                      # en el README solo se usan los PNG
            for ruta in rutas:
                os.remove(ruta)


if __name__ == "__main__":
    main()

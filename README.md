# Control difuso del Río Lor

**¿Cuánto va a subir el río en los próximos días?** Predicción de caudales y seguimiento de crecidas del río Lor en Parada (Lugo) con lógica difusa y un modelo hidrológico, validado con diez años de datos horarios.

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB)
![Licencia MIT](https://img.shields.io/badge/licencia-MIT-2ea44f)
[![Pruebas](https://github.com/marcoogarc/control-difuso-rio-lor/actions/workflows/tests.yml/badge.svg)](https://github.com/marcoogarc/control-difuso-rio-lor/actions/workflows/tests.yml)

![Simulador: según aumenta la lluvia suben el caudal previsto y la probabilidad de cruzar cada nivel](docs/demo.gif)

> [!WARNING]
> Prototipo académico e independiente. **No es un sistema oficial de avisos** y no tiene relación ni respaldo de la Confederación Hidrográfica del Miño-Sil. Para decisiones reales, consulta los canales oficiales y Protección Civil.

<details>
<summary><b>English summary</b></summary>

Streamflow forecasting and flood monitoring for the Lor river (NW Spain). An 81-rule Mamdani fuzzy system estimates the runoff coefficient, a fuzzy moisture gate accounts for how recharged the catchment is, a three-zone hydrological model routes the water, the simulated flow is fed back into the rules every hour, and a second fuzzy module turns the forecast peak into a probability of crossing reference levels. Calibrated by differential evolution on 448 rainfall episodes (2016–2026). Out of sample (2023–2026): Nash–Sutcliffe efficiency 0.89, against 0.41 for persistence. The ablation study is reported as it came out: most of the gain comes from the hydrology and the moisture gate; with the feedback, the 81 rules tie a constant coefficient on 2023–2026 and beat it by a small margin (0.3 m³/s of RMSE) in cross-validation. Interface, code and documentation are in Spanish.

</details>

## En cifras

| Cifra | Qué es |
|:-:|---|
| **0,89** | Eficiencia de Nash-Sutcliffe fuera de muestra (2023-2026, 168 episodios de lluvia). Suponer que el río se queda como está da 0,41 |
| **8,8 m³/s** | Error cuadrático medio en esa misma prueba, frente a 20,1 |
| **1.023** | Días simulados con la lluvia que el modelo meteorológico había previsto de verdad, no con la que luego cayó |
| **81** | Reglas difusas que se pueden inspeccionar una a una en la propia aplicación |

## Pruébalo

```bash
git clone https://github.com/marcoogarc/control-difuso-rio-lor.git
cd control-difuso-rio-lor
python -m venv .venv               # en Linux y macOS puede llamarse python3
source .venv/bin/activate          # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Se abre en `http://127.0.0.1:8765`, solo accesible desde tu equipo. No necesita claves y sin conexión funciona con los datos archivados del repositorio. Para leer el río en vivo, instala además el navegador de Playwright (`python -m playwright install chromium`) y pulsa «Actualizar ahora»: véase [Datos en vivo](#datos-en-vivo). Probado con Python 3.12; las pruebas automáticas pasan en Linux, Windows y macOS. Opciones: `--puerto 9000` y `--no-abrir`.

## La aplicación

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/figuras/pantallas-movil-oscuro.png">
  <source media="(max-width: 600px)" srcset="docs/figuras/pantallas-movil-claro.png">
  <source media="(prefers-color-scheme: dark)" srcset="docs/figuras/pantallas-oscuro.png">
  <img src="docs/figuras/pantallas-claro.png" width="840" alt="Cuatro pestañas de la aplicación: Ahora, con el caudal observado y el previsto; Simulador de tormentas; El difuso por dentro, con pertenencias, reglas activadas y centroide; y Validación, con las tablas de resultados">
</picture>

A tamaño completo: [Ahora](docs/app_ahora.png) · [Simulador](docs/app_simulador.png) · [El difuso por dentro](docs/app_difuso.png) · [Validación](docs/app_validacion.png)

## Cómo funciona

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/figuras/arquitectura-movil-oscuro.png">
  <source media="(max-width: 600px)" srcset="docs/figuras/arquitectura-movil-claro.png">
  <source media="(prefers-color-scheme: dark)" srcset="docs/figuras/arquitectura-oscuro.png">
  <img src="docs/figuras/arquitectura-claro.png" width="840" alt="Esquema del sistema con un ejemplo calculado: de la lluvia prevista y los datos observados, el difuso M1 y la compuerta de humedad dan el coeficiente de escorrentía, el cálculo hidrológico da el caudal y el difuso M3 la probabilidad de cruzar cada nivel">
</picture>

### Dónde está la lógica difusa

**1. M1: ¿qué parte de la lluvia llega rápido al río?** Un sistema Mamdani (scikit-fuzzy) con cuatro entradas de tres conjuntos cada una, 81 reglas y salida por centroide.

| Entrada | Conjuntos |
|---|---|
| Intensidad de lluvia (mm/h) | débil · moderada · fuerte |
| Lluvia previa, con memoria de 72 h (mm) | seca · húmeda · saturada |
| Caudal (m³/s): el observado al empezar y después el simulado | bajo · medio · alto |
| Cambio del caudal en 24 h (%) | bajando · estable · subiendo |

*SI el caudal es **medio** Y la cuenca está **saturada** Y la lluvia es **fuerte** Y el río está **estable**, ENTONCES la escorrentía es **alta**.*

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/figuras/conjuntos-movil-oscuro.png">
  <source media="(max-width: 600px)" srcset="docs/figuras/conjuntos-movil-claro.png">
  <source media="(prefers-color-scheme: dark)" srcset="docs/figuras/conjuntos-oscuro.png">
  <img src="docs/figuras/conjuntos-claro.png" width="840" alt="Conjuntos difusos de las cuatro entradas de M1 y de su salida, el coeficiente de escorrentía">
</picture>

**Realimentación.** En cada hora M1 recibe como caudal y tendencia los que el propio modelo acaba de simular, así que las reglas ven crecer el río. Lo que se realimenta es qué reglas se activan, no el agua: el coeficiente no pasa de la salida máxima de M1 por la escala calibrada.

**2. Compuerta de humedad: ¿está la cuenca recargada?** Tras un verano seco, el suelo se queda casi toda el agua. La compuerta es un grado de pertenencia a «cuenca recargada» según la lluvia acumulada $W$ (memoria de 10 días), y exige más agua si el río va bajo:

```math
G = g_0 + (1-g_0)\cdot\mathrm{clip}\left(\frac{W-a}{\Delta},\;0,\;1\right) \qquad a = a_h + (a_s-a_h)\cdot\mu_{bajo}(Q_0)
```

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/figuras/compuerta-movil-oscuro.png">
  <source media="(max-width: 600px)" srcset="docs/figuras/compuerta-movil-claro.png">
  <source media="(prefers-color-scheme: dark)" srcset="docs/figuras/compuerta-oscuro.png">
  <img src="docs/figuras/compuerta-claro.png" width="840" alt="Grado de cuenca recargada según la humedad acumulada: empieza a subir a los 26 mm con el río no bajo y a los 50 mm con el río bajo">
</picture>

**3. M3: ¿va a cruzar el río un nivel de referencia?** El pico previsto tiene un error de ±30 %, así que «pico ≥ nivel» no es una frontera nítida. La razón $r$ = pico previsto / nivel pertenece en cierto grado a *lejos*, *cerca* o *superado*, y de ahí sale una probabilidad calibrada con previsiones pasadas (valores para las primeras 48 h):

```math
P(\text{cruzar}) = \frac{\sum_i \mu_i(r)\,c_i}{\sum_i \mu_i(r)} \qquad (c_{lejos};\,c_{cerca};\,c_{superado}) = (0{,}003;\;0{,}137;\;0{,}786)
```

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/figuras/m3-movil-oscuro.png">
  <source media="(max-width: 600px)" srcset="docs/figuras/m3-movil-claro.png">
  <source media="(prefers-color-scheme: dark)" srcset="docs/figuras/m3-oscuro.png">
  <img src="docs/figuras/m3-claro.png" width="840" alt="Conjuntos lejos, cerca y superado del cociente entre pico previsto y nivel, y la probabilidad de cruzar que resulta de ellos">
</picture>

Los niveles de 27, 42 y 96 m³/s son los percentiles 90, 95 y 99 del caudal horario de 2016-2026. **No son oficiales**: los umbrales de la CHMS (200, 280 y 480 m³/s) no se alcanzaron en esos diez años (máximo: 176 m³/s).

### La hidrología y el ajuste

- La cuenca (367 km²) se divide en tres zonas con un pluviómetro cada una; su agua tarda 6, 3 y 1 horas en llegar a Parada. El del tramo medio (Folgoso do Courel) solo existe desde junio de 2026: antes, su lluvia se toma como la media de los otros dos.
- Camino rápido: dos embalses lineales en serie. Camino lento: lo que se infiltra alimenta un embalse no lineal cuya ley de vaciado, $-dQ/dt = aQ^b$, se ajustó a 237 recesiones observadas.
- Ocho parámetros con significado físico se ajustan por evolución diferencial sobre 448 episodios de lluvia. No es aprendizaje automático: la estructura es fija y solo se optimizan esos números.

## Resultados

Ajuste con 2016-2022 y prueba con 2023-2026 (168 episodios):

| Modelo | NSE | RMSE (m³/s) | Pico en crecidas ≥ 60 m³/s (% del real) | Crecidas ≥ 95 m³/s detectadas |
|---|:-:|:-:|:-:|:-:|
| Persistencia (el río se queda como está) | 0,41 | 20,1 | 24 % | 3 de 14 |
| Calibración con datos diarios | 0,62 | 16,2 | 60 % | 4 de 14 |
| Coeficiente constante, sin compuerta | 0,84 | 10,6 | 63 % | 5 de 14 |
| Coeficiente constante + compuerta | 0,89 | 8,8 | 85 % | 9 de 14 |
| Difuso de 81 reglas + compuerta, entradas de caudal fijas | 0,88 | 9,2 | 81 % | 8 de 14 |
| **Difuso + compuerta + realimentación (el de la aplicación)** | **0,89** | **8,8** | **86 %** | **10 de 14** |

**Qué aportan las 81 reglas.** Con las entradas de caudal fijas no mejoraban a un coeficiente constante (+0,39 m³/s de RMSE, intervalo del 90 %: 0,09 a 0,66): M1 no se enteraba de que el río estaba creciendo. Con la realimentación empatan con él en 2023-2026 (−0,01; de −0,28 a +0,23) y lo mejoran en la validación cruzada con los 448 episodios (−0,28; de −0,45 a −0,14). Es una ventaja pequeña: el salto grande lo dan la hidrología y la compuerta de humedad.

Después de ese ajuste, el modelo de la aplicación se reajustó con los diez años. La validación cruzada por años alternos de la misma estructura da un NSE de 0,88 y un RMSE de 8,1 m³/s.

**Con lluvia prevista un día antes** (1.023 emisiones, 2024-2026), contando solo los días en que el río partía por debajo del nivel. ICON-EU se queda corto, sobre todo en la cabecera, y el modelo se calibró con la lluvia medida, así que la previsión de cada estación se multiplica por lo medido entre lo previsto (P018 1,32, M035 1,05, A031 1,13; en el backtest, cada año con los factores calculados sin él):

| Nivel | Cruces reales | Anticipados | Falsas alarmas | Sin corregir: anticipados y falsas alarmas |
|---|:-:|:-:|:-:|:-:|
| 27 m³/s | 49 | 34 | 20 | 29 y 12 |
| 42 m³/s | 26 | 18 | 7 | 16 y 3 |
| 96 m³/s | 19 | 12 | 2 | 8 y 0 |

Son cifras del modelo de la aplicación; con parámetros ajustados solo hasta 2022 se anticipan 65 de los 94 cruces, con 29 falsas alarmas. Corregir la previsión avisa más: acierta más cruces a costa de más falsas alarmas. En probabilidad, corregirla mejora la puntuación de Brier de M3 un 5 % a 1 día y un 2-3 % a 2 y 3 días (las tres diferencias, dentro del intervalo del 90 %; el factor se repite los tres años), y el M3 la reduce entre un 4 y un 11 % frente a un corte duro (a 3 días el intervalo del 90 % llega a incluir el cero).

Con la previsión sin corregir, la realimentación no mejoraba los avisos: a 2 y 3 días la puntuación de Brier era un 7 % peor que sin ella, porque la versión anterior daba picos más altos y compensaba sin querer que la previsión se queda corta. Con la previsión corregida esa diferencia desaparece (65 cruces anticipados frente a 64, con 29 falsas alarmas frente a 32, y diferencias de Brier dentro del intervalo).

## Límites

- El error del pico ronda el ±30 %: las crecidas grandes se quedan cortas y con la cuenca muy seca se pasa.
- Tres pluviómetros para 367 km² (uno de ellos, solo desde junio de 2026: antes de esa fecha hay dos reales y uno imputado), y la previsión de lluvia se queda de media un 19 % corta (un 24 % en la cabecera); la corrección por estación quita el sesgo medio, no el error de cada tormenta.
- La ventana útil de predicción es de 48 a 72 horas.
- No se ha detectado efecto de los incendios (factor ×1,05, intervalo del 90 %: 0,88 a 1,27) y la nieve no se puede separar sin temperatura: el agua que el modelo no reproduce en las crecidas de invierno no es lluvia que falte (en ningún episodio sale más agua de la medida), sino agua que la cuenca ya tenía y entrega tarde (deshielo, suelo o acuífero); véase `estudios/estudio_nieve_episodios.py`.
  ![Episodio de febrero de 2024: la lluvia cae primero y el río la entrega después](docs/figuras/nieve-episodio.png)
- La lectura en vivo depende de la maquetación del portal SAIH, que cambió dos veces en 2026 sin aviso; `fuentes.py` lo detecta y avisa en vez de leer datos equivocados.

## Datos en vivo

El portal SAIH de la CHMS no tiene API: publica el caudal de Parada y la lluvia de los tres pluviómetros en tablas HTML, un valor cada 15 minutos, de las últimas cuatro semanas. `fuentes.py` las lee con un Chromium real controlado por Playwright, porque el portal no responde a clientes sin navegador, y no falsea su identificación. La ventana se abre en una pantalla virtual si hay Xvfb (Linux) o, si no, minimizada. Solo lee al pulsar «Actualizar ahora» o al ejecutar `python fuentes.py`, espera 2 s entre páginas y añade lo leído a `datos/saih_lor.csv`, así que basta con una lectura cada pocas semanas para no perder datos.

```bash
pip install -r requirements.txt          # incluye playwright y lxml
python -m playwright install chromium    # el navegador, una sola vez
python fuentes.py                        # lee las 4 semanas y las añade a datos/saih_lor.csv
```

Si el portal cambia, la lectura falla con un mensaje y la aplicación sigue con lo archivado. Los datos en tiempo real son provisionales y pertenecen a la CHMS: sus condiciones están en [datos/FUENTES.md](datos/FUENTES.md). La previsión de lluvia (Open-Meteo, modelo ICON-EU) se descarga sin clave.

## Reproducir

```bash
python -m unittest discover -s tests -v                        # pruebas (unos 15 s)
python calibracion_horaria.py --lazo --retardos 6,3,1 --exponente-1   # reajusta el modelo (tarda); no toca parametros.json
python estudios/evaluar_modelo_en_produccion.py                # las tablas de resultados (unos 2 minutos)
python estudios/backtest_cadena_completa.py parametros.json --corregir --guardar resultados/horarios/backtest_BLC.csv   # backtest con lluvia prevista corregida
python estudios/m3_alerta_difusa.py                            # M3 frente al corte duro
python estudios/correccion_prevision.py                        # previsión cruda frente a corregida
python diagramas/generar.py --readme                           # redibuja las figuras (necesita Playwright)
```

La [lista de estudios](estudios/README.md) dice qué pregunta responde cada script.

## Estructura

| Dónde | Qué hay |
|---|---|
| `selectores.py` | El modelo: difuso M1, compuerta y embalses. Ejecutado, abre un menú en el terminal |
| `alerta.py` | Módulo difuso M3 |
| `calibracion_horaria.py` | Calibración y validación |
| `calibracion.py` | La calibración anterior, con datos diarios |
| `app.py`, `web/` | Aplicación local, con el servidor de la biblioteca estándar |
| `panel.py`, `informe.py`, `fuentes.py` | Registro de predicciones, informes y fuentes de datos |
| `estudios/` | Un script por pregunta |
| `diagramas/` | Las figuras de este documento, dibujadas a partir del propio modelo |
| `datos/` | Datos y [sus condiciones](datos/FUENTES.md) |
| `resultados/` | Parámetros de cada variante comparada |
| `tests/` | Pruebas rápidas del modelo, la lógica difusa y la aplicación |

## Licencia y datos

El código tiene licencia [MIT](LICENSE). Los datos conservan sus propias condiciones, descritas en [datos/FUENTES.md](datos/FUENTES.md). Origen de los datos hidrológicos: Confederación Hidrográfica del Miño-Sil. [Weather data by Open-Meteo.com](https://open-meteo.com/). Superficies quemadas: Copernicus EFFIS.

## Autor

**Marco García Fuster.** Proyecto de Razonamiento con Incertidumbre, Grado en Inteligencia Artificial (Universidade de Vigo), curso 2026/27.

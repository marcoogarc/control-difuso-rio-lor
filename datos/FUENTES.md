# Origen y condiciones de los datos

La licencia MIT del repositorio cubre **el código**. Los datos de esta carpeta pertenecen a sus fuentes y conservan sus propias condiciones. Si los reutilizas, mantén las citas.

## Confederación Hidrográfica del Miño-Sil (CHMS)

**Origen de los datos: Confederación Hidrográfica del Miño-Sil.**

| Fichero | Contenido | Periodo (último dato) |
|---|---|---|
| `Datos.xlsx` | Caudal medio diario y precipitación en la estación A031 (Parada) | 01/09/2016 – 01/10/2026 |
| `Datos_horarios.xlsx` | Caudal medio horario en A031 y precipitación en A031, M035 y P018 | 01/09/2016 – 01/10/2026 |
| `datos_horarios.csv` | Serie horaria preparada por `datos_horarios.py` a partir de la anterior, completada con lecturas del SAIH | 01/09/2016 – 27/11/2026 |
| `saih_lor.csv` | Lecturas en tiempo real del portal SAIH (caudal cada 15 min y lluvia horaria); `fuentes.py` le añade cada lectura nueva | 01/10/2026 – 09/12/2026 |

Las lecturas en tiempo real (a partir del 01/10/2026) deben tratarse como provisionales.

La [nota legal de la CHMS](https://www.chminosil.es/gl/nota-legal) permite reutilizar la información, con estas condiciones:

- citar a la CHMS como origen de los datos;
- no desnaturalizar el sentido de la información;
- mencionar la fecha de la última actualización cuando conste;
- no indicar ni sugerir que la CHMS participa, patrocina o apoya la reutilización.

Este proyecto es independiente y **no tiene relación con la CHMS ni cuenta con su respaldo**. La CHMS no responde del uso que se haga aquí de sus datos.

## Open-Meteo

| Fichero | Contenido |
|---|---|
| `prevision_historica_icon_eu.csv` | Lluvia prevista por el modelo ICON-EU en las tres estaciones, con distintos días de antelación (2023–2026) |
| `previsiones/*.csv` | Predicciones emitidas por este sistema con la lluvia prevista de cada momento (la columna `q` es salida del modelo, no un dato observado) |

[Weather data by Open-Meteo.com](https://open-meteo.com/), con licencia [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Copernicus EFFIS

| Fichero | Contenido |
|---|---|
| `incendios_lor.csv` | Superficie quemada dentro de la cuenca del Lor, incendio a incendio (2017–2025) |

Elaborado a partir de datos del [European Forest Fire Information System (EFFIS)](https://forest-fire.emergency.copernicus.eu/), Copernicus Emergency Management Service, con licencia [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Las superficies se han recortado a la cuenca.

# Estudios

Cada decisión del modelo tiene detrás un script. Se ejecutan desde la raíz del repositorio (`python estudios/<script>.py`) y ninguno modifica `parametros.json`.

## Con datos horarios (los que sostienen los resultados)

| Script | Pregunta que responde |
|---|---|
| `backtest_cadena_completa.py` | Con la lluvia que de verdad se había previsto, ¿cuántos cruces de nivel se anticipan? Pásale `parametros.json` para el modelo adoptado y `--corregir` para corregir la previsión como la aplicación |
| `m3_alerta_difusa.py` | ¿Mejora la probabilidad difusa a una regla de corte duro? |
| `correccion_prevision.py` | ICON-EU se queda corto: ¿mejoran los avisos si la lluvia prevista se corrige por estación? Compara `backtest_BL.csv` y `backtest_BLC.csv` |
| `evaluar_modelo_en_produccion.py` | ¿Cómo rinde el sistema en uso en la prueba y en la validación cruzada, y frente a cada variante más sencilla? |
| `realimentacion_con_prevision.py` | ¿Mejora la realimentación los avisos cuando la lluvia es la prevista? Su cabecera dice cómo generar los dos backtests que compara |
| `backtest_lluvia_prevista.py` | ¿Cuánto se equivoca la previsión de lluvia según la antelación? |
| `bootstrap_modelos_horarios.py` | ¿Son significativas las diferencias entre modelos? Recibe pares `nombre=parametros.json` |
| `comparar_modelos_horarios.py` | ¿En qué tipo de episodio gana cada modelo? |
| `diagnostico_residuos_a2.py` | ¿Queda en los datos algo que explique el error del pico? |
| `informacion_para_alerta.py` | ¿Ayuda a decidir el aviso saber algo más que el pico previsto? |
| `analisis_eventos_horarios.py` | Catálogo de episodios, efecto de los incendios y señales de nieve |
| `estudio_nieve_episodios.py` | ¿Falta agua en las crecidas de invierno o sale más tarde? Balance de los 448 episodios, curva de masa del 22-29 de febrero de 2024 y contraste por altitud |
| `verificar_calibracion_horaria.py` | ¿La simulación rápida de la calibración reproduce el modelo real? |
| `difuso_vectorizado.py` | El sistema difuso en numpy; ejecutado, lo compara con scikit-fuzzy (tarda varios minutos) |
| `descarga_previsiones_historicas.py` | Vuelve a descargar de Open-Meteo las previsiones pasadas |
| `prueba_estres.py` | Escenarios trampa para buscar comportamientos absurdos |

## De la etapa con datos diarios

Se conservan porque explican cómo se llegó a la estructura actual. Sus cifras no son comparables con las de arriba y los de optimización tardan bastante.

| Script | Pregunta que responde |
|---|---|
| `estudio_retardo_zonas.py` | ¿Cuánto tarda en llegar a Parada el agua de cada zona? |
| `estudio_humedad_incendios.py` | ¿Ayudan una compuerta de humedad y un factor por superficie quemada? |
| `estudio_compuerta_caudal.py` | ¿Debe depender del caudal el umbral de la compuerta? (después del anterior) |
| `estudio_compuerta_base.py` | ¿Mejor con el caudal de base de la última semana? |
| `estudio_profundidad_episodio.py` | ¿Influye la lluvia acumulada dentro del propio episodio? |

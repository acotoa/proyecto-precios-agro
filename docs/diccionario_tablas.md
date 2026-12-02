# Diccionario de tablas

Todas las tablas viven en el catálogo `precios_agro` (o el que se indique en el widget `catalogo`).

## Bronze

| Tabla | Grano | Columnas |
| --- | --- | --- |
| `bronze.precios_ferias_raw` | Producto × boletín, tal como viene en el CSV | producto_raw, unidad_raw, precio_raw (texto), ruta_archivo, num_boletin, fecha_boletin, fecha_ingesta |
| `bronze.pima_indice_estacional` | Producto PIMA × mes | producto_pima, categoria, mes (1-12), indice, fuente |

## Silver

| Tabla | Grano | Columnas |
| --- | --- | --- |
| `silver.precios_ferias` | Producto × semana (sábado), calendario completo | producto_id, semana, precio (₡), unidad_std, num_boletin, fuente_archivo, es_convertido, es_imputado, es_atipico |
| `silver.dim_producto` | Producto | producto_id, nombre, categoria, producto_pima, nombres_originales, unidad_std, fecha_inicio, fecha_fin, semanas_con_dato, semanas_imputadas, semanas_atipicas, factor_conversion, unidad_anterior, fecha_cambio |
| `silver.cambios_unidad` | Producto con cambio de unidad | producto_id, unidad_anterior, unidad_std, fecha_cambio, factor_conversion, mediana_antes, mediana_despues |
| `silver.calidad_cargas` | Ejecución del notebook 02 | fecha_ejecucion, filas_bronze, precios_nulos_bronze, filas_silver, productos, semanas, nulos_antes_imputar, nulos_despues, imputados, atipicos, convertidos_unidad, duplicados_producto_semana, productos_sin_homologar |

Reglas: precio «---» o vacío → nulo; huecos de hasta 3 semanas → interpolación lineal (`es_imputado`);
atípicos por filtro de Hampel (9 semanas, 4 MAD y 25 % de la mediana) → solo se marcan (`es_atipico`).

## Gold

| Tabla | Grano | Columnas principales |
| --- | --- | --- |
| `gold.precio_mensual` | Producto × mes (ene 2012 – may 2021) | precio_promedio, log_precio, semanas_validas, semanas_imputadas, mes_incompleto, meses_con_dato, max_hueco_meses, es_modelable |
| `gold.features_producto` | Producto modelable | precio_medio, cv, fuerza_estacional, fuerza_tendencia, amplitud_estacional, mes_pico, mes_valle, tendencia_anual_pct, acf_12, d_reg, d_est, p_adf, p_kpss, ie_01…ie_12 |
| `gold.indice_estacional` | Producto × mes | indice (1 = promedio del año) |
| `gold.comparacion_pima` | Producto | correlacion entre el índice de ferias y el del PIMA, mes_pico_ferias, mes_pico_pima |
| `gold.efecto_pandemia` | Producto | cambio_pct del precio mar 2020 – abr 2021 vs. mismo mes 2017-2020 |
| `gold.kmeans_seleccion_k` | k (2-8) | inercia, silueta, min_tamano |
| `gold.clusters_producto` | Producto | cluster_id, cluster_nombre, pca_1, pca_2 |
| `gold.clusters_resumen` | Grupo | centroides, n_productos, productos |
| `gold.pronosticos_test` | Producto × corte × modelo × mes de prueba | modelo (SARIMA, NAIVE_S), real, pred, li/ls 80 y 95, orden, aicc, lb_p12, lb_p24, d_reg, d_est |
| `gold.exogenas_mensuales` | Mes (2011-2022) | semana_santa, oni, oni_lag3, ipc, inflacion_ia |
| `gold.pronosticos_test_sarimax` | Igual que pronosticos_test | modelo = SARIMAX, exogenas, coeficientes (JSON) |
| `gold.metricas_modelo` | Producto × corte × modelo | mae, rmse, mape, mase, cobertura_95, n_test |
| `gold.modelo_elegido` | Producto | modelo, orden, exogenas, mase, mape, mase_sarima, mase_sarimax, mape_naive, mase_corte_a, confiable, run_id_mlflow |
| `gold.predicciones` | Producto × mes (may 2021 – abr 2022) | pred, li_80, ls_80, li_95, ls_95, modelo, orden, exogenas, fecha_entrenamiento, run_id_mlflow |
| `gold.resumen_modelos` | Corte × modelo | productos, mape_mediano, mase_mediano, cobertura_95_media |
| `gold.v_dashboard_serie` (vista) | Producto × mes | histórico y proyección en una sola serie (`tipo`) |
| `gold.v_dashboard_producto` (vista) | Producto | ficha para el dashboard: grupo, modelo, error, último precio, proyección del mes siguiente |

## Experimentos MLflow

`/Users/<usuario>/precios_agro_kmeans`, `_sarima`, `_sarimax` y `_predicciones` (una corrida por producto con
el modelo elegido, sus métricas y el pronóstico a 12 meses).

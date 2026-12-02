# Proyección de precios de productos agrícolas en ferias del agricultor

Proyecto final del curso **Tópicos Especiales en Analítica de Datos** (Cenfotec).

Pipeline en Databricks con arquitectura Medallion que toma los boletines semanales de precios sugeridos
del CNP (2012-2021), los limpia, agrupa los productos con K-Means, proyecta el precio de cada producto
a 12 meses con SARIMA y SARIMAX y publica los resultados en un dashboard de consulta por producto.
La metodología sigue CRISP-DM.

```text
data/raw_cnp (470 boletines) ─► Bronze ─► Silver ─► Gold ─► K-Means / SARIMA / SARIMAX ─► Predicciones ─► Dashboard
```

## Contenido del repositorio

| Carpeta | Qué contiene |
| --- | --- |
| `notebooks/` | Notebooks de Databricks (formato *source* `.py`), uno por paso |
| `src/precios/` | Código compartido en Python: limpieza, series, modelos, flujo por producto |
| `seeds/` | Catálogos (productos, unidades) y variables exógenas (ONI, IPC) |
| `data/` | Datos de entrada: boletines reconstruidos, calendario del PIMA, IPC del Banco Mundial |
| `dashboard/` | Definición del dashboard AI/BI (`.lvdash.json`) y consultas SQL |
| `scripts/` | Extracción y validación de los boletines originales, preparación del IPC, generador del dashboard |
| `tests/run_local.py` | Ejecuta los notebooks con Spark local, sin Databricks |
| `docs/` | Calidad de la extracción, diccionario de tablas y figuras del EDA |
| `databricks.yml` | Databricks Asset Bundle: Job del pipeline + dashboard |

## Notebooks

| Notebook | Capa | Salidas principales |
| --- | --- | --- |
| `00_setup` | — | Catálogo, esquemas `bronze`/`silver`/`gold`, volumen `bronze.landing`, copia de datos |
| `01_bronze_ingesta` | Bronze | `bronze.precios_ferias_raw`, `bronze.pima_indice_estacional` |
| `02_silver_limpieza` | Silver | `silver.precios_ferias`, `silver.dim_producto`, `silver.cambios_unidad`, `silver.calidad_cargas` |
| `03_gold_series` | Gold | `gold.precio_mensual`, `gold.features_producto`, `gold.indice_estacional` |
| `04_eda` | Gold | Figuras en `docs/figuras/`, `gold.comparacion_pima`, `gold.efecto_pandemia` (no está en el Job) |
| `05_kmeans` | Gold | `gold.clusters_producto`, `gold.clusters_resumen`, `gold.kmeans_seleccion_k` |
| `06_sarima` | Gold | `gold.pronosticos_test` (SARIMA e ingenuo estacional) |
| `07_sarimax` | Gold | `gold.exogenas_mensuales`, `gold.pronosticos_test_sarimax` |
| `08_evaluacion_prediccion` | Gold | `gold.metricas_modelo`, `gold.modelo_elegido`, `gold.predicciones`, vistas del dashboard |

Detalle de columnas en [`docs/diccionario_tablas.md`](docs/diccionario_tablas.md).

## Cómo correrlo en Databricks

Requisitos: cuenta de Databricks (Free Edition sirve) y el repositorio subido a GitHub.

### Opción A — Carpeta Git y notebooks a mano (la más simple)

1. Subir este repositorio a GitHub.
2. En Databricks: **Workspace → Create → Git folder** y pegar la URL del repositorio.
3. Abrir `notebooks/00_setup` y correrlo. Crea el catálogo `precios_agro`, los esquemas, el volumen y copia
   los datos de `data/` al volumen. Si la cuenta no permite crear catálogos, cambiar el widget
   `catalogo` a `workspace` (y usar ese mismo valor en todos los notebooks).
4. Correr en orden `01` → `02` → `03` → `04` (opcional) → `05` → `06` → `07` → `08`.
   El paso `06` es el más pesado (unos 2 900 ajustes de modelos). Si la cuota diaria de Free Edition no alcanza,
   poner el widget `max_pq` en `1`.
5. Dashboard: **Dashboards → Create → Import dashboard from file** y elegir
   `dashboard/proyeccion_precios.lvdash.json`. Si se usó otro catálogo, regenerarlo antes con
   `python scripts/generar_dashboard.py <catalogo>`.
6. Job: **Jobs & Pipelines → Create job**, una tarea por notebook en el orden del punto 4 (sin `04_eda`),
   con el parámetro de Job `catalogo`. O usar la opción B.

### Opción B — Databricks Asset Bundle (Job y dashboard en un paso)

Con la [CLI de Databricks](https://docs.databricks.com/aws/en/dev-tools/cli/install) configurada (`databricks auth login`):

```bash
databricks bundle validate
databricks bundle deploy          # crea el Job precios_agro_pipeline y el dashboard
databricks bundle run precios_agro_pipeline
```

El bundle busca el SQL warehouse llamado *Serverless Starter Warehouse* (el que trae Free Edition).
Si el tuyo tiene otro nombre, cambiarlo en `databricks.yml`.

## Cómo probarlo sin Databricks

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-local.txt
python tests/run_local.py --landing /tmp/landing --salida /tmp/trabajo 00 01 02 03 04 05 06 07 08
```

Usa Spark 4 local (Java 17 o 21) y guarda las tablas en Parquet. Para probar rápido el modelado con pocos
productos: `--widget productos=tomate,mora 06`.

## Datos

* **Boletines del CNP** (`data/raw_cnp/`, 470 archivos, ene 2012 – may 2021). Se reconstruyeron desde los
  Excel y PDF originales porque los CSV anteriores omitían productos (piña grande 2017-2018, papa blanca y
  amarilla 2019-2021, aguacate criollo 2020) y truncaban decimales. Ver
  [`docs/calidad_extraccion.md`](docs/calidad_extraccion.md).
* **Calendario de estacionalidad 2026 del PIMA-CENADA** (`data/pima/`): índice estacional mensual de 78 productos.
* **ONI** (`seeds/oni_noaa.csv`): Índice Oceánico de El Niño, NOAA CPC, versión 6.
* **IPC** (`data/ipc_banco_mundial/`, `seeds/ipc_mensual.csv`): indicador FP.CPI.TOTL del Banco Mundial
  (anual, 2010 = 100), recortado a Costa Rica e interpolado a mensual con `scripts/preparar_ipc.py`.

## Decisiones de modelado

* Serie **mensual** (promedio de las semanas del mes, mínimo 2 semanas con dato), en logaritmo, periodo 12.
* Productos modelables: ≥ 96 de 113 meses con dato, datos en los últimos 6 meses y huecos de máximo 3 meses.
* Validación con dos cortes de 12 meses: **A** may 2019 – abr 2020 (prepandemia) y **B** may 2020 – abr 2021.
* SARIMA: `d` con ADF + KPSS, `D` por fuerza estacional (≥ 0,64), rejilla p, q ∈ {0,1,2}, P, Q ∈ {0,1}, criterio AICc.
* SARIMAX: mismo orden que SARIMA + exógenas con eliminación hacia atrás (p > 0,10). Las exógenas futuras
  se fijan con lo que se sabría al momento de pronosticar (sin mirar el futuro).
* Selección: menor MASE en el corte B; SARIMAX solo si mejora a SARIMA en 5 % o más; `confiable = MASE < 1`.
* K-Means sobre volatilidad, fuerza y amplitud estacional y tendencia; k ≥ 3 con mayor silueta.

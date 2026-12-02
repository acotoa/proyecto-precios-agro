# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Capa Silver
# MAGIC
# MAGIC Una fila por **producto y semana**, con nombre y unidad homologados y precio numérico validado.
# MAGIC
# MAGIC | Tabla | Contenido |
# MAGIC | --- | --- |
# MAGIC | `silver.dim_producto` | Catálogo de productos: categoría, unidad, factor de conversión, cobertura |
# MAGIC | `silver.precios_ferias` | Producto × semana (sábado) con `es_imputado` y `es_atipico` |
# MAGIC | `silver.cambios_unidad` | Productos cuya unidad cambió y el factor usado para convertirlos |
# MAGIC | `silver.calidad_cargas` | Métricas de calidad de cada ejecución (se agrega una fila por corrida) |

# COMMAND ----------

import os, sys
sys.path.insert(0, os.path.abspath("../src"))
from precios.entorno import parametros, registrar_para_workers, pandas_a_spark
from precios.limpieza import completar_producto_semanal, factor_cambio_unidad
import pandas as pd
from pyspark.sql import functions as F, Window

P = parametros(dbutils, spark)
registrar_para_workers()
T_RAW = P.t("bronze", "precios_ferias_raw")
SEEDS = os.path.abspath("../seeds")

# COMMAND ----------

# MAGIC %md ## 1. Catálogos (archivos semilla del repositorio)

# COMMAND ----------

homolog = spark.createDataFrame(pd.read_csv(os.path.join(SEEDS, "homologacion_productos.csv"), dtype=str).fillna(""))
unidades = spark.createDataFrame(pd.read_csv(os.path.join(SEEDS, "catalogo_unidades.csv"), dtype=str))
display(homolog.limit(5))

# COMMAND ----------

# MAGIC %md ## 2. Limpieza de texto, homologación y precio numérico

# COMMAND ----------

limpiar = lambda c: F.regexp_replace(F.upper(F.trim(F.col(c))), r"\s+", "")

b = (spark.table(T_RAW)
     .withColumn("producto_raw", limpiar("producto_raw"))
     .withColumn("unidad_raw", limpiar("unidad_raw"))
     .withColumn("precio_txt", F.regexp_replace(F.trim("precio_raw"), ",", ".")))

s = (b.join(homolog.select("producto_raw", "producto_id"), "producto_raw", "left")
      .join(unidades, "unidad_raw", "left"))

# Productos o unidades sin homologar: detienen el proceso
sin_producto = s.filter(F.col("producto_id").isNull()).select("producto_raw").distinct()
sin_unidad = s.filter(F.col("unidad_std").isNull() & (F.col("unidad_raw") != "")).select("unidad_raw").distinct()
n_sin_prod, n_sin_un = sin_producto.count(), sin_unidad.count()
if n_sin_prod or n_sin_un:
    display(sin_producto); display(sin_unidad)
    raise ValueError(f"Hay {n_sin_prod} productos y {n_sin_un} unidades sin homologar: agregarlos a seeds/")

s = s.withColumn(
    "precio",
    F.when(F.col("precio_txt").rlike(r"^\d+(\.\d+)?$"), F.col("precio_txt").cast("double")))
s = s.withColumn("precio", F.when(F.col("precio") > 0, F.col("precio")))

# Unidad vacía: se toma la del mismo producto en la semana anterior
w = Window.partitionBy("producto_id").orderBy("fecha_boletin").rowsBetween(Window.unboundedPreceding, -1)
s = s.withColumn("unidad_std", F.coalesce("unidad_std", F.last("unidad_std", ignorenulls=True).over(w)))

# Cada boletín se asigna a su sábado (algunos empiezan viernes o domingo)
s = s.withColumn("semana", F.date_add(F.date_trunc("week", "fecha_boletin").cast("date"), 5))

# Duplicados producto-semana (no deberían existir): se conserva la mediana
semanal = (s.groupBy("producto_id", "semana")
             .agg(F.percentile_approx("precio", 0.5).alias("precio"),
                  F.first("unidad_std", ignorenulls=True).alias("unidad_std"),
                  F.first("num_boletin").alias("num_boletin"),
                  F.first("ruta_archivo").alias("fuente_archivo"),
                  F.count("*").alias("n_registros")))
duplicados = semanal.filter("n_registros > 1").count()
print("Producto-semana duplicados:", duplicados)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Cambios reales de unidad
# MAGIC Fresa (canasta → kilo) y apio (kilo → mata) cambiaron de unidad. El tramo viejo se expresa en la unidad nueva
# MAGIC con factor = mediana de 8 semanas después del cambio / mediana de 8 semanas antes.

# COMMAND ----------

pdf_sem = semanal.select("producto_id", "semana", "precio", "unidad_std").toPandas()
cambios = []
for prod, g in pdf_sem.groupby("producto_id"):
    r = factor_cambio_unidad(g)
    if r:
        cambios.append({"producto_id": prod, **r})
cambios = pd.DataFrame(cambios)
print(cambios.to_string() if len(cambios) else "Sin cambios de unidad")

if len(cambios):
    cdf = pandas_a_spark(spark, cambios)
    cdf.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(P.t("silver", "cambios_unidad"))
    semanal = (semanal.join(cdf.select("producto_id", "fecha_cambio", "factor_conversion",
                                       F.col("unidad_std").alias("unidad_final")), "producto_id", "left")
               .withColumn("convertir", F.col("fecha_cambio").isNotNull() & (F.col("semana") < F.col("fecha_cambio")))
               .withColumn("precio", F.when(F.col("convertir"), F.round(F.col("precio") * F.col("factor_conversion"), 2))
                                      .otherwise(F.col("precio")))
               .withColumn("unidad_std", F.coalesce("unidad_final", "unidad_std"))
               .withColumn("es_convertido", F.col("convertir"))
               .drop("fecha_cambio", "factor_conversion", "unidad_final", "convertir"))
else:
    semanal = semanal.withColumn("es_convertido", F.lit(False))

# COMMAND ----------

# MAGIC %md ## 4. Calendario semanal completo, faltantes y atípicos

# COMMAND ----------

rango = semanal.agg(F.min("semana").alias("ini"), F.max("semana").alias("fin")).first()
calendario = spark.sql(
    f"SELECT explode(sequence(DATE'{rango.ini}', DATE'{rango.fin}', INTERVAL 7 DAYS)) AS semana")
productos = semanal.select("producto_id").distinct()

completo = (productos.crossJoin(calendario)
            .join(semanal, ["producto_id", "semana"], "left")
            .withColumn("es_convertido", F.coalesce("es_convertido", F.lit(False))))

MAX_HUECO = P.max_hueco_semanas
esquema_salida = ("producto_id string, semana date, precio double, unidad_std string, num_boletin int, "
                  "fuente_archivo string, es_convertido boolean, es_imputado boolean, es_atipico boolean")

def procesar(pdf):
    pdf = completar_producto_semanal(pdf, MAX_HUECO)
    pdf["unidad_std"] = pdf["unidad_std"].ffill().bfill()
    return pdf[["producto_id", "semana", "precio", "unidad_std", "num_boletin", "fuente_archivo",
                "es_convertido", "es_imputado", "es_atipico"]]

silver = (completo.select("producto_id", "semana", "precio", "unidad_std", "num_boletin", "fuente_archivo", "es_convertido")
          .groupBy("producto_id").applyInPandas(procesar, schema=esquema_salida))

T_SILVER = P.t("silver", "precios_ferias")
silver.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(T_SILVER)

# COMMAND ----------

# MAGIC %md ## 5. Dimensión de producto

# COMMAND ----------

hom = pd.read_csv(os.path.join(SEEDS, "homologacion_productos.csv"), dtype=str).fillna("")
dim_base = (hom.groupby("producto_id")
               .agg(nombre=("nombre", "first"), categoria=("categoria", "first"),
                    producto_pima=("producto_pima", "first"),
                    nombres_originales=("producto_raw", lambda x: ";".join(sorted(x)))).reset_index())
cobertura = (spark.table(T_SILVER).groupBy("producto_id").agg(
    F.first("unidad_std").alias("unidad_std"),
    F.min(F.when(F.col("num_boletin").isNotNull(), F.col("semana"))).alias("fecha_inicio"),
    F.max(F.when(F.col("num_boletin").isNotNull(), F.col("semana"))).alias("fecha_fin"),
    F.sum(F.col("precio").isNotNull().cast("int")).alias("semanas_con_dato"),
    F.sum(F.col("es_imputado").cast("int")).alias("semanas_imputadas"),
    F.sum(F.col("es_atipico").cast("int")).alias("semanas_atipicas"))).toPandas()
dim = dim_base.merge(cobertura, on="producto_id", how="inner")
if len(cambios):
    dim = dim.merge(cambios[["producto_id", "factor_conversion", "unidad_anterior", "fecha_cambio"]], on="producto_id", how="left")
else:
    dim["factor_conversion"], dim["unidad_anterior"], dim["fecha_cambio"] = None, None, None
pandas_a_spark(spark, dim).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(P.t("silver", "dim_producto"))
display(spark.table(P.t("silver", "dim_producto")).orderBy("producto_id"))

# COMMAND ----------

# MAGIC %md ## 6. Métricas de calidad y validaciones

# COMMAND ----------

sv = spark.table(T_SILVER)
calidad = {
    "fecha_ejecucion": pd.Timestamp.now(tz="UTC").tz_localize(None),
    "filas_bronze": spark.table(T_RAW).count(),
    "precios_nulos_bronze": s.filter(F.col("precio").isNull()).count(),
    "filas_silver": sv.count(),
    "productos": sv.select("producto_id").distinct().count(),
    "semanas": sv.select("semana").distinct().count(),
    "nulos_antes_imputar": sv.filter("precio IS NULL OR es_imputado").count(),
    "nulos_despues": sv.filter("precio IS NULL").count(),
    "imputados": sv.filter("es_imputado").count(),
    "atipicos": sv.filter("es_atipico").count(),
    "convertidos_unidad": sv.filter("es_convertido").count(),
    "duplicados_producto_semana": duplicados,
    "productos_sin_homologar": n_sin_prod,
}
pandas_a_spark(spark, pd.DataFrame([calidad])).write.mode("append").saveAsTable(P.t("silver", "calidad_cargas"))
print(calidad)

assert sv.groupBy("producto_id", "semana").count().filter("count > 1").count() == 0, "producto-semana repetido"
assert sv.groupBy("producto_id").agg(F.countDistinct("unidad_std").alias("u")).filter("u > 1").count() == 0, "más de una unidad"

# COMMAND ----------

# Atípicos marcados (revisar contra el boletín original; no se borran)
display(sv.filter("es_atipico").orderBy("producto_id", "semana"))

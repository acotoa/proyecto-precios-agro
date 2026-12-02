# Databricks notebook source
# MAGIC %md
# MAGIC # 03 · Capa Gold: series mensuales y variables por producto
# MAGIC
# MAGIC | Tabla | Contenido |
# MAGIC | --- | --- |
# MAGIC | `gold.precio_mensual` | Producto × mes (ene 2012 – may 2021), precio promedio, log, cobertura y `es_modelable` |
# MAGIC | `gold.features_producto` | Una fila por producto modelable: variables para K-Means y diagnóstico de la serie |
# MAGIC | `gold.indice_estacional` | Índice estacional (STL) por producto y mes, para el dashboard |
# MAGIC
# MAGIC **Elegibilidad para modelar:** al menos 96 de 113 meses con dato, datos en los últimos 6 meses
# MAGIC y ningún hueco de más de 3 meses seguidos.

# COMMAND ----------

# MAGIC %pip install -q statsmodels==0.14.4

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import os, sys
sys.path.insert(0, os.path.abspath("../src"))
from precios.entorno import parametros, registrar_para_workers, pandas_a_spark
from precios.series import variables_producto
import numpy as np
import pandas as pd
from pyspark.sql import functions as F

P = parametros(dbutils, spark)
registrar_para_workers()
T_SILVER = P.t("silver", "precios_ferias")
T_MENSUAL = P.t("gold", "precio_mensual")

# COMMAND ----------

# MAGIC %md ## 1. Serie mensual

# COMMAND ----------

sv = spark.table(T_SILVER).withColumn("mes", F.trunc("semana", "month"))
mensual = (sv.groupBy("producto_id", "mes")
             .agg(F.avg("precio").alias("precio_promedio_bruto"),
                  F.count("precio").alias("semanas_validas"),
                  F.sum(F.col("es_imputado").cast("int")).alias("semanas_imputadas"),
                  F.count("*").alias("semanas_calendario")))

# Calendario mensual completo por producto
meses = spark.sql("""SELECT explode(sequence(DATE'2012-01-01', DATE'2021-05-01', INTERVAL 1 MONTH)) AS mes""")
mensual = (spark.table(T_SILVER).select("producto_id").distinct().crossJoin(meses)
           .join(mensual, ["producto_id", "mes"], "left")
           .withColumn("semanas_validas", F.coalesce("semanas_validas", F.lit(0)))
           .withColumn("precio_promedio",
                       F.when(F.col("semanas_validas") >= 2, F.round("precio_promedio_bruto", 2)))
           .withColumn("log_precio", F.log("precio_promedio"))
           .withColumn("mes_incompleto", F.col("mes") == F.lit("2021-05-01").cast("date"))
           .drop("precio_promedio_bruto"))

# COMMAND ----------

# Elegibilidad por producto (en pandas: 49 productos x 113 meses)
pdf = mensual.select("producto_id", "mes", "precio_promedio").toPandas()
pdf["mes"] = pd.to_datetime(pdf["mes"])

def elegibilidad(g):
    g = g.sort_values("mes")
    con_dato = g["precio_promedio"].notna()
    grupo = (con_dato != con_dato.shift()).cumsum()
    huecos = (~con_dato).groupby(grupo).sum()
    internos = g[con_dato]
    if len(internos):
        dentro = g[(g.mes >= internos.mes.min()) & (g.mes <= internos.mes.max())]
        cd = dentro["precio_promedio"].notna()
        max_hueco = int((~cd).groupby((cd != cd.shift()).cumsum()).sum().max())
    else:
        max_hueco = 999
    ultimos6 = g[g.mes >= g.mes.max() - pd.DateOffset(months=5)]["precio_promedio"].notna().sum()
    return pd.Series({
        "meses_con_dato": int(con_dato.sum()),
        "max_hueco_meses": max_hueco,
        "meses_con_dato_ult6": int(ultimos6),
        "es_modelable": bool(con_dato.sum() >= 96 and ultimos6 > 0 and max_hueco <= 3),
    })

eleg = pdf.groupby("producto_id").apply(elegibilidad).reset_index()
print(eleg.es_modelable.sum(), "productos modelables de", len(eleg))
display(eleg[~eleg.es_modelable])

mensual = mensual.join(spark.createDataFrame(eleg), "producto_id", "left")
mensual.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(T_MENSUAL)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Variables por producto (STL, estacionalidad, tendencia)
# MAGIC Se calculan con la serie de enero 2012 a abril 2021 (mayo 2021 está incompleto).

# COMMAND ----------

cols = ["producto_id", "fuerza_estacional", "fuerza_tendencia", "amplitud_estacional", "mes_pico", "mes_valle",
        "mes_pico_sin", "mes_pico_cos", "tendencia_anual_pct", "acf_12", "precio_medio", "precio_medio_log", "cv",
        "d_reg", "d_est", "p_adf", "p_kpss", "p_adf_d1", "p_kpss_d1"] + [f"ie_{m:02d}" for m in range(1, 13)]
esquema = ", ".join(f"{c} {'string' if c == 'producto_id' else ('int' if c in ('mes_pico', 'mes_valle', 'd_reg', 'd_est') else 'double')}" for c in cols)

def calcular(g: pd.DataFrame) -> pd.DataFrame:
    return variables_producto(g)[cols]

features = (spark.table(T_MENSUAL)
            .filter(F.col("es_modelable") & (F.col("mes") <= F.lit(P.fin_datos_modelo).cast("date")))
            .select("producto_id", "mes", "log_precio")
            .groupBy("producto_id").applyInPandas(calcular, schema=esquema))
features.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(P.t("gold", "features_producto"))

# Índice estacional en formato largo (para el dashboard)
ie = spark.table(P.t("gold", "features_producto"))
largo = ie.select("producto_id", F.explode(F.array(*[
    F.struct(F.lit(m).alias("mes"), F.col(f"ie_{m:02d}").alias("indice")) for m in range(1, 13)])).alias("x")
).select("producto_id", "x.mes", F.round("x.indice", 4).alias("indice"))
largo.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(P.t("gold", "indice_estacional"))

display(spark.table(P.t("gold", "features_producto"))
        .select("producto_id", "precio_medio", "cv", "fuerza_estacional", "mes_pico", "tendencia_anual_pct", "d_reg", "d_est")
        .orderBy(F.desc("fuerza_estacional")))

# COMMAND ----------

# Validaciones
m = spark.table(T_MENSUAL)
assert m.groupBy("producto_id", "mes").count().filter("count > 1").count() == 0
assert m.groupBy("producto_id").count().filter("count != 113").count() == 0, "cada producto debe tener 113 meses"
f = spark.table(P.t("gold", "features_producto")).toPandas()
assert f.drop(columns=["p_adf_d1", "p_kpss_d1"]).notna().all().all(), "features con nulos"
print("OK:", len(f), "productos con variables")

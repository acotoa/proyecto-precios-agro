# Databricks notebook source
# MAGIC %md
# MAGIC # 06 · SARIMA por producto
# MAGIC
# MAGIC * Serie: logaritmo del precio promedio mensual, periodo estacional 12.
# MAGIC * Dos cortes de validación con 12 meses de prueba cada uno:
# MAGIC   * **A (prepandemia):** entrena ene 2012 – abr 2019, prueba may 2019 – abr 2020
# MAGIC   * **B (principal):** entrena ene 2012 – abr 2020, prueba may 2020 – abr 2021
# MAGIC * `d` y `D` se eligen solo con el entrenamiento (ADF + KPSS y fuerza estacional de STL).
# MAGIC * Rejilla p, q ∈ {0, 1, 2} y P, Q ∈ {0, 1} (36 modelos); gana el menor AICc entre los que convergen.
# MAGIC * Se calcula también el **ingenuo estacional** (precio del mismo mes del año anterior) como referencia.
# MAGIC
# MAGIC Cada producto y corte se entrena en paralelo con `applyInPandas`.
# MAGIC Salida: `gold.pronosticos_test` (filas SARIMA y NAIVE_S).

# COMMAND ----------

# MAGIC %pip install -q statsmodels==0.14.4

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import os, sys, time
sys.path.insert(0, os.path.abspath("../src"))
from precios.entorno import parametros, registrar_para_workers
from precios.flujo import ESQUEMA, sarima_producto_corte
import mlflow
import pandas as pd
from pyspark.sql import functions as F

P = parametros(dbutils, spark)
registrar_para_workers()
dbutils.widgets.text("max_pq", "2")          # bajar a 1 si la cuota diaria de cómputo no alcanza
dbutils.widgets.text("productos", "")        # vacío = todos; o lista separada por comas para probar
MAX_PQ = int(dbutils.widgets.get("max_pq"))
FILTRO = [p.strip() for p in dbutils.widgets.get("productos").split(",") if p.strip()]

# COMMAND ----------

base = (spark.table(P.t("gold", "precio_mensual"))
        .filter(F.col("es_modelable") & (F.col("mes") <= F.lit(P.fin_datos_modelo).cast("date")))
        .select("producto_id", "mes", "log_precio", "precio_promedio"))
if FILTRO:
    base = base.filter(F.col("producto_id").isin(FILTRO))
cortes = spark.createDataFrame([("A", P.inicio_test_a), ("B", P.inicio_test_b)], "corte string, inicio_test string")
datos = base.crossJoin(cortes)
N_PRODUCTOS = base.select("producto_id").distinct().count()
# Un grupo (producto, corte) por partición: con un número explícito Spark no fusiona particiones (AQE)
# y cada modelo se entrena en paralelo.
N_GRUPOS = N_PRODUCTOS * 2
print(N_PRODUCTOS, "productos x 2 cortes")

# COMMAND ----------

t0 = time.time()
resultado = (datos.repartition(N_GRUPOS, "producto_id", "corte")
             .groupBy("producto_id", "corte")
             .applyInPandas(lambda pdf: sarima_producto_corte(pdf, MAX_PQ), schema=ESQUEMA))

T_TEST = P.t("gold", "pronosticos_test")
(resultado.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(T_TEST))
duracion = time.time() - t0
print(f"Entrenamiento SARIMA: {duracion / 60:.1f} min")

# COMMAND ----------

pt = spark.table(T_TEST).filter("modelo = 'SARIMA'").toPandas()
meta = pt.drop_duplicates(["producto_id", "corte"])[["producto_id", "corte", "orden", "aicc", "lb_p12", "lb_p24", "d_reg", "d_est"]]
display(meta.sort_values(["corte", "producto_id"]))
print("Modelos con residuos sin autocorrelación (Ljung-Box p>0.05 en rezago 12):",
      f"{(meta.lb_p12 > 0.05).mean():.0%}")

mlflow.set_experiment(f"{P.ruta_experimentos}_sarima")
with mlflow.start_run(run_name="sarima_rejilla"):
    mlflow.log_params({"max_pq": MAX_PQ, "max_PQ": 1, "s": 12, "criterio": "AICc",
                       "inicio_test_a": P.inicio_test_a, "inicio_test_b": P.inicio_test_b})
    mlflow.log_metrics({"productos": meta.producto_id.nunique(), "minutos": duracion / 60,
                        "pct_ljungbox_ok": float((meta.lb_p12 > 0.05).mean())})
    mlflow.log_text(meta.to_csv(index=False), "ordenes_sarima.csv")

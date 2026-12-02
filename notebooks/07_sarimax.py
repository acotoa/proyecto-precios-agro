# Databricks notebook source
# MAGIC %md
# MAGIC # 07 · SARIMAX con variables exógenas
# MAGIC
# MAGIC Usa el **mismo orden** que ganó en SARIMA para cada producto y corte, y agrega variables externas.
# MAGIC Así la comparación mide solo el aporte de esas variables.
# MAGIC
# MAGIC | Variable | Fuente | Valor en meses a pronosticar |
# MAGIC | --- | --- | --- |
# MAGIC | `semana_santa` | Calculada (fracción de los 7 días de Semana Santa en el mes) | Conocido (calendario) |
# MAGIC | `oni_lag3` | Índice Oceánico de El Niño, NOAA CPC (v6), rezagado 3 meses | Real si ya se conocía; si no, último valor conocido |
# MAGIC | `inflacion_ia` | Variación interanual del IPC de Costa Rica (Banco Mundial, FP.CPI.TOTL, anual interpolado a mensual) | Último valor conocido |
# MAGIC
# MAGIC Selección: eliminación hacia atrás de variables con p-valor > 0,10. Si no queda ninguna, el producto
# MAGIC no tiene SARIMAX en ese corte y se queda con SARIMA.
# MAGIC
# MAGIC Salidas: `gold.exogenas_mensuales`, `gold.pronosticos_test_sarimax`.

# COMMAND ----------

# MAGIC %pip install -q statsmodels==0.14.4

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import os, sys, time
sys.path.insert(0, os.path.abspath("../src"))
from precios.entorno import parametros, registrar_para_workers, pandas_a_spark
from precios.flujo import ESQUEMA, sarimax_producto_corte, tabla_exogenas
import mlflow
import pandas as pd
from pyspark.sql import functions as F

P = parametros(dbutils, spark)
registrar_para_workers()
SEEDS = os.path.abspath("../seeds")

# COMMAND ----------

# MAGIC %md ## 1. Tabla de variables exógenas

# COMMAND ----------

oni = pd.read_csv(os.path.join(SEEDS, "oni_noaa.csv"))
ipc = pd.read_csv(os.path.join(SEEDS, "ipc_mensual.csv"))  # ver scripts/preparar_ipc.py
ex = tabla_exogenas(oni, ipc)
print("IPC disponible:", ex.inflacion_ia.notna().any())
pandas_a_spark(spark, ex).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(P.t("gold", "exogenas_mensuales"))
display(ex[(ex.mes >= "2019-01-01") & (ex.mes <= "2019-06-01")])

# COMMAND ----------

# MAGIC %md ## 2. Ajuste por producto y corte

# COMMAND ----------

T_TEST = P.t("gold", "pronosticos_test")
ordenes = {(r.producto_id, r.corte): r.orden for r in
           spark.table(T_TEST).filter("modelo = 'SARIMA'").select("producto_id", "corte", "orden").distinct().collect()}

base = (spark.table(P.t("gold", "precio_mensual"))
        .filter(F.col("es_modelable") & (F.col("mes") <= F.lit(P.fin_datos_modelo).cast("date")))
        .select("producto_id", "mes", "log_precio", "precio_promedio"))
cortes = spark.createDataFrame([("A", P.inicio_test_a), ("B", P.inicio_test_b)], "corte string, inicio_test string")

N_GRUPOS = base.select("producto_id").distinct().count() * 2
t0 = time.time()
sarimax = (base.crossJoin(cortes).repartition(N_GRUPOS, "producto_id", "corte")
           .groupBy("producto_id", "corte")
           .applyInPandas(lambda pdf: sarimax_producto_corte(pdf, ex, ordenes), schema=ESQUEMA))
sarimax_pdf = sarimax.toPandas()
duracion = time.time() - t0
print(f"SARIMAX: {duracion / 60:.1f} min; {sarimax_pdf.groupby(['producto_id', 'corte']).ngroups} producto-corte con exógenas")

# Las filas SARIMAX van en su propia tabla; el notebook 08 las une con las de SARIMA y NAIVE_S
(spark.createDataFrame(sarimax_pdf, schema=ESQUEMA).write.mode("overwrite").option("overwriteSchema", "true")
 .saveAsTable(P.t("gold", "pronosticos_test_sarimax")))

# COMMAND ----------

# MAGIC %md ## 3. Qué variables quedaron y con qué signo

# COMMAND ----------

meta = sarimax_pdf.drop_duplicates(["producto_id", "corte"])[["producto_id", "corte", "exogenas", "coeficientes", "aicc"]]
display(meta.sort_values(["corte", "producto_id"]))
uso = (meta[meta.corte == "B"].exogenas.str.split(",").explode().value_counts()
       if len(meta) else pd.Series(dtype=int))
print("Veces que cada variable quedó en el modelo (corte B):", uso.to_dict())

mlflow.set_experiment(f"{P.ruta_experimentos}_sarimax")
with mlflow.start_run(run_name="sarimax_exogenas"):
    mlflow.log_params({"exogenas_candidatas": "semana_santa,oni_lag3,inflacion_ia", "p_max": 0.10,
                       "ipc_disponible": bool(ex.inflacion_ia.notna().any())})
    mlflow.log_metrics({"producto_corte_con_exogenas": int(len(meta)), "minutos": duracion / 60})
    mlflow.log_text(meta.to_csv(index=False), "sarimax_exogenas.csv")

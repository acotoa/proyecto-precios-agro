# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · Capa Bronze
# MAGIC
# MAGIC Guarda los datos **tal como llegaron**, sin limpiar, con su origen:
# MAGIC * `bronze.precios_ferias_raw`: una fila por producto y boletín del CNP (texto), con ruta, número y fecha del boletín.
# MAGIC * `bronze.pima_indice_estacional`: índice estacional mensual del CENADA extraído del calendario 2026 del PIMA.

# COMMAND ----------

# MAGIC %pip install -q pdfplumber==0.11.4

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import os, sys
sys.path.insert(0, os.path.abspath("../src"))
from precios.entorno import parametros
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType

P = parametros(dbutils, spark)
T_RAW = P.t("bronze", "precios_ferias_raw")
T_PIMA = P.t("bronze", "pima_indice_estacional")

# COMMAND ----------

# MAGIC %md ## 1. Boletines del CNP

# COMMAND ----------

esquema = StructType([
    StructField("producto_raw", StringType()),
    StructField("unidad_raw", StringType()),
    StructField("precio_raw", StringType()),
])

df = (spark.read
      .option("sep", "\t").option("header", "false").option("encoding", "UTF-8")
      .option("recursiveFileLookup", "true").option("pathGlobFilter", "*.csv")
      .schema(esquema)
      .csv(os.path.join(P.ruta_landing, "raw_cnp"))
      .withColumn("ruta_archivo", F.col("_metadata.file_path"))
      .withColumn("fecha_ingesta", F.current_timestamp()))

nombre = F.regexp_extract("ruta_archivo", r"([^/]+)\.csv$", 1)
fecha_txt = F.regexp_extract(nombre, r"_(\d{2}-\d{2}-\d{2,4})$", 1)
df = (df
      .withColumn("num_boletin", F.regexp_extract(nombre, r"^(\d+)_", 1).cast("int"))
      .withColumn("fecha_txt", fecha_txt)
      .withColumn("fecha_boletin", F.when(F.length(fecha_txt) == 10, F.to_date(fecha_txt, "dd-MM-yyyy"))
                                     .otherwise(F.to_date(fecha_txt, "dd-MM-yy")))
      .drop("fecha_txt"))

df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(T_RAW)

# COMMAND ----------

# Validaciones de la carga
b = spark.table(T_RAW)
v = b.agg(
    F.countDistinct("ruta_archivo").alias("archivos"),
    F.count("*").alias("filas"),
    F.sum(F.col("fecha_boletin").isNull().cast("int")).alias("fecha_nula"),
    F.min("fecha_boletin").alias("fecha_min"),
    F.max("fecha_boletin").alias("fecha_max"),
    F.sum((F.col("precio_raw").isNull() | (F.trim("precio_raw") == "")).cast("int")).alias("precio_vacio"),
).first().asDict()
print(v)
assert v["archivos"] == 470, "Se esperaban 470 boletines"
assert v["fecha_nula"] == 0, "Hay boletines sin fecha"

# COMMAND ----------

# MAGIC %md ## 2. Índice estacional del PIMA (CENADA)

# COMMAND ----------

import glob
import pandas as pd
import pdfplumber

MESES = {"Ene": 1, "Feb": 2, "Mar": 3, "Abr": 4, "May": 5, "Muy": 5, "Jun": 6, "Jul": 7, "Ago": 8,
         "Set": 9, "Sep": 9, "Oct": 10, "Nov": 11, "Dic": 12}

filas = []
pdf_path = glob.glob(os.path.join(P.ruta_landing, "pima", "*.pdf"))[0]
with pdfplumber.open(pdf_path) as pdf:
    for pagina in pdf.pages:
        for tabla in pagina.extract_tables():
            columnas, categoria = None, None
            for fila in tabla:
                celdas = [(c or "").strip() for c in fila]
                if celdas[0] in ("FRUTAS", "HORTALIZAS"):
                    categoria = "Fruta" if celdas[0] == "FRUTAS" else "Hortaliza"
                    columnas = {i: MESES[c] for i, c in enumerate(celdas) if c in MESES}
                    continue
                if columnas and celdas[0] and "\n" not in celdas[0]:
                    for i, mes in columnas.items():
                        valor = celdas[i] if i < len(celdas) else ""
                        filas.append((celdas[0], categoria, mes, float(valor) if valor else None))

pima = pd.DataFrame(filas, columns=["producto_pima", "categoria", "mes", "indice"])
pima["fuente"] = os.path.basename(pdf_path)
print(pima.producto_pima.nunique(), "productos;", pima.indice.notna().sum(), "valores")
assert pima.producto_pima.nunique() >= 70

spark.createDataFrame(pima).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(T_PIMA)
display(spark.table(T_PIMA).limit(15))

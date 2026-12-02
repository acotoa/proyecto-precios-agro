# Databricks notebook source
# MAGIC %md
# MAGIC # 00 · Preparación del entorno
# MAGIC
# MAGIC Crea el catálogo, los esquemas `bronze`, `silver` y `gold`, el volumen `bronze.landing`
# MAGIC y copia los datos al volumen.
# MAGIC
# MAGIC Los datos vienen en la carpeta `data/` del repositorio y se copian solos al volumen
# MAGIC `/Volumes/<catalogo>/bronze/landing/`:
# MAGIC * `raw_cnp.zip` → 470 boletines del CNP reconstruidos (ver `docs/calidad_extraccion.md`)
# MAGIC * `pima/…2026.pdf` → calendario de estacionalidad del PIMA

# COMMAND ----------

import os, sys
sys.path.insert(0, os.path.abspath("../src"))
from precios.entorno import parametros

P = parametros(dbutils, spark)
print(P)

# COMMAND ----------

# Catálogo: en Databricks se crea si la cuenta lo permite; en una prueba local se usa spark_catalog.
if P.catalogo != "spark_catalog":
    try:
        spark.sql(f"CREATE CATALOG IF NOT EXISTS {P.catalogo}")
    except Exception as e:
        raise RuntimeError(
            f"No se pudo crear el catálogo {P.catalogo}. En Free Edition usa el widget catalogo='workspace'. Detalle: {e}")

for esquema in ["bronze", "silver", "gold"]:
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {P.catalogo}.{esquema}")

if P.ruta_landing.startswith("/Volumes/"):
    spark.sql(f"CREATE VOLUME IF NOT EXISTS {P.catalogo}.bronze.landing")
else:
    os.makedirs(P.ruta_landing, exist_ok=True)

print("Esquemas:", [r[0] for r in spark.sql(f"SHOW SCHEMAS IN {P.catalogo}").collect()])

# COMMAND ----------

# Copia los datos del repositorio (data/) al volumen si todavía no están, y descomprime los boletines.
import shutil, zipfile

REPO_DATA = os.path.abspath("../data")
os.makedirs(os.path.join(P.ruta_landing, "pima"), exist_ok=True)

zip_landing = os.path.join(P.ruta_landing, "raw_cnp.zip")
if not os.path.exists(zip_landing) and os.path.exists(os.path.join(REPO_DATA, "raw_cnp.zip")):
    shutil.copy(os.path.join(REPO_DATA, "raw_cnp.zip"), zip_landing)
    print("Copiado raw_cnp.zip del repositorio al volumen")

for pdf in os.listdir(os.path.join(REPO_DATA, "pima")) if os.path.exists(os.path.join(REPO_DATA, "pima")) else []:
    destino_pdf = os.path.join(P.ruta_landing, "pima", pdf)
    if not os.path.exists(destino_pdf):
        shutil.copy(os.path.join(REPO_DATA, "pima", pdf), destino_pdf)
        print("Copiado", pdf)

destino = os.path.join(P.ruta_landing, "raw_cnp")
if os.path.exists(zip_landing) and not os.path.exists(destino):
    with zipfile.ZipFile(zip_landing) as z:
        z.extractall(P.ruta_landing)
    print("Descomprimido en", destino)

n_csv = sum(len([f for f in fs if f.endswith(".csv")]) for _, _, fs in os.walk(destino)) if os.path.exists(destino) else 0
n_pdf = len([f for f in os.listdir(os.path.join(P.ruta_landing, "pima")) if f.endswith(".pdf")])
print(f"CSV de boletines: {n_csv} (esperado 470) · PDF del PIMA: {n_pdf} (esperado 1)")
assert n_csv == 470 and n_pdf == 1, "Faltan archivos en el volumen: revisar data/ del repositorio o subirlos a mano"

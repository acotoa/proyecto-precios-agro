"""Ejecuta los notebooks de Databricks (formato .py "source") en una sesión local de Spark.

Sirve para probar el pipeline sin Databricks. Simula `dbutils`, `display` y los widgets.
Diferencias con Databricks: las tablas se guardan en Parquet (no Delta) dentro de `spark_catalog`
y los volúmenes se reemplazan por una carpeta local.

Uso:
    python tests/run_local.py --landing /ruta/landing --salida /ruta/trabajo 00 01 02 03 04 05 06 07 08 dash
("dash" ejecuta las consultas del dashboard contra las tablas generadas)
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]


class _Widgets:
    def __init__(self, valores):
        self.valores = dict(valores)

    def text(self, nombre, defecto, etiqueta=None):
        self.valores.setdefault(nombre, defecto)

    def dropdown(self, nombre, defecto, opciones, etiqueta=None):
        self.valores.setdefault(nombre, defecto)

    def get(self, nombre):
        return self.valores[nombre]


class _Fs:
    def ls(self, ruta):
        from collections import namedtuple
        Info = namedtuple("FileInfo", "path name size")
        return [Info(os.path.join(ruta, n), n + ("/" if os.path.isdir(os.path.join(ruta, n)) else ""),
                     os.path.getsize(os.path.join(ruta, n))) for n in sorted(os.listdir(ruta))]

    def mkdirs(self, ruta):
        os.makedirs(ruta, exist_ok=True)


class _Library:
    def restartPython(self):
        pass


class _Notebook:
    def exit(self, valor):
        print(f"[notebook.exit] {valor}")


class DBUtils:
    def __init__(self, widgets):
        self.widgets = _Widgets(widgets)
        self.fs = _Fs()
        self.library = _Library()
        self.notebook = _Notebook()


def display(obj, *args, **kwargs):
    try:
        import matplotlib.figure
        if isinstance(obj, matplotlib.figure.Figure):
            print("[display] figura matplotlib")
            return
    except Exception:
        pass
    if hasattr(obj, "toPandas"):
        print(obj.limit(20).toPandas().to_string(max_colwidth=40))
    elif hasattr(obj, "head"):
        print(obj.head(20).to_string(max_colwidth=40))
    else:
        print(obj)


def celdas(path: Path):
    texto = path.read_text(encoding="utf-8")
    for bloque in texto.split("# COMMAND ----------"):
        lineas = bloque.strip("\n").splitlines()
        lineas = [l for l in lineas if not l.startswith("# Databricks notebook source")]
        magic = [l for l in lineas if l.startswith("# MAGIC")]
        if magic and len(magic) == len([l for l in lineas if l.strip()]):
            primera = magic[0].replace("# MAGIC", "").strip()
            if primera.startswith("%sql"):
                sql = "\n".join(l.replace("# MAGIC", "", 1) for l in magic).replace("%sql", "", 1)
                yield "sql", sql
            continue  # %md, %pip: se omiten
        yield "python", "\n".join(lineas)


def validar_dashboard(spark):
    """Ejecuta cada dataset del dashboard (.lvdash.json) contra las tablas locales."""
    import json
    d = json.loads((RAIZ / "dashboard" / "proyeccion_precios.lvdash.json").read_text(encoding="utf-8"))
    for ds in d["datasets"]:
        sql = "".join(ds["queryLines"]).replace("precios_agro.", "spark_catalog.")
        args = {"producto": "Tomate primera"} if ":producto" in sql else None
        filas = spark.sql(sql, args=args).collect()
        print(f"[dashboard] {ds['name']}: {len(filas)} filas · ejemplo: {filas[0].asDict() if filas else None}")
        assert filas, f"El dataset {ds['name']} no devuelve filas"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--landing", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--widget", action="append", default=[], help="nombre=valor (repetible)")
    ap.add_argument("notebooks", nargs="+")
    a = ap.parse_args()

    os.makedirs(a.salida, exist_ok=True)
    os.environ.setdefault("MLFLOW_TRACKING_URI", "file://" + os.path.join(os.path.abspath(a.salida), "mlruns"))
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    # Arrow (applyInPandas) en Java 17+/21 necesita estas opciones al arrancar la JVM
    os.environ["JDK_JAVA_OPTIONS"] = (os.environ.get("JDK_JAVA_OPTIONS", "") + " -Dio.netty.tryReflectionSetAccessible=true"
                                      " --add-opens=java.base/java.nio=ALL-UNNAMED --add-opens=java.base/sun.nio.ch=ALL-UNNAMED").strip()
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    from pyspark.sql import SparkSession
    spark = (SparkSession.builder.master("local[4]").appName("precios-local")
             .config("spark.sql.warehouse.dir", os.path.join(os.path.abspath(a.salida), "warehouse"))
             .config("spark.driver.memory", "4g")
             .config("spark.sql.shuffle.partitions", "8")
             .config("spark.sql.session.timeZone", "UTC")
             .config("spark.hadoop.javax.jdo.option.ConnectionURL",
                     f"jdbc:derby:;databaseName={os.path.join(os.path.abspath(a.salida), 'metastore_db')};create=true")
             .config("spark.driver.extraJavaOptions", f"-Dderby.system.home={os.path.abspath(a.salida)}")
             .enableHiveSupport().getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    widgets = {"catalogo": "spark_catalog", "ruta_landing": os.path.abspath(a.landing),
               "ruta_experimentos": "precios_agro_local"}
    widgets.update(dict(w.split("=", 1) for w in a.widget))
    dbutils = DBUtils(widgets)

    disponibles = sorted(p for p in (RAIZ / "notebooks").glob("*.py"))
    os.chdir(RAIZ / "notebooks")
    for prefijo in a.notebooks:
        if prefijo == "dash":
            validar_dashboard(spark)
            continue
        nb = next(p for p in disponibles if p.name.startswith(prefijo))
        print(f"\n================ {nb.name} ================")
        t0 = time.time()
        g = {"spark": spark, "dbutils": dbutils, "display": display, "__name__": "__main__"}
        for i, (tipo, codigo) in enumerate(celdas(nb)):
            if tipo == "sql":
                for sentencia in [s.strip() for s in codigo.split(";") if s.strip()]:
                    spark.sql(sentencia)
            else:
                exec(compile(codigo, f"{nb.name}[celda {i}]", "exec"), g)
        print(f"---- {nb.name} OK en {time.time() - t0:.1f} s")


if __name__ == "__main__":
    sys.exit(main())

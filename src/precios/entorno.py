"""Parámetros comunes de los notebooks (widgets de Databricks)."""
from __future__ import annotations

from dataclasses import dataclass

DEFAULTS = {
    "catalogo": "precios_agro",
    "ruta_landing": "",              # vacío = /Volumes/<catalogo>/bronze/landing
    "ruta_experimentos": "",         # vacío = /Users/<usuario>/precios_agro
    "max_hueco_semanas": "3",
    "inicio_test_b": "2020-05-01",   # corte B: prueba may-2020 a abr-2021
    "inicio_test_a": "2019-05-01",   # corte A: prueba may-2019 a abr-2020 (prepandemia)
    "fin_datos_modelo": "2021-04-01",  # mayo 2021 queda fuera (solo 2 boletines)
    "horizonte_meses": "12",
}


@dataclass
class Parametros:
    catalogo: str
    ruta_landing: str
    ruta_experimentos: str
    max_hueco_semanas: int
    inicio_test_a: str
    inicio_test_b: str
    fin_datos_modelo: str
    horizonte_meses: int

    def t(self, esquema: str, tabla: str) -> str:
        """Nombre completo de una tabla: catalogo.esquema.tabla"""
        return f"{self.catalogo}.{esquema}.{tabla}"


def parametros(dbutils, spark=None) -> Parametros:
    for nombre, valor in DEFAULTS.items():
        try:
            dbutils.widgets.text(nombre, valor)
        except Exception:
            pass
    v = {k: (dbutils.widgets.get(k) or d) for k, d in DEFAULTS.items()}
    if not v["ruta_landing"]:
        v["ruta_landing"] = f"/Volumes/{v['catalogo']}/bronze/landing"
    if not v["ruta_experimentos"]:
        usuario = spark.sql("SELECT current_user()").first()[0] if spark is not None else "local"
        v["ruta_experimentos"] = f"/Users/{usuario}/precios_agro"
    return Parametros(
        catalogo=v["catalogo"], ruta_landing=v["ruta_landing"], ruta_experimentos=v["ruta_experimentos"],
        max_hueco_semanas=int(v["max_hueco_semanas"]), inicio_test_a=v["inicio_test_a"],
        inicio_test_b=v["inicio_test_b"], fin_datos_modelo=v["fin_datos_modelo"],
        horizonte_meses=int(v["horizonte_meses"]),
    )


def registrar_para_workers() -> None:
    """Hace que el paquete `precios` viaje por valor a los workers de Spark (applyInPandas).

    Sin esto, los workers intentan `import precios` y fallan porque la carpeta src/ solo está
    en el sys.path del driver.
    """
    import precios
    from pyspark import cloudpickle
    cloudpickle.register_pickle_by_value(precios)


def pandas_a_spark(spark, pdf):
    """createDataFrame robusto: columnas de fecha (con nulos) -> datetime64 en pandas -> date en Spark."""
    import pandas as pd
    from pyspark.sql import functions as F
    pdf = pdf.copy()
    fechas = [c for c in pdf.columns if c.startswith("fecha") or c in ("semana", "mes")]
    for c in fechas:
        pdf[c] = pd.to_datetime(pdf[c])
    sdf = spark.createDataFrame(pdf)
    for c in fechas:
        if c not in ("fecha_ejecucion", "fecha_entrenamiento"):
            sdf = sdf.withColumn(c, F.to_date(c))
    return sdf

# Databricks notebook source
# MAGIC %md
# MAGIC # 04 · Análisis exploratorio (EDA)
# MAGIC
# MAGIC Confirma que existe estacionalidad y documenta las decisiones de modelado. No forma parte del Job:
# MAGIC se corre a mano después de `03_gold_series`. Guarda las figuras en `docs/figuras/` del repositorio
# MAGIC (si la carpeta es escribible) y dos tablas: `gold.comparacion_pima` y `gold.efecto_pandemia`.

# COMMAND ----------

# MAGIC %pip install -q statsmodels==0.14.4

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import os, sys
sys.path.insert(0, os.path.abspath("../src"))
from precios.entorno import parametros, pandas_a_spark
from precios.series import serie_continua, descomponer, MESES
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyspark.sql import functions as F
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

P = parametros(dbutils, spark)
FIG = os.path.abspath("../docs/figuras")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
GRIS, ACENTO = "#8a8a8a", "#1f6fb2"

def guardar(fig, nombre):
    try:
        fig.savefig(os.path.join(FIG, nombre), bbox_inches="tight")
    except OSError as e:
        print("No se pudo guardar", nombre, e)
    display(fig)
    plt.close(fig)

sem = spark.table(P.t("silver", "precios_ferias")).toPandas()
sem["semana"] = pd.to_datetime(sem["semana"])
men = spark.table(P.t("gold", "precio_mensual")).toPandas()
men["mes"] = pd.to_datetime(men["mes"])
dim = spark.table(P.t("silver", "dim_producto")).toPandas().set_index("producto_id")
feat = spark.table(P.t("gold", "features_producto")).toPandas().set_index("producto_id")
nombre = dim["nombre"].to_dict()

# COMMAND ----------

# MAGIC %md ## 1. Vista general y cobertura

# COMMAND ----------

REPRESENTATIVOS = ["cebolla_seca", "tomate", "papa", "lechuga_americana", "mora", "limon_mandarino"]
fig, axes = plt.subplots(3, 2, figsize=(11, 8), sharex=True)
for ax, p in zip(axes.flat, REPRESENTATIVOS):
    g = sem[sem.producto_id == p]
    ax.plot(g.semana, g.precio, color=ACENTO, lw=0.9)
    ax.set_title(f"{nombre[p]} (₡/{dim.loc[p, 'unidad_std']})", loc="left", fontsize=10)
fig.suptitle("Precio semanal sugerido en ferias, 2012-2021", x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
guardar(fig, "01_precio_semanal_representativos.png")

cobertura = dim[["semanas_con_dato", "semanas_imputadas", "semanas_atipicas"]].sort_values("semanas_con_dato")
display(cobertura.reset_index())

# COMMAND ----------

# MAGIC %md ## 2. Patrón estacional: índice por mes y mapa de calor año × mes

# COMMAND ----------

ie = feat[[f"ie_{m:02d}" for m in range(1, 13)]].copy()
ie.columns = MESES
ie = ie.loc[feat.sort_values("fuerza_estacional", ascending=False).index]
fig, ax = plt.subplots(figsize=(9, 11))
im = ax.imshow(ie.values, cmap="RdYlGn_r", vmin=0.7, vmax=1.3, aspect="auto")
ax.set_xticks(range(12), MESES)
ax.set_yticks(range(len(ie)), [nombre[p] for p in ie.index])
fig.colorbar(im, ax=ax, shrink=0.5, label="Índice estacional (1 = promedio del año)")
ax.set_title("Meses caros (rojo) y baratos (verde) por producto\n(ordenados por fuerza de la estacionalidad)", loc="left")
guardar(fig, "02_indice_estacional_productos.png")

for p in ["tomate", "mora"]:
    g = men[men.producto_id == p].dropna(subset=["precio_promedio"])
    tabla = g.assign(anio=g.mes.dt.year, m=g.mes.dt.month).pivot(index="anio", columns="m", values="precio_promedio")
    tabla = tabla.div(tabla.mean(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    im = ax.imshow(tabla.values, cmap="RdYlGn_r", vmin=0.6, vmax=1.4, aspect="auto")
    ax.set_xticks(range(12), MESES); ax.set_yticks(range(len(tabla)), tabla.index)
    fig.colorbar(im, ax=ax, label="Precio / promedio del año")
    ax.set_title(f"{nombre[p]}: el patrón se repite año a año", loc="left")
    guardar(fig, f"03_calor_anio_mes_{p}.png")

# COMMAND ----------

# MAGIC %md ## 3. Descomposición STL y estacionariedad

# COMMAND ----------

for p in ["tomate", "cebolla_seca"]:
    y = serie_continua(men[(men.producto_id == p) & (men.mes <= P.fin_datos_modelo)])
    res = descomponer(y)
    fig, axes = plt.subplots(4, 1, figsize=(10, 7), sharex=True)
    for ax, (serie, titulo) in zip(axes, [(res.observed, "Observado (log)"), (res.trend, "Tendencia"),
                                           (res.seasonal, "Estacional"), (res.resid, "Residuo")]):
        ax.plot(serie.index, serie.values, color=ACENTO if titulo != "Residuo" else GRIS, lw=1)
        ax.set_title(titulo, loc="left", fontsize=9)
    fig.suptitle(f"Descomposición STL · {nombre[p]} · fuerza estacional {feat.loc[p, 'fuerza_estacional']:.2f}",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    guardar(fig, f"04_stl_{p}.png")

diag = feat[["fuerza_estacional", "fuerza_tendencia", "d_reg", "d_est", "p_adf", "p_kpss"]].round(3)
display(diag.sort_values("fuerza_estacional", ascending=False).reset_index())
print("Productos con diferencia estacional sugerida (D=1):", int(feat.d_est.sum()), "de", len(feat))

# COMMAND ----------

# MAGIC %md ## 4. ACF y PACF de productos piloto (serie con diferencias)

# COMMAND ----------

PILOTOS = ["tomate", "papa", "mora", "cebolla_seca"]
fig, axes = plt.subplots(len(PILOTOS), 2, figsize=(10, 2.4 * len(PILOTOS)))
for fila, p in zip(axes, PILOTOS):
    y = serie_continua(men[(men.producto_id == p) & (men.mes <= P.fin_datos_modelo)])
    z = y.diff(12) if feat.loc[p, "d_est"] else y
    z = (z.diff() if feat.loc[p, "d_reg"] else z).dropna()
    plot_acf(z, lags=36, ax=fila[0], title=f"ACF · {nombre[p]}")
    plot_pacf(z, lags=36, ax=fila[1], title=f"PACF · {nombre[p]}", method="ywm")
fig.tight_layout()
guardar(fig, "05_acf_pacf_pilotos.png")

# COMMAND ----------

# MAGIC %md ## 5. Contraste con el índice estacional del PIMA (CENADA 2018-2025)

# COMMAND ----------

pima = spark.table(P.t("bronze", "pima_indice_estacional")).toPandas()
filas = []
for p, r in feat.iterrows():
    nombre_pima = dim.loc[p, "producto_pima"]
    if not nombre_pima:
        continue
    x = pima[pima.producto_pima == nombre_pima].set_index("mes")["indice"]
    propio = pd.Series([r[f"ie_{m:02d}"] for m in range(1, 13)], index=range(1, 13))
    comun = x.dropna().index
    if len(comun) >= 8:
        filas.append({"producto_id": p, "producto_pima": nombre_pima, "meses_comparados": len(comun),
                      "correlacion": float(np.corrcoef(propio[comun], x[comun])[0, 1]),
                      "mes_pico_ferias": int(r.mes_pico), "mes_pico_pima": int(x.idxmax())})
comp = pd.DataFrame(filas).sort_values("correlacion", ascending=False)
pandas_a_spark(spark, comp).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(P.t("gold", "comparacion_pima"))
display(comp)
print(f"Correlación mediana con el PIMA: {comp.correlacion.median():.2f} ({len(comp)} productos)")

# COMMAND ----------

# MAGIC %md ## 6. Efecto de la pandemia (mar 2020 – abr 2021 vs. mismo periodo de años anteriores)

# COMMAND ----------

base = men[men.producto_id.isin(feat.index)].dropna(subset=["precio_promedio"]).copy()
base["m"] = base.mes.dt.month
base["periodo"] = np.where(base.mes >= "2020-03-01", "pandemia", "antes")
base = base[(base.mes < "2021-05-01") & (base.mes >= "2017-03-01")]
# Precio relativo al promedio de los 3 años previos para el mismo mes
ref = base[base.periodo == "antes"].query("mes >= '2017-03-01'").groupby(["producto_id", "m"]).precio_promedio.mean()
pand = base[base.periodo == "pandemia"].set_index(["producto_id", "m"])
efecto = (pand.precio_promedio / ref).groupby(level=0).mean().sub(1).mul(100).rename("cambio_pct").reset_index()
efecto = efecto.sort_values("cambio_pct")
pandas_a_spark(spark, efecto).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(P.t("gold", "efecto_pandemia"))
print(f"Cambio mediano de precio en pandemia vs. 2017-2020 (mismo mes): {efecto.cambio_pct.median():+.1f} %")

fig, ax = plt.subplots(figsize=(8, 9))
ax.barh([nombre[p] for p in efecto.producto_id], efecto.cambio_pct,
        color=[ACENTO if v > 0 else GRIS for v in efecto.cambio_pct])
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Cambio % del precio (mar 2020 – abr 2021) frente al mismo mes de 2017-2020")
ax.set_title("La pandemia movió los precios en ambas direcciones", loc="left")
guardar(fig, "06_efecto_pandemia.png")

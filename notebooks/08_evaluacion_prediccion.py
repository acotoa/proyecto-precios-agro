# Databricks notebook source
# MAGIC %md
# MAGIC # 08 · Evaluación, selección del modelo y proyección a 12 meses
# MAGIC
# MAGIC 1. Métricas por producto, modelo y corte: MAE, RMSE, MAPE, MASE y cobertura del intervalo de 95 %.
# MAGIC 2. Selección por producto con el **corte B**: el de menor MASE; SARIMAX solo si mejora a SARIMA en 5 % o más.
# MAGIC    Si el elegido no le gana al ingenuo estacional (MASE ≥ 1), se marca `confiable = false`.
# MAGIC 3. Reentrena el modelo elegido con toda la serie (ene 2012 – abr 2021) y proyecta may 2021 – abr 2022.
# MAGIC 4. Registra cada producto en MLflow y crea la vista del dashboard.
# MAGIC
# MAGIC Salidas: `gold.metricas_modelo`, `gold.modelo_elegido`, `gold.predicciones`, `gold.resumen_modelos`,
# MAGIC vista `gold.v_dashboard_serie`.

# COMMAND ----------

# MAGIC %pip install -q statsmodels==0.14.4

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import os, sys, json, warnings
sys.path.insert(0, os.path.abspath("../src"))
from precios.entorno import parametros, pandas_a_spark
from precios.flujo import exogenas_conocidas
from precios.modelos import ajustar, metricas, pronostico
from precios.series import serie_continua
import mlflow
import numpy as np
import pandas as pd

P = parametros(dbutils, spark)
warnings.filterwarnings("ignore")
INICIO = {"A": P.inicio_test_a, "B": P.inicio_test_b}

test = spark.table(P.t("gold", "pronosticos_test")).toPandas()
if spark.catalog.tableExists(P.t("gold", "pronosticos_test_sarimax")):
    test = pd.concat([test, spark.table(P.t("gold", "pronosticos_test_sarimax")).toPandas()], ignore_index=True)
test["mes"] = pd.to_datetime(test["mes"])
men = spark.table(P.t("gold", "precio_mensual")).filter("es_modelable").toPandas()
men["mes"] = pd.to_datetime(men["mes"])
men = men[men.mes <= P.fin_datos_modelo]
ex = spark.table(P.t("gold", "exogenas_mensuales")).toPandas()
ex["mes"] = pd.to_datetime(ex["mes"])
dim = spark.table(P.t("silver", "dim_producto")).toPandas().set_index("producto_id")
clusters = spark.table(P.t("gold", "clusters_producto")).toPandas().set_index("producto_id")

# COMMAND ----------

# MAGIC %md ## 1. Métricas

# COMMAND ----------

series = {p: np.exp(serie_continua(g)) for p, g in men.groupby("producto_id")}
filas = []
for (p, corte, modelo), g in test.groupby(["producto_id", "corte", "modelo"]):
    g = g.dropna(subset=["real"]).sort_values("mes")
    y = series[p]
    train = y[y.index < INICIO[corte]]
    m = metricas(g.real, g.pred, g.li_95, g.ls_95, train.values)
    if modelo == "NAIVE_S":
        m["cobertura_95"] = np.nan
    filas.append({"producto_id": p, "corte": corte, "modelo": modelo, **m})
met = pd.DataFrame(filas)
pandas_a_spark(spark, met).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(P.t("gold", "metricas_modelo"))

resumen = (met.groupby(["corte", "modelo"])
              .agg(productos=("producto_id", "nunique"), mape_mediano=("mape", "median"),
                   mase_mediano=("mase", "median"), cobertura_95_media=("cobertura_95", "mean"))
              .round(2).reset_index())
display(resumen)

# COMMAND ----------

# MAGIC %md ## 2. Selección del modelo por producto (corte B)

# COMMAND ----------

b = met[met.corte == "B"].pivot(index="producto_id", columns="modelo", values="mase")
mape_b = met[met.corte == "B"].pivot(index="producto_id", columns="modelo", values="mape")
meta_b = test[test.corte == "B"].drop_duplicates(["producto_id", "modelo"]).set_index(["producto_id", "modelo"])

elegidos = []
for p, r in b.iterrows():
    usa_x = "SARIMAX" in r and pd.notna(r.get("SARIMAX")) and r["SARIMAX"] <= 0.95 * r["SARIMA"]
    modelo = "SARIMAX" if usa_x else "SARIMA"
    mm = meta_b.loc[(p, modelo)]
    elegidos.append({
        "producto_id": p, "modelo": modelo, "orden": mm.orden, "exogenas": mm.exogenas or "",
        "mase": r[modelo], "mape": mape_b.loc[p, modelo],
        "mase_sarima": r["SARIMA"], "mase_sarimax": r.get("SARIMAX", np.nan),
        "mape_naive": mape_b.loc[p, "NAIVE_S"],
        "mase_corte_a": met[(met.producto_id == p) & (met.corte == "A") & (met.modelo == modelo)].mase.squeeze()
        if modelo in met[(met.producto_id == p) & (met.corte == "A")].modelo.values else np.nan,
        "confiable": bool(r[modelo] < 1),
    })
eleg = pd.DataFrame(elegidos)
print(eleg.modelo.value_counts().to_dict(), "| confiables:", int(eleg.confiable.sum()), "de", len(eleg))
display(eleg.sort_values("mase"))

# COMMAND ----------

# MAGIC %md ## 3. Reentrenar con toda la serie y proyectar 12 meses

# COMMAND ----------

ORIGEN = pd.Timestamp(P.fin_datos_modelo) + pd.DateOffset(months=1)   # mayo 2021
H = P.horizonte_meses
futuro = pd.date_range(ORIGEN, periods=H, freq="MS")
fecha_entrenamiento = pd.Timestamp.now(tz="UTC").tz_localize(None)

mlflow.set_experiment(f"{P.ruta_experimentos}_predicciones")
preds, run_ids = [], {}
for _, e in eleg.iterrows():
    p = e.producto_id
    y = serie_continua(men[men.producto_id == p])
    orden, orden_est = (tuple(o) for o in json.loads(e.orden))
    cols = [c for c in e.exogenas.split(",") if c]
    X, Xf = None, None
    if cols:
        X = exogenas_conocidas(ex, y.index, ORIGEN)
        Xf = exogenas_conocidas(ex, futuro, ORIGEN)
        for c in ["oni_lag3", "inflacion_ia"]:
            if c in cols:
                mu, sd = X[c].mean(), X[c].std()
                X[c], Xf[c] = (X[c] - mu) / sd, (Xf[c] - mu) / sd
        X, Xf = X[cols], Xf[cols]
    res = ajustar(y, orden, orden_est, X)
    fc = pronostico(res, H, Xf)
    fc["mes"] = futuro
    with mlflow.start_run(run_name=f"{p}_{e.modelo}") as run:
        mlflow.log_params({"producto_id": p, "modelo": e.modelo, "orden": str(orden), "orden_estacional": str(orden_est),
                           "exogenas": e.exogenas or "ninguna", "cluster": clusters.loc[p, "cluster_nombre"],
                           "entrenamiento": f"2012-01..{P.fin_datos_modelo[:7]}"})
        mlflow.log_metrics({k: float(v) for k, v in {
            "mase_b": e.mase, "mape_b": e.mape, "mase_sarima_b": e.mase_sarima, "mase_sarimax_b": e.mase_sarimax,
            "mase_a": e.mase_corte_a, "aicc_final": res.aicc}.items() if pd.notna(v)})
        mlflow.log_text(fc.to_csv(index=False), "pronostico_12m.csv")
        run_ids[p] = run.info.run_id
    fc["producto_id"], fc["modelo"], fc["orden"], fc["exogenas"] = p, e.modelo, e.orden, e.exogenas
    fc["fecha_entrenamiento"], fc["run_id_mlflow"] = fecha_entrenamiento, run_ids[p]
    preds.append(fc)

pred = pd.concat(preds, ignore_index=True)
for c in ["pred", "li_80", "ls_80", "li_95", "ls_95"]:
    pred[c] = pred[c].round(1)
pandas_a_spark(spark, pred).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(P.t("gold", "predicciones"))
eleg["run_id_mlflow"] = eleg.producto_id.map(run_ids)
pandas_a_spark(spark, eleg).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(P.t("gold", "modelo_elegido"))
pandas_a_spark(spark, resumen).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(P.t("gold", "resumen_modelos"))
print(len(pred), "filas de predicción para", pred.producto_id.nunique(), "productos")

# COMMAND ----------

# MAGIC %md ## 4. Vistas para el dashboard

# COMMAND ----------

g = lambda t: P.t("gold", t)
s = lambda t: P.t("silver", t)
spark.sql(f"""
CREATE OR REPLACE VIEW {g('v_dashboard_serie')} AS
SELECT m.producto_id, d.nombre, d.categoria, d.unidad_std, c.cluster_nombre,
       m.mes, m.precio_promedio AS precio, 'Histórico' AS tipo,
       CAST(NULL AS DOUBLE) AS li_80, CAST(NULL AS DOUBLE) AS ls_80,
       CAST(NULL AS DOUBLE) AS li_95, CAST(NULL AS DOUBLE) AS ls_95
FROM {g('precio_mensual')} m
JOIN {s('dim_producto')} d ON d.producto_id = m.producto_id
JOIN {g('clusters_producto')} c ON c.producto_id = m.producto_id
WHERE m.es_modelable AND m.mes <= DATE'{P.fin_datos_modelo}'
UNION ALL
SELECT f.producto_id, d.nombre, d.categoria, d.unidad_std, c.cluster_nombre,
       f.mes, f.pred, 'Proyección', f.li_80, f.ls_80, f.li_95, f.ls_95
FROM {g('predicciones')} f
JOIN {s('dim_producto')} d ON d.producto_id = f.producto_id
JOIN {g('clusters_producto')} c ON c.producto_id = f.producto_id
""")

spark.sql(f"""
CREATE OR REPLACE VIEW {g('v_dashboard_producto')} AS
SELECT d.producto_id, d.nombre, d.categoria, d.unidad_std, c.cluster_id, c.cluster_nombre, c.pca_1, c.pca_2,
       e.modelo, e.orden, e.exogenas, ROUND(e.mape, 1) AS mape, ROUND(e.mase, 2) AS mase, e.confiable,
       f.mes_pico, f.mes_valle, ROUND(f.fuerza_estacional, 2) AS fuerza_estacional,
       ROUND(f.tendencia_anual_pct, 1) AS tendencia_anual_pct,
       u.precio AS ultimo_precio, p1.pred AS proyeccion_mes_1,
       ROUND((p1.pred / u.precio - 1) * 100, 1) AS variacion_mes_1_pct
FROM {s('dim_producto')} d
JOIN {g('modelo_elegido')} e ON e.producto_id = d.producto_id
JOIN {g('clusters_producto')} c ON c.producto_id = d.producto_id
JOIN {g('features_producto')} f ON f.producto_id = d.producto_id
JOIN (SELECT producto_id, precio_promedio AS precio FROM {g('precio_mensual')}
      WHERE mes = DATE'{P.fin_datos_modelo}') u ON u.producto_id = d.producto_id
JOIN (SELECT producto_id, pred FROM {g('predicciones')} WHERE mes = add_months(DATE'{P.fin_datos_modelo}', 1)) p1
  ON p1.producto_id = d.producto_id
""")

v = spark.table(g("v_dashboard_serie")).toPandas()
assert v.groupby("producto_id").tipo.nunique().eq(2).all(), "cada producto debe tener histórico y proyección"
display(spark.table(g("v_dashboard_producto")).orderBy("nombre"))

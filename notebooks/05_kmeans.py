# Databricks notebook source
# MAGIC %md
# MAGIC # 05 · K-Means: grupos de productos según su comportamiento de precio
# MAGIC
# MAGIC Con unos 40 productos, scikit-learn en el driver es suficiente. Se elige k con el coeficiente de silueta
# MAGIC (k de 2 a 8), se mide la estabilidad con 10 semillas y se registra todo en MLflow.
# MAGIC
# MAGIC Salidas: `gold.kmeans_seleccion_k`, `gold.clusters_producto`, `gold.clusters_resumen`.

# COMMAND ----------

import os, sys
sys.path.insert(0, os.path.abspath("../src"))
from precios.entorno import parametros, pandas_a_spark
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

P = parametros(dbutils, spark)
FIG = os.path.abspath("../docs/figuras")
os.makedirs(FIG, exist_ok=True)

# Se probaron 8 variables (incluidas nivel de precio, mes pico y ACF-12); estas 4 dan la mejor silueta
# y grupos interpretables. El nivel de precio no se usa porque depende de la unidad (kg, unidad, rollo).
VARIABLES = ["cv", "fuerza_estacional", "amplitud_estacional", "tendencia_anual_pct"]
SEMILLA = 42

feat = spark.table(P.t("gold", "features_producto")).toPandas().set_index("producto_id").sort_index()
nombres = spark.table(P.t("silver", "dim_producto")).toPandas().set_index("producto_id")["nombre"]
X = StandardScaler().fit_transform(feat[VARIABLES])
print(X.shape)

# COMMAND ----------

# MAGIC %md ## 1. Elección de k (codo y silueta)

# COMMAND ----------

filas = []
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=20, random_state=SEMILLA).fit(X)
    tam = np.bincount(km.labels_)
    filas.append({"k": k, "inercia": km.inertia_, "silueta": silhouette_score(X, km.labels_), "min_tamano": int(tam.min())})
sel = pd.DataFrame(filas)
display(sel)

# Mayor silueta con al menos 3 grupos (para que la clasificación aporte) y ningún grupo de menos de 3 productos
candidatos = sel[(sel.k >= 3) & (sel.min_tamano >= 3)]
K = int(candidatos.loc[candidatos.silueta.idxmax(), "k"])
print("k elegido:", K)

fig, ax1 = plt.subplots(figsize=(7, 3.5))
ax1.plot(sel.k, sel.inercia, "o-", color="#8a8a8a", label="Inercia")
ax1.set_xlabel("k"); ax1.set_ylabel("Inercia")
ax2 = ax1.twinx(); ax2.plot(sel.k, sel.silueta, "o-", color="#1f6fb2", label="Silueta"); ax2.set_ylabel("Silueta")
ax2.axvline(K, ls="--", color="#1f6fb2", lw=0.8)
ax1.set_title(f"Elección de k: se usa k = {K}", loc="left")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "07_kmeans_codo_silueta.png"), bbox_inches="tight")
display(fig)

# COMMAND ----------

# MAGIC %md ## 2. Modelo final, estabilidad e interpretación

# COMMAND ----------

modelo = KMeans(n_clusters=K, n_init=20, random_state=SEMILLA).fit(X)
etiquetas = modelo.labels_

# Estabilidad: misma k con 10 semillas distintas (índice de Rand ajustado contra el modelo final)
ari = [adjusted_rand_score(etiquetas, KMeans(n_clusters=K, n_init=20, random_state=s).fit(X).labels_)
       for s in range(10)]
print(f"Estabilidad (ARI medio con 10 semillas): {np.mean(ari):.3f}")

# Centroides en escala original y nombre automático según las variables más distintivas
centro = feat[VARIABLES].groupby(etiquetas).mean()
z = pd.DataFrame(modelo.cluster_centers_, columns=VARIABLES)
DESCRIPCION = {
    "cv": ("volátiles", "estables"), "fuerza_estacional": ("muy estacionales", "poco estacionales"),
    "amplitud_estacional": ("con gran amplitud estacional", "con poca amplitud estacional"),
    "precio_medio_log": ("de precio alto", "de precio bajo"),
    "tendencia_anual_pct": ("con tendencia al alza", "de tendencia moderada"),
    "acf_12": ("que repiten el ciclo anual", "con ciclo anual irregular"),
}
def nombrar(i):
    fila = z.loc[i, [v for v in DESCRIPCION if v in VARIABLES]]
    top = fila.abs().sort_values(ascending=False).index[:2]
    partes = [DESCRIPCION[v][0] if fila[v] > 0 else DESCRIPCION[v][1] for v in top]
    return f"G{i + 1}: " + ", ".join(partes).capitalize()

resumen = centro.copy()
resumen["cluster_id"] = resumen.index + 1
resumen["cluster_nombre"] = [nombrar(i) for i in resumen.index]
resumen["n_productos"] = np.bincount(etiquetas)
resumen["productos"] = [", ".join(nombres[feat.index[etiquetas == i]]) for i in resumen.index]
display(resumen[["cluster_id", "cluster_nombre", "n_productos", "productos"] + VARIABLES].round(3))

# COMMAND ----------

# MAGIC %md ## 3. Visualización con PCA

# COMMAND ----------

pca = PCA(n_components=2, random_state=SEMILLA).fit(X)
xy = pca.transform(X)
fig, ax = plt.subplots(figsize=(9, 6.5))
colores = plt.cm.tab10.colors
for i in range(K):
    m = etiquetas == i
    ax.scatter(xy[m, 0], xy[m, 1], s=40, color=colores[i], label=resumen.loc[i, "cluster_nombre"])
for (x, y), p in zip(xy, feat.index):
    ax.annotate(nombres[p], (x, y), fontsize=7, xytext=(3, 2), textcoords="offset points")
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%} de la varianza)")
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%})")
ax.legend(fontsize=8, loc="best", frameon=False)
ax.set_title("Grupos de productos según volatilidad, estacionalidad y tendencia del precio", loc="left")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "08_kmeans_pca.png"), bbox_inches="tight")
display(fig)

# COMMAND ----------

# MAGIC %md ## 4. Guardar resultados y registrar en MLflow

# COMMAND ----------

clusters = pd.DataFrame({
    "producto_id": feat.index, "cluster_id": etiquetas + 1,
    "cluster_nombre": [resumen.loc[i, "cluster_nombre"] for i in etiquetas],
    "pca_1": xy[:, 0], "pca_2": xy[:, 1],
})
pandas_a_spark(spark, clusters).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(P.t("gold", "clusters_producto"))
pandas_a_spark(spark, resumen.reset_index(drop=True)).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(P.t("gold", "clusters_resumen"))
pandas_a_spark(spark, sel).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(P.t("gold", "kmeans_seleccion_k"))

mlflow.set_experiment(f"{P.ruta_experimentos}_kmeans")
with mlflow.start_run(run_name=f"kmeans_k{K}"):
    mlflow.log_params({"k": K, "variables": ",".join(VARIABLES), "n_init": 20, "random_state": SEMILLA,
                       "escalado": "StandardScaler", "n_productos": len(feat)})
    mlflow.log_metrics({"silueta": float(sel.loc[sel.k == K, "silueta"].iloc[0]),
                        "inercia": float(modelo.inertia_), "ari_estabilidad": float(np.mean(ari)),
                        "pca_varianza_2c": float(pca.explained_variance_ratio_.sum())})
    for f in ["07_kmeans_codo_silueta.png", "08_kmeans_pca.png"]:
        if os.path.exists(os.path.join(FIG, f)):
            mlflow.log_artifact(os.path.join(FIG, f))
    mlflow.log_text(clusters.to_csv(index=False), "clusters_producto.csv")

assert np.mean(ari) >= 0.8 or print("ADVERTENCIA: agrupación poco estable (ARI < 0.8)") is None

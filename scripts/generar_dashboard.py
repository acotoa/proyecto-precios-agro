"""Genera dashboard/proyeccion_precios.lvdash.json (AI/BI Dashboard de Databricks).

Uso: python scripts/generar_dashboard.py [catalogo]
El archivo se importa en Databricks: Dashboards -> Create -> Import dashboard from file,
o se despliega con `databricks bundle deploy` (ver databricks.yml).
"""
import json
import sys
from pathlib import Path

CAT = sys.argv[1] if len(sys.argv) > 1 else "precios_agro"
G = f"{CAT}.gold"
DEFAULT = "Cebolla seca"

param = [{"displayName": "producto", "keyword": "producto", "dataType": "STRING",
          "defaultSelection": {"values": {"dataType": "STRING", "values": [{"value": DEFAULT}]}}}]


def ds(nombre, titulo, sql, con_param=True):
    d = {"name": nombre, "displayName": titulo, "queryLines": [l + "\n" for l in sql.strip().splitlines()]}
    if con_param:
        d["parameters"] = param
    return d


datasets = [
    ds("ds_productos", "Productos", f"SELECT DISTINCT nombre FROM {G}.v_dashboard_producto ORDER BY nombre", False),
    ds("ds_serie", "Serie del producto", f"""
SELECT mes,
       CASE WHEN tipo = 'Histórico' THEN precio END AS historico,
       CASE WHEN tipo = 'Proyección' THEN precio END AS proyeccion,
       li_95 AS minimo_95, ls_95 AS maximo_95
FROM {G}.v_dashboard_serie
WHERE nombre = :producto
UNION ALL
-- último mes real repetido como inicio de la proyección, para que las líneas se unan
SELECT mes, NULL, precio, precio, precio
FROM {G}.v_dashboard_serie
WHERE nombre = :producto AND tipo = 'Histórico'
  AND mes = (SELECT max(mes) FROM {G}.v_dashboard_serie WHERE nombre = :producto AND tipo = 'Histórico')
"""),
    ds("ds_ficha", "Ficha del producto", f"""
SELECT nombre, unidad_std, cluster_nombre, modelo, mape, mase, confiable,
       ROUND(ultimo_precio) AS ultimo_precio, ROUND(proyeccion_mes_1) AS proyeccion_mes_1,
       variacion_mes_1_pct,
       CASE WHEN confiable THEN 'Modelo confiable: supera al pronóstico ingenuo (MASE < 1)'
            ELSE 'Atención: el modelo no supera al pronóstico ingenuo para este producto' END AS aviso
FROM {G}.v_dashboard_producto
WHERE nombre = :producto
"""),
    ds("ds_estacional", "Índice estacional", f"""
SELECT i.mes,
       concat(lpad(CAST(i.mes AS STRING), 2, '0'), ' ',
              element_at(array('Ene','Feb','Mar','Abr','May','Jun','Jul','Ago','Set','Oct','Nov','Dic'), i.mes)) AS mes_nombre,
       i.indice
FROM {G}.indice_estacional i
JOIN {G}.v_dashboard_producto p ON p.producto_id = i.producto_id
WHERE p.nombre = :producto
"""),
    ds("ds_panorama", "Panorama", f"""
SELECT nombre, categoria, cluster_nombre, pca_1, pca_2, modelo, mape, mase, confiable,
       fuerza_estacional, tendencia_anual_pct
FROM {G}.v_dashboard_producto
""", False),
]


def q(dataset, campos):
    return [{"name": "main_query", "query": {"datasetName": dataset, "fields": campos, "disaggregated": True}}]


def f(nombre, expr=None):
    return {"name": nombre, "expression": expr or f"`{nombre}`"}


def counter(nombre, dataset, campo, titulo, x, y, w=2, h=3):
    return {"widget": {"name": nombre, "queries": q(dataset, [f(campo)]),
                       "spec": {"version": 2, "widgetType": "counter",
                                "encodings": {"value": {"fieldName": campo, "displayName": titulo}},
                                "frame": {"showTitle": True, "title": titulo}}},
            "position": {"x": x, "y": y, "width": w, "height": h}}


def texto(nombre, md, x, y, w, h):
    return {"widget": {"name": nombre, "multilineTextboxSpec": {"lines": [md]}},
            "position": {"x": x, "y": y, "width": w, "height": h}}


filtro = {"widget": {"name": "filtro_producto", "queries": [
    {"name": f"param_{d['name']}", "query": {"datasetName": d["name"],
                                             "parameters": [{"name": "producto", "keyword": "producto"}],
                                             "disaggregated": False}}
    for d in datasets if "parameters" in d] + [
    {"name": "valores", "query": {"datasetName": "ds_productos", "fields": [f("nombre")], "disaggregated": False}}],
    "spec": {"version": 2, "widgetType": "filter-single-select",
             "encodings": {"fields": [{"parameterName": "producto", "queryName": f"param_{d['name']}"}
                                      for d in datasets if "parameters" in d] +
                                     [{"fieldName": "nombre", "displayName": "Producto", "queryName": "valores"}]},
             "frame": {"showTitle": True, "title": "Producto"}}},
    "position": {"x": 0, "y": 2, "width": 2, "height": 2}}

linea = {"widget": {"name": "serie", "queries": q("ds_serie", [
    f("mes"), f("historico"), f("proyeccion"), f("minimo_95"), f("maximo_95")]),
    "spec": {"version": 3, "widgetType": "line", "encodings": {
        "x": {"fieldName": "mes", "scale": {"type": "temporal"}, "displayName": "Mes"},
        "y": {"scale": {"type": "quantitative"}, "fields": [
            {"fieldName": "historico", "displayName": "Histórico"},
            {"fieldName": "proyeccion", "displayName": "Proyección"},
            {"fieldName": "minimo_95", "displayName": "Mínimo (IC 95 %)"},
            {"fieldName": "maximo_95", "displayName": "Máximo (IC 95 %)"}]}},
        "frame": {"showTitle": True, "title": "Precio mensual (₡): histórico 2012-2021 y proyección a 12 meses"}}},
    "position": {"x": 0, "y": 7, "width": 6, "height": 8}}

barras = {"widget": {"name": "estacional", "queries": q("ds_estacional", [f("mes_nombre"), f("indice")]),
                     "spec": {"version": 3, "widgetType": "bar", "encodings": {
                         "x": {"fieldName": "mes_nombre", "scale": {"type": "categorical"}, "displayName": "Mes"},
                         "y": {"fieldName": "indice", "scale": {"type": "quantitative"},
                               "displayName": "Índice (1 = promedio del año)"}},
                              "frame": {"showTitle": True,
                                        "title": "Meses caros (> 1) y baratos (< 1) según el patrón 2012-2021"}}},
          "position": {"x": 0, "y": 15, "width": 3, "height": 6}}

aviso = {"widget": {"name": "aviso", "queries": q("ds_ficha", [f("aviso")]),
                    "spec": {"version": 2, "widgetType": "counter",
                             "encodings": {"value": {"fieldName": "aviso", "displayName": "Confiabilidad"}},
                             "frame": {"showTitle": True, "title": "Confiabilidad del modelo"}}},
         "position": {"x": 3, "y": 15, "width": 3, "height": 3}}

grupo = {"widget": {"name": "grupo", "queries": q("ds_ficha", [f("cluster_nombre")]),
                    "spec": {"version": 2, "widgetType": "counter",
                             "encodings": {"value": {"fieldName": "cluster_nombre", "displayName": "Grupo"}},
                             "frame": {"showTitle": True, "title": "Grupo (K-Means)"}}},
         "position": {"x": 3, "y": 18, "width": 3, "height": 3}}

pagina1 = {"name": "consulta", "displayName": "Consulta por producto", "pageType": "PAGE_TYPE_CANVAS", "layout": [
    texto("titulo", "# Proyección de precios en ferias del agricultor\nPrecios sugeridos del CNP (2012-2021) · "
          "modelos SARIMA/SARIMAX · proyección may 2021 – abr 2022", 0, 0, 6, 2),
    filtro,
    counter("ultimo", "ds_ficha", "ultimo_precio", "Último precio (abr 2021, ₡)", 2, 2),
    counter("proximo", "ds_ficha", "proyeccion_mes_1", "Proyección may 2021 (₡)", 4, 2),
    counter("variacion", "ds_ficha", "variacion_mes_1_pct", "Variación esperada (%)", 0, 4),
    counter("mape", "ds_ficha", "mape", "Error del modelo (MAPE %)", 2, 4),
    counter("modelo", "ds_ficha", "modelo", "Modelo", 4, 4),
    linea, barras, aviso, grupo,
]}

disp = {"widget": {"name": "pca", "queries": q("ds_panorama", [f("pca_1"), f("pca_2"), f("cluster_nombre"), f("nombre")]),
                   "spec": {"version": 3, "widgetType": "scatter", "encodings": {
                       "x": {"fieldName": "pca_1", "scale": {"type": "quantitative"}, "displayName": "Componente 1"},
                       "y": {"fieldName": "pca_2", "scale": {"type": "quantitative"}, "displayName": "Componente 2"},
                       "color": {"fieldName": "cluster_nombre", "scale": {"type": "categorical"}, "displayName": "Grupo"}},
                            "frame": {"showTitle": True, "title": "Grupos de productos (K-Means sobre volatilidad, estacionalidad y tendencia)"}}},
        "position": {"x": 0, "y": 0, "width": 6, "height": 8}}

mape_bar = {"widget": {"name": "mape_productos", "queries": q("ds_panorama", [f("nombre"), f("mape"), f("cluster_nombre")]),
                       "spec": {"version": 3, "widgetType": "bar", "encodings": {
                           "x": {"fieldName": "mape", "scale": {"type": "quantitative"}, "displayName": "MAPE (%)"},
                           "y": {"fieldName": "nombre", "scale": {"type": "categorical", "sort": {"by": "x-reversed"}},
                                 "displayName": "Producto"},
                           "color": {"fieldName": "cluster_nombre", "scale": {"type": "categorical"}, "displayName": "Grupo"}},
                                "frame": {"showTitle": True, "title": "Error de proyección por producto (may 2020 – abr 2021)"}}},
            "position": {"x": 0, "y": 8, "width": 6, "height": 10}}

pagina2 = {"name": "panorama", "displayName": "Panorama", "pageType": "PAGE_TYPE_CANVAS", "layout": [disp, mape_bar]}

salida = Path(__file__).resolve().parents[1] / "dashboard" / "proyeccion_precios.lvdash.json"
salida.write_text(json.dumps({"datasets": datasets, "pages": [pagina1, pagina2]}, ensure_ascii=False, indent=2),
                  encoding="utf-8")
print("Escrito", salida)

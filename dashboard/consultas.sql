-- Consultas (datasets) del dashboard AI/BI "Proyección de precios en ferias".
-- Reemplazar precios_agro por el catálogo usado si es otro.
-- Parámetro :producto = nombre del producto (p. ej. 'Cebolla seca').

-- ds_productos: lista para el filtro
SELECT DISTINCT nombre FROM precios_agro.gold.v_dashboard_producto ORDER BY nombre;

-- ds_serie: histórico y proyección del producto elegido
SELECT mes, tipo, precio, li_95, ls_95, li_80, ls_80, unidad_std
FROM precios_agro.gold.v_dashboard_serie
WHERE nombre = :producto
ORDER BY mes;

-- ds_ficha: tarjetas del producto elegido
SELECT nombre, unidad_std, cluster_nombre, modelo, orden, exogenas, mape, mase, confiable,
       ultimo_precio, proyeccion_mes_1, variacion_mes_1_pct, mes_pico, mes_valle, fuerza_estacional,
       CASE WHEN confiable THEN 'El modelo supera al pronóstico ingenuo'
            ELSE 'Atención: el modelo no supera al pronóstico ingenuo para este producto' END AS aviso
FROM precios_agro.gold.v_dashboard_producto
WHERE nombre = :producto;

-- ds_estacional: índice estacional por mes del producto elegido
SELECT i.mes,
       element_at(array('Ene','Feb','Mar','Abr','May','Jun','Jul','Ago','Set','Oct','Nov','Dic'), i.mes) AS mes_nombre,
       i.indice
FROM precios_agro.gold.indice_estacional i
JOIN precios_agro.gold.v_dashboard_producto p ON p.producto_id = i.producto_id
WHERE p.nombre = :producto
ORDER BY i.mes;

-- ds_tabla_proyeccion: los 12 meses proyectados
SELECT date_format(mes, 'yyyy-MM') AS mes, ROUND(precio) AS proyeccion, ROUND(li_80) AS minimo_80,
       ROUND(ls_80) AS maximo_80, ROUND(li_95) AS minimo_95, ROUND(ls_95) AS maximo_95
FROM precios_agro.gold.v_dashboard_serie
WHERE nombre = :producto AND tipo = 'Proyección'
ORDER BY mes;

-- ds_panorama: todos los productos (página Panorama)
SELECT nombre, categoria, cluster_nombre, pca_1, pca_2, modelo, mape, mase, confiable,
       fuerza_estacional, tendencia_anual_pct
FROM precios_agro.gold.v_dashboard_producto;

-- ds_resumen_modelos: error por modelo y corte
SELECT corte, modelo, productos, mape_mediano, mase_mediano, cobertura_95_media
FROM precios_agro.gold.resumen_modelos
ORDER BY corte, modelo;

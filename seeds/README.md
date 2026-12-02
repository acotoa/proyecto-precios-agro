# Archivos semilla

| Archivo | Contenido | Fuente |
| --- | --- | --- |
| `homologacion_productos.csv` | Nombre crudo del boletín → producto, nombre, categoría y nombre equivalente en el PIMA | Elaboración propia |
| `catalogo_unidades.csv` | Unidad cruda → unidad estándar (kg, unidad, rollo, mata, canasta) | Elaboración propia |
| `oni_noaa.csv` | Índice Oceánico de El Niño, 2011-2022; la temporada DJF se asigna a enero, JFM a febrero, etc. | NOAA Climate Prediction Center, tabla ONI v6: https://www.cpc.ncep.noaa.gov/products/analysis_monitoring/enso/oni/v6/ |
| `ipc_mensual.csv` | IPC de Costa Rica (2010 = 100) interpolado a mensual | Banco Mundial, indicador FP.CPI.TOTL (anual); generado con `scripts/preparar_ipc.py` |

Para agregar un producto nuevo de los boletines, añadir una fila en `homologacion_productos.csv`;
el notebook 02 se detiene si encuentra un nombre o unidad sin homologar.

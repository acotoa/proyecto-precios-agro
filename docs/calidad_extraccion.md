# Calidad de la extracción de los boletines del CNP

Los datos de entrada son 470 boletines semanales de **Precios sugeridos ferias del agricultor** del CNP
(7 ene 2012 – 14 may 2021): 182 en Excel (ene 2012 – ago 2015) y 288 en PDF (ago 2015 – may 2021).
Antes de este proyecto existía una versión en CSV (`raw_data`, 467 archivos). Se comparó cada CSV con su
boletín original usando `scripts/validar_raw_vs_originales.py` y se reconstruyó el conjunto con
`scripts/reconstruir_raw.py`. El resultado está en `data/raw_cnp/` y el detalle por boletín en
`data/reconstruccion_log.csv`.

## Problemas encontrados en los CSV anteriores

| Problema | Alcance | Corrección |
| --- | --- | --- |
| Boletines sin CSV | 3 boletines de julio 2018 (26, 27 y 28) | Los dos con texto se extrajeron del PDF; el 28 es una imagen y se transcribió a mano (`data/manual/28_28-07-18.csv`) |
| Productos omitidos | Piña grande: 96 semanas (ene 2017 – dic 2018) · Papa blanca y papa amarilla: 92 semanas (jul 2019 – may 2021) · Aguacate criollo: 22 semanas (2020) · Melón: 19 semanas (2012) | Se agregaron desde el original |
| Decimales truncados | Precios con ,5 en los Excel de 2012-2015 (banano, limón, naranja, plátano: ₡29,5 quedaba en ₡29) | Los boletines en Excel se toman directamente del Excel |
| Precios distintos en PDF con texto | Ninguno: en los productos presentes en ambos, todos los precios coinciden | — |

## Fuente final de cada boletín

| Fuente | Boletines | Regla |
| --- | --- | --- |
| Excel original | 182 | Primera hoja del archivo (las hojas «%» y «¢» son comparativos con la semana anterior) |
| CSV + productos agregados del PDF | 189 | CSV existente + productos que el CSV omitió, si tienen precio en el PDF |
| CSV existente | 98 | Sin diferencias, o PDF sin texto (72 boletines de ago 2015 – ene 2017 son imágenes) |
| Transcripción manual | 1 | Boletín 28 (28 jul 2018), imagen |

**Pendiente de revisión manual:** los 72 boletines en imagen (ago 2015 – ene 2017) no se pudieron comparar
automáticamente; se conservan los valores del CSV anterior.

## Homologación aplicada en la capa Silver

| Caso | Decisión |
| --- | --- |
| BANANO → BANANOCRIOLLO, TOMATE → TOMATEPRIMERA, CHILEDULCE → CHILEDULCEPRIMERA, MANGA → MANGAGRANDE, PIÑA → PIÑAGRANDE | Mismo producto con nombre nuevo desde ene 2017; nunca aparecen juntos en un boletín |
| PAPA (hasta jun 2019) → PAPABLANCA (desde jul 2019) | Se unen como `papa`; papa amarilla queda como producto aparte (serie corta) |
| Apio verde: kg → mata (25 oct 2014) | El tramo en kg se multiplica por 1,097 (mediana de 8 semanas después / antes) |
| Fresa: canasta → kg (13 ene 2018) | El tramo en canastas se multiplica por 4,23 (una canasta ≈ 0,24 kg) |
| KG/KILO, UND/UNIDAD, ROLLO/ROLLITO, MT/MATA, CANAST/CANASTA | Catálogo `seeds/catalogo_unidades.csv` |

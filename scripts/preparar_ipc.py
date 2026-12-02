"""Recorta el IPC del Banco Mundial (FP.CPI.TOTL, anual, todos los países) a Costa Rica y lo lleva a mensual.

Entrada:  data/ipc_banco_mundial/API_FP.CPI.TOTL_DS2_es_csv_v2_15621.csv (descarga de datos.bancomundial.org)
Salidas:  data/ipc_banco_mundial/ipc_cri_anual.csv   (anio, ipc; 2010 = 100)
          seeds/ipc_mensual.csv                       (anio, mes, ipc)

El indicador es ANUAL (promedio del año). Para usarlo en un modelo mensual se ubica cada valor anual
a mediados del año (1 de julio) y se interpola log-linealmente mes a mes. Es una aproximación suave:
capta la tendencia general de precios, no los movimientos de un mes a otro.
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
CARPETA = RAIZ / "data" / "ipc_banco_mundial"
ANIOS = range(2009, 2024)  # un año de margen a cada lado de 2011-2022

wb = pd.read_csv(next(CARPETA.glob("API_FP.CPI.TOTL_*.csv")), skiprows=4)
cri = wb[wb["Country Code"] == "CRI"].iloc[0]
anual = pd.DataFrame({"anio": list(ANIOS), "ipc": [float(cri[str(a)]) for a in ANIOS]})
anual.to_csv(CARPETA / "ipc_cri_anual.csv", index=False)

puntos = pd.Series(np.log(anual.ipc.values), index=pd.to_datetime([f"{a}-07-01" for a in anual.anio]))
meses = pd.date_range("2009-07-01", "2023-07-01", freq="MS")
mensual = np.exp(puntos.reindex(puntos.index.union(meses)).interpolate(method="time").reindex(meses))
out = pd.DataFrame({"anio": meses.year, "mes": meses.month, "ipc": mensual.round(4).values})
out = out[(out.anio >= 2010) & (out.anio <= 2022)]
out.to_csv(RAIZ / "seeds" / "ipc_mensual.csv", index=False)
print(anual.to_string(index=False))
print(len(out), "meses en seeds/ipc_mensual.csv")

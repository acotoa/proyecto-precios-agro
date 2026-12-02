"""Funciones de limpieza por producto (pandas). Se usan desde Spark con applyInPandas."""
from __future__ import annotations

import numpy as np
import pandas as pd


def interpolar_huecos_cortos(s: pd.Series, max_hueco: int) -> tuple[pd.Series, pd.Series]:
    """Interpola linealmente solo los huecos internos de hasta `max_hueco` valores seguidos.

    Devuelve la serie completada y una máscara booleana con los valores imputados.
    Los huecos más largos (p. ej. meses fuera de temporada) quedan nulos.
    """
    nulo = s.isna()
    grupo = (nulo != nulo.shift()).cumsum()
    largo = nulo.groupby(grupo).transform("sum")
    interpolada = s.interpolate(method="linear", limit_area="inside")
    imputar = nulo & (largo <= max_hueco) & interpolada.notna()
    return s.where(~imputar, interpolada), imputar


def marcar_atipicos(s: pd.Series, ventana: int = 9, k: float = 4.0, min_rel: float = 0.25) -> pd.Series:
    """Filtro de Hampel: marca valores a más de k desviaciones absolutas medianas de la mediana móvil.

    `min_rel` exige además que la diferencia supere ese % de la mediana, para no marcar
    movimientos pequeños en series que pasan muchas semanas con el mismo precio.
    """
    mediana = s.rolling(ventana, center=True, min_periods=3).median()
    desvio = (s - mediana).abs()
    mad = desvio.rolling(ventana, center=True, min_periods=3).median()
    escala = 1.4826 * mad
    return ((desvio > k * escala) & (escala > 0) & (desvio > min_rel * mediana)).fillna(False)


def completar_producto_semanal(pdf: pd.DataFrame, max_hueco: int = 3) -> pd.DataFrame:
    """Recibe UN producto con todas las semanas del calendario (precio nulo si no hubo dato).

    Agrega: precio (completado), es_imputado, es_atipico.
    """
    pdf = pdf.sort_values("semana").copy()
    original = pdf["precio"].astype(float)
    completada, imputado = interpolar_huecos_cortos(original, max_hueco)
    pdf["es_atipico"] = marcar_atipicos(original).values
    pdf["precio"] = completada.round(2).values
    pdf["es_imputado"] = imputado.values
    return pdf


def factor_cambio_unidad(pdf: pd.DataFrame, semanas: int = 8) -> dict | None:
    """Para un producto cuya unidad cambió en el tiempo, estima el factor de conversión.

    factor = mediana(precio en las `semanas` posteriores al cambio) / mediana(precio en las anteriores)
    Se usa para expresar el tramo viejo en la unidad nueva (la última usada).
    Devuelve None si el producto tiene una sola unidad.
    """
    pdf = pdf.dropna(subset=["unidad_std"]).sort_values("semana")
    if pdf["unidad_std"].nunique() <= 1:
        return None
    unidad_final = pdf["unidad_std"].iloc[-1]
    es_final = pdf["unidad_std"] == unidad_final
    fecha_cambio = pdf.loc[es_final, "semana"].min()
    antes = pdf[(pdf["semana"] < fecha_cambio) & ~es_final]["precio"].dropna().tail(semanas)
    despues = pdf[(pdf["semana"] >= fecha_cambio) & es_final]["precio"].dropna().head(semanas)
    if len(antes) < 3 or len(despues) < 3:
        return None
    return {
        "unidad_anterior": pdf.loc[~es_final, "unidad_std"].iloc[-1],
        "unidad_std": unidad_final,
        "fecha_cambio": fecha_cambio,
        "factor_conversion": float(np.median(despues) / np.median(antes)),
        "mediana_antes": float(np.median(antes)),
        "mediana_despues": float(np.median(despues)),
    }

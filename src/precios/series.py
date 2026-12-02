"""Análisis de series mensuales: STL, estacionariedad y variables por producto."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf, adfuller, kpss

MESES = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Set", "Oct", "Nov", "Dic"]


def serie_continua(pdf: pd.DataFrame, col: str = "log_precio", max_hueco: int = 3) -> pd.Series:
    """Serie mensual con frecuencia MS; interpola huecos internos de hasta `max_hueco` meses."""
    y = pdf.sort_values("mes").set_index("mes")[col].astype(float)
    y.index = pd.DatetimeIndex(y.index)
    y = y.asfreq("MS")
    return y.interpolate(limit=max_hueco, limit_area="inside")


def descomponer(y: pd.Series):
    """STL robusta con periodo 12 sobre la serie (en logaritmo)."""
    return STL(y.dropna(), period=12, robust=True).fit()


def fuerza_estacional(res) -> float:
    """F_s = max(0, 1 - Var(R) / Var(S + R))  (Wang, Smith y Hyndman, 2006)."""
    return float(max(0.0, 1 - np.var(res.resid) / np.var(res.seasonal + res.resid)))


def fuerza_tendencia(res) -> float:
    return float(max(0.0, 1 - np.var(res.resid) / np.var(res.trend + res.resid)))


def indice_estacional(res) -> pd.Series:
    """Índice multiplicativo por mes (promedio 1): exp del componente estacional promediado por mes."""
    s = res.seasonal.groupby(res.seasonal.index.month).mean()
    idx = np.exp(s)
    return idx / idx.mean()


def _pruebas(y: pd.Series) -> tuple[float, float]:
    y = y.dropna()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p_adf = adfuller(y, autolag="AIC")[1]
        p_kpss = kpss(y, regression="c", nlags="auto")[1]
    return float(p_adf), float(p_kpss)


def sugerir_diferencias(y: pd.Series, fs: float) -> dict:
    """Elige D por fuerza estacional (D = 1 si F_s >= 0.64, regla de Hyndman) y d con ADF + KPSS.

    d = 0 si la serie (ya con diferencia estacional, si aplica) es estacionaria según ambas pruebas:
    ADF rechaza raíz unitaria (p < 0.05) y KPSS no rechaza estacionariedad (p > 0.05).
    """
    D = 1 if fs >= 0.64 else 0
    base = y.diff(12) if D else y
    p_adf, p_kpss = _pruebas(base)
    d = 0 if (p_adf < 0.05 and p_kpss > 0.05) else 1
    p_adf_d1, p_kpss_d1 = _pruebas(base.diff()) if d else (np.nan, np.nan)
    return {"d": d, "D": D, "p_adf": p_adf, "p_kpss": p_kpss, "p_adf_d1": p_adf_d1, "p_kpss_d1": p_kpss_d1}


def variables_producto(pdf: pd.DataFrame) -> pd.DataFrame:
    """Una fila por producto con las variables para K-Means y el diagnóstico de la serie."""
    prod = pdf["producto_id"].iloc[0]
    y = serie_continua(pdf)
    precio = np.exp(y)
    res = descomponer(y)
    fs = fuerza_estacional(res)
    idx = indice_estacional(res)
    mes_pico = int(idx.idxmax())
    t = np.arange(len(y.dropna())) / 12.0
    pendiente = np.polyfit(t, y.dropna().values, 1)[0]
    sin_tend = (y - res.trend).dropna()
    fila = {
        "producto_id": prod,
        "precio_medio": float(precio.mean()),
        "precio_medio_log": float(y.mean()),
        "cv": float(precio.std() / precio.mean()),
        "fuerza_estacional": fs,
        "fuerza_tendencia": fuerza_tendencia(res),
        "amplitud_estacional": float(idx.max() - idx.min()),
        "mes_pico": mes_pico,
        "mes_valle": int(idx.idxmin()),
        "mes_pico_sin": float(np.sin(2 * np.pi * mes_pico / 12)),
        "mes_pico_cos": float(np.cos(2 * np.pi * mes_pico / 12)),
        "tendencia_anual_pct": float((np.exp(pendiente) - 1) * 100),
        "acf_12": float(acf(sin_tend, nlags=12, fft=False)[12]),
    }
    dif = sugerir_diferencias(y, fs)
    # Spark no distingue mayúsculas en nombres de columna: d y D se guardan como d_reg y d_est
    dif["d_reg"], dif["d_est"] = dif.pop("d"), dif.pop("D")
    fila.update(dif)
    for m in range(1, 13):
        fila[f"ie_{m:02d}"] = float(idx.get(m, np.nan))
    return pd.DataFrame([fila])

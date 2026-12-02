"""SARIMA / SARIMAX por producto, métricas y variables exógenas."""
from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
from dateutil.easter import easter
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.statespace.sarimax import SARIMAX


# ----------------------------------------------------------------------------- exógenas
def semana_santa_mensual(meses: pd.DatetimeIndex) -> pd.Series:
    """Fracción de los 7 días de Semana Santa (Domingo de Ramos a Sábado Santo) que cae en cada mes."""
    valores = []
    for m in meses:
        pascua = pd.Timestamp(easter(m.year))
        dias = pd.date_range(pascua - pd.Timedelta(days=7), pascua - pd.Timedelta(days=1))
        valores.append(float(((dias.year == m.year) & (dias.month == m.month)).sum()) / 7.0)
    return pd.Series(valores, index=meses, name="semana_santa")


# ----------------------------------------------------------------------------- ajuste
def rejilla(d: int, D: int, max_pq: int = 2, max_PQ: int = 1):
    for p, q, P, Q in itertools.product(range(max_pq + 1), range(max_pq + 1), range(max_PQ + 1), range(max_PQ + 1)):
        yield (p, d, q), (P, D, Q, 12)


def ajustar(y: pd.Series, orden, orden_est, exog=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        modelo = SARIMAX(y, exog=exog, order=orden, seasonal_order=orden_est)
        return modelo.fit(disp=False, maxiter=200)


def mejor_sarima(y: pd.Series, d: int, D: int, exog=None, max_pq: int = 2, max_PQ: int = 1):
    """Busca en la rejilla el modelo de menor AICc que converge. Devuelve (orden, orden_est, resultado, n_probados)."""
    mejor, probados = None, 0
    for orden, orden_est in rejilla(d, D, max_pq, max_PQ):
        try:
            res = ajustar(y, orden, orden_est, exog)
        except Exception:
            continue
        probados += 1
        if not res.mle_retvals.get("converged", True) or not np.isfinite(res.aicc):
            continue
        if mejor is None or res.aicc < mejor[2].aicc - 1e-9:
            mejor = (orden, orden_est, res)
    if mejor is None:
        raise RuntimeError("Ningún modelo de la rejilla convergió")
    return (*mejor, probados)


def ljung_box(res, d: int, D: int) -> tuple[float, float]:
    resid = res.resid.iloc[d + 12 * D:]
    lb = acorr_ljungbox(resid.dropna(), lags=[12, 24], return_df=True)
    return float(lb["lb_pvalue"].iloc[0]), float(lb["lb_pvalue"].iloc[1])


def pronostico(res, pasos: int, exog_futuro=None) -> pd.DataFrame:
    """Pronóstico en colones con intervalos de 80 % y 95 %.

    La media se corrige por sesgo de la transformación log: exp(mu + se^2 / 2).
    Los intervalos son exp de los límites en logaritmo (cuantiles, no necesitan corrección).
    """
    fc = res.get_forecast(pasos, exog=exog_futuro)
    mu, se = fc.predicted_mean, fc.se_mean
    ci95 = fc.conf_int(alpha=0.05)
    ci80 = fc.conf_int(alpha=0.20)
    return pd.DataFrame({
        "mes": mu.index,
        "pred": np.exp(mu + se ** 2 / 2).values,
        "li_80": np.exp(ci80.iloc[:, 0]).values, "ls_80": np.exp(ci80.iloc[:, 1]).values,
        "li_95": np.exp(ci95.iloc[:, 0]).values, "ls_95": np.exp(ci95.iloc[:, 1]).values,
    })


# ----------------------------------------------------------------------------- métricas
def metricas(real, pred, li_95, ls_95, train_real, s: int = 12) -> dict:
    real, pred = np.asarray(real, float), np.asarray(pred, float)
    err = real - pred
    tr = np.asarray(train_real, float)
    tr = tr[~np.isnan(tr)]
    # Escala del MASE: error medio del ingenuo estacional (y_t - y_{t-12}) dentro del entrenamiento
    escala = np.mean(np.abs(tr[s:] - tr[:-s]))
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mape": float(np.mean(np.abs(err) / real) * 100),
        "mase": float(np.mean(np.abs(err)) / escala) if escala > 0 else np.nan,
        "cobertura_95": float(np.mean((real >= np.asarray(li_95)) & (real <= np.asarray(ls_95))) * 100),
        "n_test": int(len(real)),
    }

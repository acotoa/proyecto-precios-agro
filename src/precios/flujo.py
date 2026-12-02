"""Funciones por producto para entrenar y evaluar SARIMA / SARIMAX (se llaman con applyInPandas)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .modelos import ajustar, ljung_box, mejor_sarima, pronostico, semana_santa_mensual
from .series import descomponer, fuerza_estacional, serie_continua, sugerir_diferencias

COLUMNAS = ["producto_id", "corte", "modelo", "mes", "real", "pred", "li_80", "ls_80", "li_95", "ls_95",
            "orden", "aicc", "lb_p12", "lb_p24", "d_reg", "d_est", "n_modelos", "exogenas", "coeficientes"]
ESQUEMA = ("producto_id string, corte string, modelo string, mes date, real double, pred double, "
           "li_80 double, ls_80 double, li_95 double, ls_95 double, orden string, aicc double, "
           "lb_p12 double, lb_p24 double, d_reg int, d_est int, n_modelos int, exogenas string, coeficientes string")


def _dividir(pdf: pd.DataFrame, inicio_test: str, horizonte: int = 12):
    y = serie_continua(pdf, "log_precio")
    real = pdf.sort_values("mes").set_index("mes")["precio_promedio"].astype(float)
    real.index = pd.DatetimeIndex(real.index)
    ini = pd.Timestamp(inicio_test)
    fin = ini + pd.DateOffset(months=horizonte)
    train = y[y.index < ini].dropna()
    test_idx = y.index[(y.index >= ini) & (y.index < fin)]
    return y, train, test_idx, real.reindex(test_idx)


def _filas(prod, corte, modelo, fc, real, meta):
    out = fc.copy()
    out["real"] = real.values
    out["producto_id"], out["corte"], out["modelo"] = prod, corte, modelo
    for k, v in meta.items():
        out[k] = v
    out["mes"] = pd.to_datetime(out["mes"]).dt.date
    return out[COLUMNAS]


def sarima_producto_corte(pdf: pd.DataFrame, max_pq: int = 2) -> pd.DataFrame:
    """SARIMA con búsqueda de órdenes + modelo ingenuo estacional, para un producto y un corte."""
    prod, corte, inicio = pdf.producto_id.iloc[0], pdf.corte.iloc[0], pdf.inicio_test.iloc[0]
    y, train, test_idx, real = _dividir(pdf, inicio)
    dif = sugerir_diferencias(train, fuerza_estacional(descomponer(train)))
    d, D = dif["d"], dif["D"]
    orden, orden_est, res, n = mejor_sarima(train, d, D, max_pq=max_pq)
    fc = pronostico(res, len(test_idx))
    fc["mes"] = test_idx
    lb12, lb24 = ljung_box(res, d, D)
    meta = {"orden": json.dumps([list(orden), list(orden_est)]), "aicc": float(res.aicc), "lb_p12": lb12,
            "lb_p24": lb24, "d_reg": d, "d_est": D, "n_modelos": n, "exogenas": "", "coeficientes": ""}
    sarima = _filas(prod, corte, "SARIMA", fc, real, meta)

    # Ingenuo estacional: el precio del mismo mes del año anterior (sin intervalos)
    naive = pd.DataFrame({"mes": test_idx, "pred": np.exp(y.shift(12).reindex(test_idx).values)})
    for c in ["li_80", "ls_80", "li_95", "ls_95"]:
        naive[c] = np.nan
    meta_n = {"orden": "", "aicc": np.nan, "lb_p12": np.nan, "lb_p24": np.nan, "d_reg": 0, "d_est": 1,
              "n_modelos": 0, "exogenas": "", "coeficientes": ""}
    return pd.concat([sarima, _filas(prod, corte, "NAIVE_S", naive, real, meta_n)], ignore_index=True)


# ----------------------------------------------------------------------------- exógenas
EXOGENAS = ["semana_santa", "oni_lag3", "inflacion_ia"]


def tabla_exogenas(oni: pd.DataFrame, ipc: pd.DataFrame, desde="2011-01-01", hasta="2022-12-01") -> pd.DataFrame:
    """Variables mensuales: semana_santa, oni, oni_lag3, ipc, inflacion_ia (variación interanual %)."""
    meses = pd.date_range(desde, hasta, freq="MS")
    t = pd.DataFrame({"mes": meses})
    t["semana_santa"] = semana_santa_mensual(meses).values
    oni = oni.assign(mes=pd.to_datetime(dict(year=oni.anio, month=oni.mes, day=1)))[["mes", "oni"]]
    t = t.merge(oni, on="mes", how="left")
    t["oni_lag3"] = t["oni"].shift(3)
    if len(ipc):
        ipc = ipc.assign(mes=pd.to_datetime(dict(year=ipc.anio, month=ipc.mes, day=1)))[["mes", "ipc"]]
        t = t.merge(ipc, on="mes", how="left")
        t["inflacion_ia"] = (t["ipc"] / t["ipc"].shift(12) - 1) * 100
    else:
        t["ipc"], t["inflacion_ia"] = np.nan, np.nan
    return t


def exogenas_conocidas(ex: pd.DataFrame, indice: pd.DatetimeIndex, origen: pd.Timestamp) -> pd.DataFrame:
    """Valores de las exógenas tal como se conocerían en `origen` (primer mes pronosticado).

    * semana_santa: calendario, siempre conocido.
    * oni_lag3: el ONI de 3 meses antes; si ese mes es posterior al origen, se repite el último ONI conocido.
    * inflacion_ia: si el mes es posterior al origen, se repite la última inflación conocida.
    """
    ex = ex.assign(mes=pd.to_datetime(ex["mes"])).set_index("mes").sort_index()  # el orden importa: "último conocido"
    out = pd.DataFrame(index=indice)
    out["semana_santa"] = ex["semana_santa"].reindex(indice).values
    ultimo_oni = ex["oni"][ex.index < origen].dropna().iloc[-1] if ex["oni"].notna().any() else np.nan
    lag = ex["oni"].reindex(indice - pd.DateOffset(months=3)).values
    conocido = (indice - pd.DateOffset(months=3)) < origen
    out["oni_lag3"] = np.where(conocido, lag, ultimo_oni)
    if ex["inflacion_ia"].notna().any():
        ult_inf = ex["inflacion_ia"][ex.index < origen].dropna()
        ult_inf = ult_inf.iloc[-1] if len(ult_inf) else np.nan
        out["inflacion_ia"] = np.where(indice < origen, ex["inflacion_ia"].reindex(indice).values, ult_inf)
    else:
        out["inflacion_ia"] = np.nan
    return out


def seleccionar_exogenas(y, orden, orden_est, X, p_max: float = 0.10):
    """Eliminación hacia atrás: quita una a una las variables con p-valor > p_max."""
    cols = [c for c in X.columns if X[c].notna().all() and X[c].std() > 0]
    while cols:
        res = ajustar(y, orden, orden_est, X[cols])
        p = res.pvalues[cols]
        if p.max() <= p_max:
            return cols, res
        cols.remove(p.idxmax())
    return [], None


def sarimax_producto_corte(pdf: pd.DataFrame, ex: pd.DataFrame, ordenes: dict) -> pd.DataFrame:
    """SARIMAX con el orden ganador de SARIMA para ese producto y corte, más exógenas seleccionadas."""
    prod, corte, inicio = pdf.producto_id.iloc[0], pdf.corte.iloc[0], pdf.inicio_test.iloc[0]
    if (prod, corte) not in ordenes:
        return pd.DataFrame(columns=COLUMNAS)
    orden, orden_est = (tuple(o) for o in json.loads(ordenes[(prod, corte)]))
    y, train, test_idx, real = _dividir(pdf, inicio)
    origen = pd.Timestamp(inicio)
    X_train = exogenas_conocidas(ex, train.index, origen)
    X_test = exogenas_conocidas(ex, test_idx, origen)
    # Estandarizar con las estadísticas del entrenamiento (semana_santa ya está entre 0 y 1)
    for c in ["oni_lag3", "inflacion_ia"]:
        mu, sd = X_train[c].mean(), X_train[c].std()
        if sd and np.isfinite(sd):
            X_train[c], X_test[c] = (X_train[c] - mu) / sd, (X_test[c] - mu) / sd
    cols, res = seleccionar_exogenas(train, orden, orden_est, X_train)
    if not cols:
        return pd.DataFrame(columns=COLUMNAS)
    fc = pronostico(res, len(test_idx), X_test[cols])
    fc["mes"] = test_idx
    lb12, lb24 = ljung_box(res, orden[1], orden_est[1])
    coef = {c: {"coef": float(res.params[c]), "p_valor": float(res.pvalues[c])} for c in cols}
    meta = {"orden": json.dumps([list(orden), list(orden_est)]), "aicc": float(res.aicc), "lb_p12": lb12,
            "lb_p24": lb24, "d_reg": orden[1], "d_est": orden_est[1], "n_modelos": 1,
            "exogenas": ",".join(cols), "coeficientes": json.dumps(coef)}
    return _filas(prod, corte, "SARIMAX", fc, real, meta)

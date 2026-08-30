"""
models.py
=========
Отбор спецификации (перебор с фильтрами), финальная HAC-модель, SARIMAX-эксперимент

"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tsa.statespace.sarimax import SARIMAX

from .diagnostics import fit_hac


def parse_sign(colname: str, expected: dict[str, int]) -> int:
    """Достаёт ожидаемый знак по имени колонки вида 'real_gdp__yoy|s+2'."""
    return expected[colname.split("|")[0]]


def search_models(
    y: pd.Series, design: pd.DataFrame, expected: dict[str, int],
    max_k: int = 2, p_threshold: float = 0.05, vif_threshold: float = 5.0,
    hac_lags: int = 3,
) -> pd.DataFrame:
    """Полный перебор комбинаций регрессоров с тремя обязательными фильтрами.

    Модель отбрасывается при нарушении любого из трех условий:
      1. знак каждого коэффициента совпадает с экономически ожидаемым;
      2. значимость каждого коэффициента на уровне p_threshold по HAC-ошибкам;
      3. VIF < vif_threshold (нет мультиколлинеарности).
    """
    data = pd.concat([y.rename("y"), design], axis=1).dropna()
    results = []

    for k in range(1, max_k + 1):
        for combo in itertools.combinations(design.columns, k):
            combo = list(combo)
            model = fit_hac(data["y"], data[combo], maxlags=hac_lags)

            if not all(np.sign(model.params[c]) == parse_sign(c, expected) for c in combo):
                continue
            if (model.pvalues[1:] > p_threshold).any():
                continue
            max_vif = 1.0
            if k > 1:
                Xc = sm.add_constant(data[combo])
                max_vif = max(variance_inflation_factor(Xc.values, i + 1) for i in range(k))
                if max_vif > vif_threshold:
                    continue

            results.append({
                "vars": " + ".join(combo), "k": k,
                "adj_R2": round(model.rsquared_adj, 3), "AIC": round(model.aic, 2),
                "max_p_HAC": round(model.pvalues[1:].max(), 4),
                "max_VIF": round(max_vif, 2), "cols": combo,
            })

    if not results:
        return pd.DataFrame(columns=["vars", "k", "adj_R2", "AIC", "max_p_HAC", "max_VIF", "cols"])
    return pd.DataFrame(results).sort_values("adj_R2", ascending=False).reset_index(drop=True)


def spec_table(model, cols: list[str]) -> pd.DataFrame:
    """Итоговая спецификация модели в виде таблицы """
    idx = ["const"] + cols
    return pd.DataFrame({
        "переменная": idx,
        "коэффициент": [round(model.params[c], 5) for c in idx],
        "std_err_HAC": [round(model.bse[c], 5) for c in idx],
        "z": [round(model.tvalues[c], 2) for c in idx],
        "p_value": [round(model.pvalues[c], 4) for c in idx],
        "CI_low": [round(model.conf_int().loc[c, 0], 5) for c in idx],
        "CI_high": [round(model.conf_int().loc[c, 1], 5) for c in idx],
    })


def fit_sarimax(y: pd.Series, exog: pd.DataFrame, order: tuple[int, int, int]):
    """Обучает SARIMAX(order) с экзогенными регрессорами и константой.

    Используется как эксперимент против основной HAC-модели
    """
    mod = SARIMAX(
        y, exog=exog, order=order, trend="c",
        enforce_stationarity=False, enforce_invertibility=False,
    )
    return mod.fit(disp=False, maxiter=500)

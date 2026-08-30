"""
diagnostics.py
==============
Стационарность рядов, диагностика остатков регрессии, HAC-оценивание

"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.regression.linear_model import RegressionResultsWrapper
from statsmodels.stats.diagnostic import (
    acorr_breusch_godfrey, acorr_ljungbox, het_breuschpagan,
)
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson, jarque_bera
from statsmodels.tsa.stattools import adfuller, kpss

warnings.filterwarnings("ignore")


def adf_kpss(s: pd.Series, regression: str = "c") -> dict:
    """ADF + KPSS для одного ряда.

    Тесты используются в паре, потому что у них ПРОТИВОПОЛОЖНЫЕ нулевые гипотезы:
        ADF : H0 - единичный корень (ряд нестационарен). Малый p => стационарен.
        KPSS: H0 - ряд стационарен.                     Малый p => нестационарен.

    Согласованный вывод надёжнее одного теста, особенно на короткой выборке,
    где мощность ADF низка.
    """
    out = {"n": int(s.dropna().shape[0])}
    try:
        out["adf_stat"], out["adf_p"] = adfuller(s.dropna(), autolag="AIC")[:2]
    except Exception:
        out["adf_stat"] = out["adf_p"] = np.nan
    try:
        out["kpss_stat"], out["kpss_p"] = kpss(
            s.dropna(), regression=regression, nlags="auto"
        )[:2]
    except Exception:
        out["kpss_stat"] = out["kpss_p"] = np.nan

    adf_ok = out["adf_p"] < 0.05
    kpss_ok = out["kpss_p"] > 0.05
    if adf_ok and kpss_ok:
        out["verdict"] = "стационарен (оба теста согласны)"
    elif not adf_ok and not kpss_ok:
        out["verdict"] = "нестационарен (оба теста согласны)"
    else:
        out["verdict"] = "тесты противоречат"
    return out


def residual_diagnostics(
    model: RegressionResultsWrapper, X: pd.DataFrame,
    lb_lags: int = 4, bg_lags: int = 3,
) -> dict:
    """Полный набор тестов остатков регрессии.

    Durbin-Watson   : автокорреляция 1-го порядка (~2 - нет, <1 - сильная положительная)
    Breusch-Godfrey : автокорреляция до порядка `bg_lags` (H0 - автокорреляции нет)
    Ljung-Box       : совместная автокорреляция до лага `lb_lags` (H0 - "белый шум")
    Jarque-Bera     : нормальность остатков (H0 - нормальны)
    Breusch-Pagan   : гетероскедастичность (H0 - гомоскедастичность)

    """
    resid = model.resid
    Xc = sm.add_constant(X)
    ols_plain = sm.OLS(model.model.endog, model.model.exog).fit()  # для BG нужен не-HAC фит
    return {
        "DW": float(durbin_watson(resid)),
        "BG_p": float(acorr_breusch_godfrey(ols_plain, nlags=bg_lags)[1]),
        "LB_p": float(acorr_ljungbox(resid, lags=[lb_lags],
                                     return_df=True)["lb_pvalue"].iloc[0]),
        "JB_p": float(jarque_bera(resid)[1]),
        "BP_p": float(het_breuschpagan(resid, Xc)[1]),
    }


def vif_table(X: pd.DataFrame) -> pd.DataFrame:
    """VIF по каждому регрессору. VIF > 5 - тревожная мультиколлинеарность."""
    Xc = sm.add_constant(X)
    return pd.DataFrame({
        "feature": X.columns,
        "VIF": [variance_inflation_factor(Xc.values, i + 1) for i in range(X.shape[1])],
    })


def fit_hac(y: pd.Series, X: pd.DataFrame, maxlags: int = 3) -> RegressionResultsWrapper:
    """OLS с HAC (Newey-West) ковариационной матрицей.

    maxlags=3: DR(t) и DR(t+1) делят 9 из 12 месяцев окна исхода, перекрытие тянется
    на 3 квартала - ровно столько лагов нужно учитывать в ядре Newey-West.
    """
    return sm.OLS(y, sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})


def trend_proxy_check(design: pd.DataFrame, threshold: float = 0.9) -> pd.DataFrame:
    """Выявляет регрессоры, которые фактически являются прокси линейного тренда.

    Returns
    -------
    DataFrame [feature, corr_with_trend, is_trend_proxy], отсортированный по убыванию.
    """
    t = np.arange(len(design))
    rows = []
    for c in design.columns:
        s = design[c]
        mask = s.notna()
        corr = abs(np.corrcoef(s[mask].values, t[mask])[0, 1]) if mask.sum() > 2 else np.nan
        rows.append({"feature": c, "corr_with_trend": round(corr, 3),
                     "is_trend_proxy": corr > threshold})
    return pd.DataFrame(rows).sort_values("corr_with_trend", ascending=False).reset_index(drop=True)

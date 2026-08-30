"""
transforms.py
==============
Логит-преобразование таргета, построение и сдвиг макро-признаков

"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import is_rate_like


def logit(p: pd.Series) -> pd.Series:
    """Логит: ln(p/(1-p)).

    DR ограничен интервалом (0,1), поэтому моделируется его логит: (1) обратное
    преобразование гарантирует прогноз внутри (0,1); (2) связь с макрофакторами
    становится ближе к линейной.
    """
    return np.log(p / (1 - p))


def inv_logit(x: pd.Series | np.ndarray | float) -> pd.Series | np.ndarray | float:
    """Обратное логит-преобразование: 1 / (1 + exp(-x))."""
    return 1 / (1 + np.exp(-x))


def log_growth(s: pd.Series, periods: int = 4) -> pd.Series:
    """Темп роста как лог-разность: (ln x_t - ln x_{t-periods}) * 100.
    """
    return (np.log(s) - np.log(s.shift(periods))) * 100


def build_features(macro: pd.DataFrame) -> pd.DataFrame:
    """Строит признаковое пространство из сырых макрорядов.

    Уровневые ряды (ВВП, экспорт, импорт, курсы, нефть) -> лог-разность YoY и QoQ.
    YoY одновременно снимает тренд и квартальную сезонность.

    Ставки и индексы, уже выраженные в процентах -> уровень и годовое изменение `diff(4)`.
    К ним лог-разность неприменима содержательно: разница двух ставок в процентных
    пунктах - самостоятельная величина, а её "темп роста" смысла не имеет.

    Если уровневый ряд содержит неположительные значения, логарифм не определён -
    для такого ряда происходит откат на `pct_change` с явным предупреждением.

    Returns
    -------
    DataFrame с суффиксами в именах колонок: `__yoy`, `__qoq`, `__lvl`, `__d4`.
    """
    feats: dict[str, pd.Series] = {}
    for col in macro.columns:
        s = macro[col].astype(float)
        if is_rate_like(col):
            feats[f"{col}__lvl"] = s
            feats[f"{col}__d4"] = s.diff(4)
        else:
            if (s.dropna() > 0).all():
                feats[f"{col}__yoy"] = log_growth(s, 4)
                feats[f"{col}__qoq"] = log_growth(s, 1)
            else:
                import warnings
                warnings.warn(
                    f"Ряд {col} содержит неположительные значения - лог-разность "
                    f"неприменима, используется pct_change."
                )
                feats[f"{col}__yoy"] = s.pct_change(4) * 100
                feats[f"{col}__qoq"] = s.pct_change(1) * 100
    return pd.DataFrame(feats)


def shift_feature(s: pd.Series, shift: int) -> pd.Series:
    """Сдвиг признака относительно даты наблюдения DR.

    shift > 0 -> ЛИД: значение из будущего, X[t+shift] сопоставляется с y[t].
    shift < 0 -> ЛАГ: значение из прошлого, X[t-|shift|] сопоставляется с y[t].

    Лиды нужны потому, что DR(t) описывает дефолты на интервале [t, t+12мес),
    то есть определяется макроусловиями после даты наблюдения (см. README, раздел 2).
    """
    return s.shift(-shift)


def build_design(features: pd.DataFrame, spec: dict[str, int]) -> pd.DataFrame:
    """Собирает матрицу регрессоров по спецификации {имя_признака: сдвиг}.

    Имена колонок кодируют сдвиг: 'exp__yoy|s+2'.
    """
    return pd.DataFrame(
        {f"{f}|s{sh:+d}": shift_feature(features[f], sh) for f, sh in spec.items()}
    )

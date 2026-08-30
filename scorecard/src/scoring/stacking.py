"""
stacking.py
===========
Две техники «обогащения» признаков через кросс-валидированный стекинг:

1) Малоинформативные признаки → промежуточная мини-модель → новый признак
   для логрегрессии.

2) Скор логрегрессии как дополнительный признак для бустинга (стекинг).
   LightGBM в принципе может сам выучить любую линейную комбинацию через
   последовательность сплитов, но для этого ему нужно много деревьев на
   аппроксимацию гладкой монотонной суммы 9 WOE-слагаемых; явно подав это
   готовое сочетание одним столбцом, мы даём модели "бесплатный" сильный
   сплит с первой же итерации.

Общий принцип для обеих техник -- избежать утечки: если промежуточная
модель обучена на train и в нее же (без CV) подставить обратно train для
получения признака, на train этот признак будет оптимистично смещён (модель
подгонялась под тот же y_train, который потом "предсказывает"), что даёт
train-only переобучение вниз по пайплайну. Правильный способ -- получить
OOF (out-of-fold) скор для train через K-fold, и отдельно — модель,
обученную на ВСЁМ train, для честного применения к valid/test.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold


def cross_fitted_score(
    X: pd.DataFrame,
    y: pd.Series,
    estimator_fn,
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[np.ndarray, object]:
    """
    Универсальный примитив честного стекинга.

    Возвращает:
        oof_score  -- вневыборочный (out-of-fold) скор для каждой строки X
                      (для использования как признак на этих же данных, train)
        full_model -- модель, дообученная на всех X, y (для honest predict
                      на valid/test, которые в CV не участвовали вообще)

    estimator_fn: callable без аргументов, возвращающий новый неподогнанный
    sklearn-совместимый классификатор (нужен `predict_proba`).
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof = np.zeros(len(y))
    X_arr = X.reset_index(drop=True)
    y_arr = y.reset_index(drop=True)

    for train_idx, val_idx in skf.split(X_arr, y_arr):
        model = estimator_fn()
        model.fit(X_arr.iloc[train_idx], y_arr.iloc[train_idx])
        oof[val_idx] = model.predict_proba(X_arr.iloc[val_idx])[:, 1]

    full_model = estimator_fn()
    full_model.fit(X_arr, y_arr)
    return oof, full_model


def _default_logit():
    return LogisticRegression(max_iter=1000, C=1.0)


# --------------------------------------------------------------------------- #
# 1. Малоинформативные признаки -> мини-модель -> новый признак
# --------------------------------------------------------------------------- #
def weak_feature_metascore(
    X_woe_train: pd.DataFrame,
    y_train: pd.Series,
    weak_features: list[str],
    n_splits: int = 5,
    random_state: int = 42,
) -> dict:
    """
    Обучает мини-логрегрессию на пуле слабых (низкий IV) WOE-признаков и
    возвращает честный (OOF) мета-скор для train + модель для применения
    к valid/test.

    по отдельности каждый из этих признаков ниже
    порога IV=0.02 и был бы отброшен, но их совместная монотонная
    комбинация (логрегрессия уже сама подберёт веса) может нести заметно
    больше сигнала, чем любой из них поодиночке -- это и есть "балл
    промежуточной модели", который добавляется в основную модель вместо
    сырых слабых признаков.
    """
    X_weak = X_woe_train[weak_features]
    oof_logit, full_model = cross_fitted_score(X_weak, y_train, _default_logit, n_splits, random_state)
    oof_logit = np.clip(oof_logit, 1e-6, 1 - 1e-6)
    oof_score_logodds = np.log(oof_logit / (1 - oof_logit))  # в логит-шкале, удобнее для WOE-биннинга
    return {
        "oof_train": oof_score_logodds,
        "model": full_model,
        "weak_features": weak_features,
        "coef": pd.Series(full_model.coef_[0], index=weak_features),
    }


def predict_metascore(meta: dict, X_woe: pd.DataFrame) -> np.ndarray:
    """Применяет уже обученную (на всём train) мини-модель к valid/test."""
    p = meta["model"].predict_proba(X_woe[meta["weak_features"]])[:, 1]
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def pairwise_interactions(X_woe: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """
    Попарные произведения WOE-значений слабых признаков (второй способ из
    докa: "другие линейные преобразования, например, попарное перемножение
    факторов"). Произведение WOE двух признаков — простой, интерпретируемый
    способ дать модели почувствовать взаимодействие ("оба сразу
    неблагонадёжны" даёт более сильный сигнал, чем сумма по отдельности),
    не требующий отдельного биннинга самого произведения на этом шаге.
    """
    out = {}
    for i, c1 in enumerate(cols):
        for c2 in cols[i + 1 :]:
            out[f"{c1}_x_{c2}"] = X_woe[c1] * X_woe[c2]
    return pd.DataFrame(out, index=X_woe.index)


# --------------------------------------------------------------------------- #
# 2. Скор логрегрессии -> признак для бустинга
# --------------------------------------------------------------------------- #
def logit_score_as_feature(
    X_woe_train: pd.DataFrame,
    y_train: pd.Series,
    features: list[str],
    n_splits: int = 5,
    random_state: int = 42,
    C: float = 1.0,
) -> dict:
    """
    Честный (OOF) логит-скор финальной логрегрессии (на её же отобранных
    признаках) для использования как одного дополнительного столбца в
    LightGBM. Дерево получает уже готовую "линейную гипотезу" и может
    либо положиться на неё напрямую (мощный сплит с первого дерева), либо
    доработать её нелинейными поправками поверх -- то есть новый признак
    не заменяет, а дополняет сырые признаки, которые бустинг видит как
    обычно.
    """
    def estimator_fn():
        return LogisticRegression(max_iter=1000, C=C)

    oof, full_model = cross_fitted_score(X_woe_train[features], y_train, estimator_fn, n_splits, random_state)
    return {"oof_train": oof, "model": full_model, "features": features}


def apply_logit_feature(meta: dict, X_woe: pd.DataFrame) -> np.ndarray:
    return meta["model"].predict_proba(X_woe[meta["features"]])[:, 1]

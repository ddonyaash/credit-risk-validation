"""
split_check.py
===============
Adversarial validation — проверка train/valid/test-разбиения": 
вместо того чтобы верить, что стратифицированный split по таргету
автоматически даёт одинаковые распределения признаков, обучаем классификатор
отличать "из какой выборки строка" и смотрим на его AUC:

    AUC ≈ 0.5  -- выборки неотличимы по признакам, split честный
    AUC >> 0.5 -- есть систематическое отличие (по одному признаку или по
                  комбинации признаков, которую обычные попарные сравнения
                  распределений могут не заметить)

Если AUC оказался подозрительно высоким, SHAP на этом классификаторе
показывает, какие признаки сильнее всего "выдают" принадлежность к выборке
— это и есть диагностика, а не только детектирование.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


def adversarial_validation(
    X_a: pd.DataFrame,
    X_b: pd.DataFrame,
    feature_cols: list[str],
    n_splits: int = 5,
    random_state: int = 42,
    label_a: str = "a",
    label_b: str = "b",
) -> dict:
    """
    Обучает LightGBM отличать X_a (label=0) от X_b (label=1) по feature_cols,
    честно через k-fold CV (чтобы AUC не был переобучен на самих же данных).

    Возвращает cv AUC (честная оценка "отличимости" выборок), финальную
    модель на всех данных вместе (для SHAP) и объединённый датасет с меткой.
    """
    X_a_ = X_a[feature_cols].copy()
    X_b_ = X_b[feature_cols].copy()
    X_all = pd.concat([X_a_, X_b_], axis=0).reset_index(drop=True)
    y_all = pd.Series([0] * len(X_a_) + [1] * len(X_b_), name="is_b")

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof = np.zeros(len(y_all))
    params = dict(objective="binary", metric="auc", verbosity=-1, seed=random_state, max_depth=4, num_leaves=15, min_data_in_leaf=30, learning_rate=0.05)

    for train_idx, val_idx in skf.split(X_all, y_all):
        dtr = lgb.Dataset(X_all.iloc[train_idx], y_all.iloc[train_idx])
        dva = lgb.Dataset(X_all.iloc[val_idx], y_all.iloc[val_idx], reference=dtr)
        booster = lgb.train(params, dtr, num_boost_round=500, valid_sets=[dva], callbacks=[lgb.early_stopping(30, verbose=False)])
        oof[val_idx] = booster.predict(X_all.iloc[val_idx], num_iteration=booster.best_iteration)

    cv_auc = roc_auc_score(y_all, oof)

    dfull = lgb.Dataset(X_all, y_all)
    final_booster = lgb.train(params, dfull, num_boost_round=200)

    return {
        "cv_auc": cv_auc,
        "final_model": final_booster,
        "X_all": X_all,
        "y_all": y_all,
        "oof_score": oof,
        "label_a": label_a,
        "label_b": label_b,
        "n_a": len(X_a_),
        "n_b": len(X_b_),
    }


def interpret_auc(auc: float) -> str:
    """
    Грубая, но общепринятая шкала интерпретации adversarial-AUC (тот же
    смысл, что у Gini/AUC модели, только здесь "таргет" -- принадлежность
    выборке, а не дефолт):
        AUC < 0.55            -- выборки практически неотличимы, split честный
        0.55 <= AUC < 0.65     -- слабое отличие, вероятно шум малой выборки
        0.65 <= AUC < 0.75     -- заметное отличие, стоит разобраться
        AUC >= 0.75             -- сильное отличие, разбиение вероятно испорчено
    """
    if auc < 0.55:
        return "выборки практически неотличимы -- split честный"
    if auc < 0.65:
        return "слабое отличие, вероятно шум малой выборки"
    if auc < 0.75:
        return "заметное отличие -- стоит разобраться, какой признак виноват"
    return "сильное отличие -- разбиение вероятно испорчено"

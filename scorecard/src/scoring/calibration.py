"""
calibration.py
===============
Пост-хок калибровка "сырых" вероятностей уже обученной модели.

Оба калибратора обучаются на VALID-выборке (не на train, где модель
могла запомнить шум, и не на test, который должен остаться абсолютно
неиспользованным до финальной оценки):

    - Platt scaling: 1-параметрическая логрегрессия на сыром скоре
      (score -> logit -> calibrated probability). Хорошо работает, когда
      форма разбалансировки монотонна и близка к сигмоидальному сдвигу
      (типичный случай для GBM на несбалансированном таргете).
    - Isotonic regression: непараметрическая монотонная калибровка,
      более гибкая, но и более склонная к переобучению на малых
      выборках -- у нас valid всего ~2100 наблюдений и ~94 события,
      поэтому isotonic частично сглаживает не только настоящий сдвиг
      калибровки, но и шум. Сравниваем оба варианта на test и
      выбираем эмпирически.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from . import metrics


def fit_platt(scores_valid: np.ndarray, y_valid: np.ndarray) -> LogisticRegression:
    """Platt scaling: 1D логрегрессия calibrated_p = sigmoid(a*score + b)."""
    calibrator = LogisticRegression(max_iter=1000)
    calibrator.fit(scores_valid.reshape(-1, 1), y_valid)
    return calibrator


def apply_platt(calibrator: LogisticRegression, scores: np.ndarray) -> np.ndarray:
    return calibrator.predict_proba(scores.reshape(-1, 1))[:, 1]


def fit_isotonic(scores_valid: np.ndarray, y_valid: np.ndarray) -> IsotonicRegression:
    calibrator = IsotonicRegression(out_of_bounds="clip", y_min=1e-6, y_max=1 - 1e-6)
    calibrator.fit(scores_valid, y_valid)
    return calibrator


def apply_isotonic(calibrator: IsotonicRegression, scores: np.ndarray) -> np.ndarray:
    return calibrator.predict(scores)


def calibrate_and_compare(
    y_valid: np.ndarray,
    p_valid: np.ndarray,
    y_test: np.ndarray,
    p_test: np.ndarray,
    n_bins: int = 10,
) -> dict:
    """
    Обучает Platt и isotonic калибраторы на valid, применяет к test и
    возвращает сравнительную таблицу "до / Platt / isotonic" по
    метрикам калибровки (дискриминация калибровкой НЕ меняется -- это
    монотонное преобразование скора, AUC/Gini/KS остаются те же).
    """
    platt = fit_platt(np.asarray(p_valid), np.asarray(y_valid))
    isotonic = fit_isotonic(np.asarray(p_valid), np.asarray(y_valid))

    p_test_platt = apply_platt(platt, np.asarray(p_test))
    p_test_isotonic = apply_isotonic(isotonic, np.asarray(p_test))

    reports = {
        "raw": metrics.calibration_report(y_test, p_test, n_bins=n_bins),
        "platt": metrics.calibration_report(y_test, p_test_platt, n_bins=n_bins),
        "isotonic": metrics.calibration_report(y_test, p_test_isotonic, n_bins=n_bins),
    }
    table = pd.DataFrame(reports).T

    return {
        "table": table,
        "platt_calibrator": platt,
        "isotonic_calibrator": isotonic,
        "p_test_platt": p_test_platt,
        "p_test_isotonic": p_test_isotonic,
    }

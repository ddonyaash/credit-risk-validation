"""
data.py
=======
Загрузка данных и разбиение на train/valid/test для задачи скоринга 

"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

TARGET_COL = "target"
FEATURE_COLS = [f"f{i}" for i in range(1, 25)]


@dataclass
class DataSplit:
    """Контейнер для train/valid/test выборок."""

    X_train: pd.DataFrame
    y_train: pd.Series
    X_valid: pd.DataFrame
    y_valid: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series

    def event_rates(self) -> pd.Series:
        return pd.Series(
            {
                "train": self.y_train.mean(),
                "valid": self.y_valid.mean(),
                "test": self.y_test.mean(),
            }
        )

    def sizes(self) -> pd.Series:
        return pd.Series(
            {
                "train": len(self.y_train),
                "valid": len(self.y_valid),
                "test": len(self.y_test),
            }
        )


def load_raw(path: str | Path) -> pd.DataFrame:
    """Читает исходный xlsx-файл со скоринговыми данными."""
    df = pd.read_excel(path)
    missing_cols = set(FEATURE_COLS + [TARGET_COL]) - set(df.columns)
    if missing_cols:
        raise ValueError(f"В файле отсутствуют ожидаемые колонки: {missing_cols}")
    return df[FEATURE_COLS + [TARGET_COL]].copy()


def make_split(
    df: pd.DataFrame,
    valid_size: float = 0.2,
    test_size: float = 0.2,
    random_state: int = 42,
) -> DataSplit:
    """
    Стратифицированное разбиение на train/valid/test.

    Доли задаются от исходного датасета: например valid_size=0.2, test_size=0.2
    означает train ~60%, valid ~20%, test ~20%.
    """
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    # valid_size задан от полного датасета -> пересчитываем долю от train_full
    relative_valid_size = valid_size / (1.0 - test_size)
    X_train, X_valid, y_train, y_valid = train_test_split(
        X_train_full,
        y_train_full,
        test_size=relative_valid_size,
        stratify=y_train_full,
        random_state=random_state,
    )

    return DataSplit(
        X_train=X_train.reset_index(drop=True),
        y_train=y_train.reset_index(drop=True),
        X_valid=X_valid.reset_index(drop=True),
        y_valid=y_valid.reset_index(drop=True),
        X_test=X_test.reset_index(drop=True),
        y_test=y_test.reset_index(drop=True),
    )


def missingness_report(df: pd.DataFrame, feature_cols: list[str] | None = None) -> pd.DataFrame:
    """
    Отчёт по пропускам: доля пропусков и связь индикатора пропуска с таргетом
    (нужно, чтобы понять MCAR/MAR vs информативный пропуск).
    """
    feature_cols = feature_cols or FEATURE_COLS
    rows = []
    overall_rate = df[TARGET_COL].mean()
    for col in feature_cols:
        is_na = df[col].isna()
        n_missing = int(is_na.sum())
        if n_missing == 0:
            rows.append(
                {
                    "feature": col,
                    "n_missing": 0,
                    "share_missing": 0.0,
                    "target_rate_missing": np.nan,
                    "target_rate_present": overall_rate,
                    "diff_pp": np.nan,
                }
            )
            continue
        rate_missing = df.loc[is_na, TARGET_COL].mean()
        rate_present = df.loc[~is_na, TARGET_COL].mean()
        rows.append(
            {
                "feature": col,
                "n_missing": n_missing,
                "share_missing": n_missing / len(df),
                "target_rate_missing": rate_missing,
                "target_rate_present": rate_present,
                "diff_pp": (rate_missing - rate_present) * 100,
            }
        )
    report = pd.DataFrame(rows).sort_values("share_missing", ascending=False).reset_index(drop=True)
    return report


def correlation_clusters(df: pd.DataFrame, feature_cols: list[str] | None = None, threshold: float = 0.9) -> list[list[str]]:
    """
    Находит группы сильно скоррелированных признаков (|corr| >= threshold).
    Используется для отбора признаков под логрегрессию (мультиколлинеарность).
    """
    feature_cols = feature_cols or FEATURE_COLS
    corr = df[feature_cols].corr().abs()
    visited: set[str] = set()
    clusters: list[list[str]] = []
    for col in feature_cols:
        if col in visited:
            continue
        linked = corr.index[(corr[col] >= threshold)].tolist()
        linked = [c for c in linked if c not in visited]
        if len(linked) > 1:
            clusters.append(sorted(linked))
            visited.update(linked)
        else:
            visited.add(col)
    return [c for c in clusters if len(c) > 1]

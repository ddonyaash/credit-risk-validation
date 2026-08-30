"""
segmentation.py
================
Поиск скрытой структуры в признаковом пространстве (UMAP + HDBSCAN)


Пайплайн:
    1. UMAP снижает WOE-пространство (24 признака, уже на одной шкале
       лог-отношения шансов, пропуски -- отдельным бином) до 2D.
    2. HDBSCAN кластеризует эмбеддинг (density-based, сам определяет число
       кластеров, явно помечает шумовые точки меткой -1).
    3. Кластеры интерпретируются: (a) через профиль default rate и
       пропусков по каждому кластеру, (b) через логрегрессию, предсказывающую
       номер кластера по сырым признакам -- веса этой модели показывают,
       какие признаки "определяют" каждый кластер.
    4. Отдельно и нарямую (не полагаясь на то, попадёт ли аномалия в
       плотный кластер HDBSCAN) ищутся блоки признаков с почти идеально
       коррeлированной пропущенностью -- если пропуски по группе признаков
       correlate ~1.0, значит эти признаки пропадают вместе, не случайно, и
       это, как правило, след другого источника данных / другого сегмента
       клиентов (например, "нет кредитной истории" = новый клиент), а не
    MCAR-шум.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

try:
    import umap as _umap_lib
except ImportError:  # pragma: no cover
    _umap_lib = None

try:
    import hdbscan as _hdbscan_lib
except ImportError:  # pragma: no cover
    _hdbscan_lib = None


def fit_umap_embedding(X: pd.DataFrame, n_neighbors: int = 30, min_dist: float = 0.3, metric: str = "euclidean", random_state: int = 42):
    """UMAP на уже готовом числовом пространстве."""
    if _umap_lib is None:
        raise ImportError("umap-learn не установлен: pip install umap-learn")
    reducer = _umap_lib.UMAP(n_neighbors=n_neighbors, min_dist=min_dist, metric=metric, random_state=random_state, n_jobs=1)
    embedding = reducer.fit_transform(X.values)
    return embedding, reducer


def fit_hdbscan_clusters(embedding: np.ndarray, min_cluster_size: int = 200, min_samples: int = 30):
    if _hdbscan_lib is None:
        raise ImportError("hdbscan не установлен: pip install hdbscan")
    clusterer = _hdbscan_lib.HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples)
    labels = clusterer.fit_predict(embedding)
    return labels, clusterer


def cluster_profile(X_raw: pd.DataFrame, y: pd.Series, labels: np.ndarray, feature_cols: list[str]) -> pd.DataFrame:
    """
    Сводка по кластерам: размер, default rate, средняя доля пропусков по
    признакам -- первый
    шаг диагностики "чем кластеры отличаются друг от друга".
    """
    work = X_raw.copy()
    work["_cluster"] = labels
    work["_target"] = y.values if hasattr(y, "values") else y

    rows = []
    for cl, grp in work.groupby("_cluster"):
        rows.append(
            {
                "cluster": cl,
                "n": len(grp),
                "share_of_total": len(grp) / len(work),
                "default_rate": grp["_target"].mean(),
                "avg_missing_share": grp[feature_cols].isna().mean(axis=1).mean(),
            }
        )
    return pd.DataFrame(rows).sort_values("cluster").reset_index(drop=True)


def interpret_clusters_via_logit(X_raw: pd.DataFrame, labels: np.ndarray, feature_cols: list[str], target_cluster: int) -> pd.Series:
    """
    One-vs-rest логрегрессия "этот кластер против всех остальных" на сырых
    (квантильно нормализованных). Возвращает веса, отсортированные по
    модулю -- какие признаки сильнее всего характеризуют кластер.
    """
    X_filled = X_raw[feature_cols].fillna(X_raw[feature_cols].median())
    X_scaled = StandardScaler().fit_transform(X_filled)
    y_bin = (labels == target_cluster).astype(int)

    if y_bin.sum() < 5 or y_bin.sum() == len(y_bin):
        raise ValueError(f"Кластер {target_cluster}: недостаточно наблюдений для интерпретирующей регрессии.")

    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    model.fit(X_scaled, y_bin)
    weights = pd.Series(model.coef_[0], index=feature_cols).sort_values(key=np.abs, ascending=False)
    return weights


# --------------------------------------------------------------------------- #
# Кластеризация самих признаков -- "какие группы фичей похожи"
# --------------------------------------------------------------------------- #
def cluster_features_hierarchical(X_woe: pd.DataFrame, method: str = "average"):
    """
    Иерархическая кластеризация признаков по расстоянию 1-|corr| на их
    WOE-значениях. В отличие от UMAP+HDBSCAN (созданных для многих
    наблюдений), для десятков признаков куда естественнее и информативнее
    дендрограмма: каждый лист -- признак, высота слияния -- насколько два
    признака/группы похожи. Возвращает linkage-матрицу (для дендрограммы) и
    саму матрицу расстояний.
    """
    from scipy.cluster.hierarchy import linkage
    from scipy.spatial.distance import squareform

    corr = X_woe.corr()
    dist = (1 - corr.abs()).values.copy()
    np.fill_diagonal(dist, 0.0)
    dist = (dist + dist.T) / 2  # защита от асимметрии из-за погрешностей округления
    condensed = squareform(dist, checks=False)
    Z = linkage(condensed, method=method)
    return Z, corr


def feature_groups_from_linkage(Z, feature_names: list[str], corr_threshold: float = 0.5) -> dict[int, list[str]]:
    """Плоские группы признаков при заданном пороге корреляции (corr >= threshold)."""
    from scipy.cluster.hierarchy import fcluster

    dist_threshold = 1 - corr_threshold
    labels = fcluster(Z, t=dist_threshold, criterion="distance")
    groups: dict[int, list[str]] = {}
    for f, c in zip(feature_names, labels):
        groups.setdefault(int(c), []).append(f)
    return {k: v for k, v in groups.items() if len(v) > 1}


# --------------------------------------------------------------------------- #
# Прямой (не через кластеризацию) поиск блоков совместно пропадающих признаков
# --------------------------------------------------------------------------- #
def find_missingness_blocks(df: pd.DataFrame, feature_cols: list[str], corr_threshold: float = 0.95, min_share_missing: float = 0.005) -> list[list[str]]:
    """
    Находит группы признаков, чья пропущенность коррелирует почти идеально
    (>= corr_threshold) друг с другом -- сигнатура "эти поля приходят из
    одного источника данных и пропадают вместе", а не независимый MCAR-шум
    по каждому признаку отдельно. Отфильтровывает признаки с почти нулевой
    долей пропусков (корреляция пропусков на таких признаках неустойчива
    и малоинформативна).
    """
    miss = df[feature_cols].isna()
    candidates = [c for c in feature_cols if miss[c].mean() >= min_share_missing]
    if len(candidates) < 2:
        return []

    corr = miss[candidates].corr()
    visited: set[str] = set()
    blocks: list[list[str]] = []
    for col in candidates:
        if col in visited:
            continue
        linked = corr.index[corr[col] >= corr_threshold].tolist()
        linked = [c for c in linked if c not in visited]
        if len(linked) > 1:
            blocks.append(sorted(linked))
            visited.update(linked)
        else:
            visited.add(col)
    return [b for b in blocks if len(b) > 1]


def block_missing_flag(df: pd.DataFrame, block_features: list[str]) -> pd.Series:
    """Бинарный флаг: у строки пропущены все признаки блока одновременно."""
    return df[block_features].isna().all(axis=1).astype(int)


def evaluate_segment_hypothesis(df: pd.DataFrame, target_col: str, flag: pd.Series, min_n_for_model: int = 500, min_n_events: int = 30) -> dict:
    """
    Формальная проверка, оправдано ли строить отдельную
    модель для сегмента, заданного флагом: считает размер сегмента, его
    event rate, и явно проверяет, хватает ли данных на независимое
    обучение (эмпирическое правило: разумный минимум для стабильной
    логрегрессии на десяток признаков -- порядка сотен наблюдений И
    десятков событий; меньше -- любая "отдельная модель" будет переобучена
    сильнее, чем польза от учёта неоднородности).
    """
    n_segment = int(flag.sum())
    n_events = int(df.loc[flag == 1, target_col].sum())
    enough_rows = n_segment >= min_n_for_model
    enough_events = n_events >= min_n_events
    return {
        "n_segment": n_segment,
        "share_of_total": n_segment / len(df),
        "event_rate_segment": df.loc[flag == 1, target_col].mean() if n_segment > 0 else np.nan,
        "event_rate_rest": df.loc[flag == 0, target_col].mean(),
        "n_events_segment": n_events,
        "enough_rows_for_own_model": enough_rows,
        "enough_events_for_own_model": enough_events,
        "recommendation": (
            "достаточно данных для отдельной модели"
            if (enough_rows and enough_events)
            else "недостаточно данных для отдельной модели -- добавить как признак в единую модель, мониторить рост сегмента"
        ),
    }

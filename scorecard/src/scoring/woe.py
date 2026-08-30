"""
woe.py
======
Монотонный WOE (Weight of Evidence) / IV (Information Value) биннинг

Алгоритм монотонного биннинга (упрощённый ChiMerge):
    1. Разбиваем непропущенные значения признака на N_init мелких бинов
       по квантилям (равночастотные бины).
    2. Определяем ожидаемое направление зависимости event_rate(x) через
       ранговую корреляцию Спирмена между признаком и таргетом.
    3. Итеративно объединяем соседние бины:
        a) сначала "чиним" бины меньше min_bin_frac от выборки,
           объединяя с соседом с наименьшей chi2-статистикой (наиболее
           похожим по распределению таргета);
        b) затем "чиним" нарушения монотонности event_rate, объединяя
           первую нарушающую пару соседних бинов;
        c) затем, если бинов всё ещё больше max_bins, объединяем пару
           с наименьшей chi2-статистикой (наименее значимое различие).
    4. Пропуски (если есть) формируют отдельный бин, который в
       монотонность не встраивается (его WOE может быть любым -- это
       нормально и ожидаемо для credit scoring).
    5. Считаем WOE и IV на финальных бинах.

    WOE_i = ln( (nonevent_i / nonevent_total) / (event_i / event_total) )
т.е. WOE > 0 означает бин "более благонадёжный", чем средний по выборке.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

EPS = 1e-6  # чтобы не делить на 0 и не брать log(0) в разреженных бинах


@dataclass
class _Bin:
    left: float  # включительно снизу (-inf для самого левого бина)
    right: float  # включительно сверху (+inf для самого правого бина)
    count: int
    event: int

    @property
    def nonevent(self) -> int:
        return self.count - self.event

    @property
    def event_rate(self) -> float:
        return self.event / self.count if self.count else np.nan


def _chi2_stat(b1: _Bin, b2: _Bin) -> float:
    """Chi2-статистика 2x2 таблицы (событие/не событие) x (bin1/bin2)."""
    n = b1.count + b2.count
    c_event = b1.event + b2.event
    c_nonevent = b1.nonevent + b2.nonevent
    if n == 0 or c_event == 0 or c_nonevent == 0:
        return 0.0

    exp = {
        (1, "e"): b1.count * c_event / n,
        (1, "n"): b1.count * c_nonevent / n,
        (2, "e"): b2.count * c_event / n,
        (2, "n"): b2.count * c_nonevent / n,
    }
    obs = {
        (1, "e"): b1.event,
        (1, "n"): b1.nonevent,
        (2, "e"): b2.event,
        (2, "n"): b2.nonevent,
    }
    chi2 = 0.0
    for key, e in exp.items():
        if e > 0:
            chi2 += (obs[key] - e) ** 2 / e
    return chi2


def _merge(b1: _Bin, b2: _Bin) -> _Bin:
    return _Bin(left=b1.left, right=b2.right, count=b1.count + b2.count, event=b1.event + b2.event)


class WOEBinner:
    """
    Монотонный WOE/IV-биннер для одного непрерывного/дискретного признака.

    Parameters
    ----------
    max_bins : int
        Максимальное количество финальных бинов (не считая бина пропусков).
    min_bin_frac : float
        Минимальная доля наблюдений в бине от общего числа непропущенных
        значений. Бины меньшего размера объединяются с соседями.
    n_init_bins : int
        Количество мелких стартовых бинов до объединения.
    monotonic : bool
        Если False -- монотонность не форсируется (объединяются только
        бины по min_bin_frac / max_bins). Полезно для сравнения.
    """

    def __init__(
        self,
        max_bins: int = 6,
        min_bin_frac: float = 0.05,
        n_init_bins: int = 20,
        monotonic: bool = True,
    ):
        self.max_bins = max_bins
        self.min_bin_frac = min_bin_frac
        self.n_init_bins = n_init_bins
        self.monotonic = monotonic

        self.bins_: list[_Bin] = []
        self.has_missing_: bool = False
        self.missing_woe_: float = 0.0
        self.missing_stats_: dict = field(default_factory=dict)
        self.woe_values_: list[float] = []
        self.iv_: float = 0.0
        self.trend_: str | None = None
        self.summary_: pd.DataFrame | None = None
        self.feature_name_: str | None = None

    # ------------------------------------------------------------------ #
    # fit
    # ------------------------------------------------------------------ #
    def fit(self, x: pd.Series, y: pd.Series, feature_name: str | None = None) -> "WOEBinner":
        x = pd.Series(x).reset_index(drop=True)
        y = pd.Series(y).reset_index(drop=True).astype(int)
        self.feature_name_ = feature_name or (x.name or "feature")

        na_mask = x.isna()
        self.has_missing_ = bool(na_mask.any())
        if self.has_missing_:
            n_miss = int(na_mask.sum())
            e_miss = int(y[na_mask].sum())
            self.missing_stats_ = {"count": n_miss, "event": e_miss, "nonevent": n_miss - e_miss}

        x_obs, y_obs = x[~na_mask].to_numpy(dtype=float), y[~na_mask].to_numpy(dtype=int)
        if len(x_obs) == 0:
            raise ValueError(f"Признак {self.feature_name_}: нет непропущенных значений.")

        bins = self._init_fine_bins(x_obs, y_obs)
        trend = self._infer_trend(x_obs, y_obs)
        self.trend_ = trend

        bins = self._merge_bins(bins, trend)
        self.bins_ = bins

        self._compute_woe_iv(y_obs.shape[0])
        self._build_summary()
        return self

    def _init_fine_bins(self, x_obs: np.ndarray, y_obs: np.ndarray) -> list[_Bin]:
        n_unique = np.unique(x_obs).shape[0]
        n_init = min(self.n_init_bins, n_unique)
        if n_init <= 1:
            return [_Bin(left=-np.inf, right=np.inf, count=len(x_obs), event=int(y_obs.sum()))]

        quantiles = np.linspace(0, 1, n_init + 1)
        edges = np.unique(np.quantile(x_obs, quantiles))
        edges[0], edges[-1] = -np.inf, np.inf

        bin_idx = np.digitize(x_obs, edges[1:-1], right=True)
        bins = []
        for i in range(len(edges) - 1):
            mask = bin_idx == i
            if mask.sum() == 0:
                continue
            bins.append(_Bin(left=edges[i], right=edges[i + 1], count=int(mask.sum()), event=int(y_obs[mask].sum())))
        return bins

    @staticmethod
    def _infer_trend(x_obs: np.ndarray, y_obs: np.ndarray) -> str:
        """'increasing' -> event_rate растёт с ростом x, иначе 'decreasing'."""
        if np.unique(x_obs).shape[0] < 2:
            return "increasing"
        rho, _ = stats.spearmanr(x_obs, y_obs)
        if np.isnan(rho):
            return "increasing"
        return "increasing" if rho >= 0 else "decreasing"

    def _merge_bins(self, bins: list[_Bin], trend: str) -> list[_Bin]:
        n_total = sum(b.count for b in bins)
        min_count = max(int(np.ceil(self.min_bin_frac * n_total)), 1)

        def violates_monotonic(bs: list[_Bin]) -> int | None:
            if not self.monotonic or len(bs) < 2:
                return None
            for i in range(len(bs) - 1):
                r1, r2 = bs[i].event_rate, bs[i + 1].event_rate
                if trend == "increasing" and r1 > r2:
                    return i
                if trend == "decreasing" and r1 < r2:
                    return i
            return None

        def too_small(bs: list[_Bin]) -> int | None:
            for i, b in enumerate(bs):
                if b.count < min_count and len(bs) > 1:
                    return i
            return None

        bins = list(bins)
        # защищаемся от бесконечного цикла на патологических данных
        max_iters = 10_000
        it = 0
        while it < max_iters:
            it += 1
            idx = too_small(bins)
            if idx is not None:
                j = idx + 1 if idx == 0 else idx - 1
                lo, hi = sorted([idx, j])
                bins[lo:hi + 1] = [_merge(bins[lo], bins[hi])]
                continue

            idx = violates_monotonic(bins)
            if idx is not None:
                bins[idx:idx + 2] = [_merge(bins[idx], bins[idx + 1])]
                continue

            if len(bins) > self.max_bins:
                chi2s = [_chi2_stat(bins[i], bins[i + 1]) for i in range(len(bins) - 1)]
                merge_at = int(np.argmin(chi2s))
                bins[merge_at:merge_at + 2] = [_merge(bins[merge_at], bins[merge_at + 1])]
                continue

            break
        return bins

    def _compute_woe_iv(self, n_obs: int) -> None:
        total_event = sum(b.event for b in self.bins_)
        total_nonevent = sum(b.nonevent for b in self.bins_)
        if self.has_missing_:
            total_event += self.missing_stats_["event"]
            total_nonevent += self.missing_stats_["nonevent"]

        total_event = max(total_event, EPS)
        total_nonevent = max(total_nonevent, EPS)

        woe_values = []
        iv = 0.0
        for b in self.bins_:
            dist_event = max(b.event, EPS) / total_event
            dist_nonevent = max(b.nonevent, EPS) / total_nonevent
            woe = np.log(dist_nonevent / dist_event)
            woe_values.append(woe)
            iv += (dist_nonevent - dist_event) * woe
        self.woe_values_ = woe_values

        if self.has_missing_:
            m = self.missing_stats_
            dist_event = max(m["event"], EPS) / total_event
            dist_nonevent = max(m["nonevent"], EPS) / total_nonevent
            self.missing_woe_ = float(np.log(dist_nonevent / dist_event))
            iv += (dist_nonevent - dist_event) * self.missing_woe_

        self.iv_ = float(iv)

    def _build_summary(self) -> None:
        rows = []
        for b, w in zip(self.bins_, self.woe_values_):
            left = "-inf" if b.left == -np.inf else f"{b.left:.4g}"
            right = "+inf" if b.right == np.inf else f"{b.right:.4g}"
            rows.append(
                {
                    "bin": f"({left}, {right}]",
                    "count": b.count,
                    "event": b.event,
                    "event_rate": b.event_rate,
                    "woe": w,
                }
            )
        if self.has_missing_:
            m = self.missing_stats_
            rows.append(
                {
                    "bin": "MISSING",
                    "count": m["count"],
                    "event": m["event"],
                    "event_rate": m["event"] / m["count"] if m["count"] else np.nan,
                    "woe": self.missing_woe_,
                }
            )
        summary = pd.DataFrame(rows)
        summary["feature"] = self.feature_name_
        summary["iv_total"] = self.iv_
        self.summary_ = summary[["feature", "bin", "count", "event", "event_rate", "woe", "iv_total"]]

    # ------------------------------------------------------------------ #
    # transform
    # ------------------------------------------------------------------ #
    def transform(self, x: pd.Series) -> pd.Series:
        if not self.bins_:
            raise RuntimeError("WOEBinner ещё не обучен -- вызовите .fit() перед .transform().")
        x = pd.Series(x)
        out = np.full(len(x), np.nan)
        x_vals = x.to_numpy(dtype=float)
        na_mask = np.isnan(x_vals)

        edges = [b.left for b in self.bins_[1:]] if len(self.bins_) > 1 else []
        # digitize по правым включительным границам всех бинов, кроме последнего
        right_edges = np.array([b.right for b in self.bins_[:-1]]) if len(self.bins_) > 1 else np.array([])

        if len(self.bins_) == 1:
            out[~na_mask] = self.woe_values_[0]
        else:
            bin_idx = np.digitize(x_vals[~na_mask], right_edges, right=True)
            bin_idx = np.clip(bin_idx, 0, len(self.bins_) - 1)
            woe_arr = np.array(self.woe_values_)
            out[~na_mask] = woe_arr[bin_idx]

        if na_mask.any():
            out[na_mask] = self.missing_woe_ if self.has_missing_ else np.nanmean(self.woe_values_)

        return pd.Series(out, index=x.index, name=x.name)

    def fit_transform(self, x: pd.Series, y: pd.Series, feature_name: str | None = None) -> pd.Series:
        self.fit(x, y, feature_name=feature_name)
        return self.transform(x)


class WOEEncoder:
    """
    Обёртка над WOEBinner для набора признаков сразу (sklearn-like API).
    Хранит по одному WOEBinner на каждый признак и умеет transform()
    новых выборок (valid/test) без утечки таргета.
    """

    def __init__(self, max_bins: int = 6, min_bin_frac: float = 0.05, n_init_bins: int = 20, monotonic: bool = True):
        self.params = dict(max_bins=max_bins, min_bin_frac=min_bin_frac, n_init_bins=n_init_bins, monotonic=monotonic)
        self.binners_: dict[str, WOEBinner] = {}

    def fit(self, X: pd.DataFrame, y: pd.Series, features: list[str] | None = None) -> "WOEEncoder":
        features = features or list(X.columns)
        for col in features:
            binner = WOEBinner(**self.params)
            binner.fit(X[col], y, feature_name=col)
            self.binners_[col] = binner
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for col, binner in self.binners_.items():
            out[col] = binner.transform(X[col])
        return pd.DataFrame(out, index=X.index)

    def fit_transform(self, X: pd.DataFrame, y: pd.Series, features: list[str] | None = None) -> pd.DataFrame:
        self.fit(X, y, features=features)
        return self.transform(X)

    def iv_table(self) -> pd.DataFrame:
        """Сводная таблица IV по всем обученным признакам, отсортированная по убыванию."""
        rows = [{"feature": col, "iv": b.iv_, "n_bins": len(b.bins_) + int(b.has_missing_), "trend": b.trend_} for col, b in self.binners_.items()]
        return pd.DataFrame(rows).sort_values("iv", ascending=False).reset_index(drop=True)

    def full_summary(self) -> pd.DataFrame:
        """Детальные таблицы бинов по всем признакам, склеенные в одну."""
        return pd.concat([b.summary_ for b in self.binners_.values()], ignore_index=True)


def iv_strength_label(iv: float) -> str:
    """
    Общепринятая (эмпирическая) шкала интерпретации IV в credit scoring:
        < 0.02        -- признак практически бесполезен
        0.02 - 0.1    -- слабый предиктор
        0.1  - 0.3    -- средний предиктор
        0.3  - 0.5    -- сильный предиктор
        > 0.5         -- подозрительно сильный (возможна утечка/переобучение бинов)
    """
    if iv < 0.02:
        return "useless"
    if iv < 0.1:
        return "weak"
    if iv < 0.3:
        return "medium"
    if iv < 0.5:
        return "strong"
    return "suspicious (possible leakage)"

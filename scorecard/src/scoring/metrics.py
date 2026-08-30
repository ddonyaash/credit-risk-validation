"""
metrics.py
==========
Метрики качества скоринговой модели:

1) Дискриминационная способность (умеет ли модель ранжировать
   "плохих" и "хороших" клиентов):
       - ROC AUC
       - Gini = 2*AUC - 1  
       - KS-статистика (Kolmogorov-Smirnov) -- максимальное расстояние
         между кумулятивными распределениями скора для событий и
         не-событий; классический regulatory-метрика в скоринге
       - PR-AUC (Average Precision) 

2) Калибровка (насколько предсказанные вероятности соответствуют
   фактическим частотам):
       - Brier score
       - Expected Calibration Error (ECE) и Maximum Calibration Error (MCE)
       - Hosmer-Lemeshow тест (формальный статистический тест калибровки)
       - таблица калибровки по бинам (для reliability diagram)

PSI (Population Stability Index)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
    roc_curve,
)

EPS = 1e-6


# --------------------------------------------------------------------------- #
# 1. Дискриминационная способность
# --------------------------------------------------------------------------- #
def gini_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Gini = 2*AUC - 1."""
    auc = roc_auc_score(y_true, y_score)
    return 2 * auc - 1


def ks_statistic(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """
    Kolmogorov-Smirnov статистика: максимум |CumEventRate - CumNonEventRate|
    при сортировке наблюдений по убыванию скора.
    """
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(np.max(np.abs(tpr - fpr)))


def discrimination_report(y_true: np.ndarray, y_score: np.ndarray) -> dict:
    """Сводка метрик дискриминационной способности для одной модели/выборки."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    return {
        "roc_auc": roc_auc_score(y_true, y_score),
        "gini": gini_score(y_true, y_score),
        "ks": ks_statistic(y_true, y_score),
        "pr_auc": average_precision_score(y_true, y_score),
        "event_rate": float(np.mean(y_true)),
        "n_obs": int(len(y_true)),
    }


# --------------------------------------------------------------------------- #
# 2. Калибровка
# --------------------------------------------------------------------------- #
def calibration_table(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10, strategy: str = "quantile") -> pd.DataFrame:
    """
    Таблица для reliability diagram: по каждому бину предсказанной
    вероятности -- количество наблюдений, средняя предсказанная
    вероятность и фактическая частота события.

    strategy: 'quantile' (равночастотные бины, устойчивее при
    несбалансированном таргете) или 'uniform' (равноширокие бины на [0,1]).
    """
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)

    if strategy == "quantile":
        edges = np.unique(np.quantile(y_prob, np.linspace(0, 1, n_bins + 1)))
    else:
        edges = np.linspace(0, 1, n_bins + 1)
    edges[0], edges[-1] = -np.inf, np.inf

    bin_idx = np.digitize(y_prob, edges[1:-1], right=True)
    rows = []
    for i in range(len(edges) - 1):
        mask = bin_idx == i
        n = int(mask.sum())
        if n == 0:
            continue
        rows.append(
            {
                "bin": i,
                "n": n,
                "mean_predicted": float(y_prob[mask].mean()),
                "observed_rate": float(y_true[mask].mean()),
                "n_event": int(y_true[mask].sum()),
            }
        )
    return pd.DataFrame(rows)


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10, strategy: str = "quantile") -> dict:
    """
    ECE = сумма по бинам( доля_наблюдений_в_бине * |observed_rate - mean_predicted| )
    MCE = максимум |observed_rate - mean_predicted| по бинам.
    """
    tbl = calibration_table(y_true, y_prob, n_bins=n_bins, strategy=strategy)
    n_total = tbl["n"].sum()
    tbl["abs_gap"] = (tbl["observed_rate"] - tbl["mean_predicted"]).abs()
    ece = float((tbl["n"] / n_total * tbl["abs_gap"]).sum())
    mce = float(tbl["abs_gap"].max())
    return {"ece": ece, "mce": mce, "table": tbl}


def hosmer_lemeshow_test(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> dict:
    """
    Тест Хосмера-Лемешоу: формальная проверка гипотезы "модель откалибрована".
    H0: наблюдаемые частоты событий соответствуют предсказанным
    вероятностям во всех бинах.

    Статистика: HL = sum_g [ (O_g - E_g)^2 / (E_g * (1 - E_g/n_g)) ]
    ~ chi2(n_bins - 2) при верной H0.

    Малое p-value (< 0.05) -- статистически значимое расхождение между
    предсказанными и фактическими вероятностями (модель плохо
    откалибрована). Тест чувствителен к размеру выборки и способу
    биннинга -- используем как one of several indicators, не как
    единственный критерий.
    """
    tbl = calibration_table(y_true, y_prob, n_bins=n_bins, strategy="quantile")
    hl_stat = 0.0
    for _, row in tbl.iterrows():
        n_g = row["n"]
        o_g = row["n_event"]
        e_g = row["mean_predicted"] * n_g
        denom = e_g * (1 - row["mean_predicted"])
        if denom > EPS:
            hl_stat += (o_g - e_g) ** 2 / denom
    dof = max(len(tbl) - 2, 1)
    p_value = float(1 - stats.chi2.cdf(hl_stat, dof))
    return {"hl_stat": float(hl_stat), "dof": dof, "p_value": p_value}


def calibration_report(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> dict:
    """Сводка метрик калибровки для одной модели/выборки."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    ece_res = expected_calibration_error(y_true, y_prob, n_bins=n_bins)
    hl_res = hosmer_lemeshow_test(y_true, y_prob, n_bins=n_bins)
    return {
        "brier": brier_score_loss(y_true, y_prob),
        "ece": ece_res["ece"],
        "mce": ece_res["mce"],
        "hl_stat": hl_res["hl_stat"],
        "hl_pvalue": hl_res["p_value"],
        "mean_predicted": float(np.mean(y_prob)),
        "mean_observed": float(np.mean(y_true)),
    }


def full_report(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> dict:
    """Объединённый отчёт: дискриминация + калибровка в одном словаре."""
    report = discrimination_report(y_true, y_prob)
    report.update(calibration_report(y_true, y_prob, n_bins=n_bins))
    return report


def compare_models(results: dict[str, dict]) -> pd.DataFrame:
    """
    results: {"model_name": full_report(...), ...}
    Возвращает аккуратную сравнительную таблицу.
    """
    df = pd.DataFrame(results).T
    col_order = ["n_obs", "event_rate", "roc_auc", "gini", "ks", "pr_auc", "brier", "ece", "mce", "hl_stat", "hl_pvalue", "mean_predicted", "mean_observed"]
    col_order = [c for c in col_order if c in df.columns]
    return df[col_order]


# --------------------------------------------------------------------------- #
# 3. Bootstrap-доверительные интервалы (важно при малом числе событий)
# --------------------------------------------------------------------------- #
def bootstrap_metric(y_true: np.ndarray, y_score: np.ndarray, metric_fn, n_boot: int = 1000, ci: float = 0.95, seed: int = 42) -> dict:
    """
    Percentile bootstrap CI для произвольной metric_fn(y_true, y_score).

    На тестовой выборке с малым числом событий (в этой задаче ~90-100
    дефолтов на holdout) точечные оценки Gini/AUC/KS сильно "шумят" --
    без доверительных интервалов легко принять случайные колебания за
    реальное различие качества моделей.
    """
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    n = len(y_true)
    vals = []
    attempts = 0
    while len(vals) < n_boot and attempts < n_boot * 3:
        attempts += 1
        idx = rng.integers(0, n, n)
        if y_true[idx].sum() == 0 or y_true[idx].sum() == n:
            continue  # вырожденный ресэмпл без обоих классов -- пропускаем
        vals.append(metric_fn(y_true[idx], y_score[idx]))
    vals = np.array(vals)
    alpha = (1 - ci) / 2
    return {
        "point": metric_fn(y_true, y_score),
        "mean_boot": float(vals.mean()),
        "std_boot": float(vals.std()),
        "ci_lo": float(np.percentile(vals, alpha * 100)),
        "ci_hi": float(np.percentile(vals, (1 - alpha) * 100)),
        "n_boot": len(vals),
    }


def paired_bootstrap_diff(
    y_true: np.ndarray, score_a: np.ndarray, score_b: np.ndarray, metric_fn, n_boot: int = 1000, ci: float = 0.95, seed: int = 42
) -> dict:
    """
    Парный bootstrap разницы metric(model_a) - metric(model_b) на одних и
    тех же ресэмплированных индексах (обе модели оценены на одной и той же
    тестовой выборке -- сравнение должно быть парным, а не через две
    независимые CI). Если 0 не попадает в CI разницы -- различие
    статистически значимо на заданном уровне.

    Более формальная альтернатива для ROC AUC -- тест ДеЛонга
    для двух коррелированных ROC-кривых; здесь для
    простоты и общности (работает для Gini/KS/PR-AUC/Brier одинаково)
    используется bootstrap.
    """
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    score_a = np.asarray(score_a)
    score_b = np.asarray(score_b)
    n = len(y_true)
    diffs = []
    attempts = 0
    while len(diffs) < n_boot and attempts < n_boot * 3:
        attempts += 1
        idx = rng.integers(0, n, n)
        if y_true[idx].sum() == 0 or y_true[idx].sum() == n:
            continue
        diffs.append(metric_fn(y_true[idx], score_a[idx]) - metric_fn(y_true[idx], score_b[idx]))
    diffs = np.array(diffs)
    alpha = (1 - ci) / 2
    point_diff = metric_fn(y_true, score_a) - metric_fn(y_true, score_b)
    ci_lo, ci_hi = np.percentile(diffs, [alpha * 100, (1 - alpha) * 100])
    return {
        "point_diff": float(point_diff),
        "ci_lo": float(ci_lo),
        "ci_hi": float(ci_hi),
        "significant": bool(ci_lo > 0 or ci_hi < 0),
        "n_boot": len(diffs),
    }


# --------------------------------------------------------------------------- #
# 4. Population Stability Index -- мониторинг дрейфа 
# --------------------------------------------------------------------------- #
def psi(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10) -> float:
    """
    PSI между двумя выборками одного и того же скора/признака (например,
    train vs test, или разработка vs текущий портфель).

    Правило приблизительного толкования (общепринятое в индустрии):
        PSI < 0.1            -- существенных изменений нет
        0.1 <= PSI < 0.25     -- умеренный сдвиг, стоит присмотреться
        PSI >= 0.25            -- существенный сдвиг, модель нуждается
                                  в пересмотре/перекалибровке
    """
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, n_bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf

    exp_counts, _ = np.histogram(expected, bins=edges)
    act_counts, _ = np.histogram(actual, bins=edges)

    exp_pct = np.clip(exp_counts / exp_counts.sum(), EPS, None)
    act_pct = np.clip(act_counts / act_counts.sum(), EPS, None)

    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))

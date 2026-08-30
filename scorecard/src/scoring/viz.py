"""
viz.py
======
Функции отрисовки для ноутбука

Все функции принимают опциональный `ax`; если не передан -- создают
свою фигуру. Возвращают `ax` для дальнейшей кастомизации при необходимости.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import precision_recall_curve, roc_curve

from . import metrics as metrics_mod

PALETTE = {"lr": "#3B6FA0", "gbm": "#D97A3C", "raw": "#999999", "platt": "#3B6FA0", "isotonic": "#59A14F", "perfect": "#444444"}


def plot_roc_comparison(results: dict[str, tuple[np.ndarray, np.ndarray]], ax=None, title: str = "ROC-кривая: сравнение моделей"):
    """results: {"model_name": (y_true, y_score)}."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))
    for name, (y_true, y_score) in results.items():
        fpr, tpr, _ = roc_curve(y_true, y_score)
        gini = metrics_mod.gini_score(y_true, y_score)
        auc = (1 + gini) / 2
        ax.plot(fpr, tpr, lw=2.5, label=f"{name} (AUC={auc:.3f}, Gini={gini:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color="grey", lw=1, label="случайная модель")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(fontsize=9)
    ax.set(aspect="equal")
    sns.despine(ax=ax)
    return ax


def plot_pr_comparison(results: dict[str, tuple[np.ndarray, np.ndarray]], ax=None, title: str = "Precision-Recall кривая"):
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))
    for name, (y_true, y_score) in results.items():
        precision, recall, _ = precision_recall_curve(y_true, y_score)
        pr_auc = metrics_mod.average_precision_score(y_true, y_score)
        ax.plot(recall, precision, lw=2.5, label=f"{name} (PR-AUC={pr_auc:.3f})")
    base_rate = float(np.mean(list(results.values())[0][0]))
    ax.axhline(base_rate, ls="--", color="grey", lw=1, label=f"базовый уровень ({base_rate:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend(fontsize=9)
    sns.despine(ax=ax)
    return ax


def plot_ks_curve(y_true: np.ndarray, y_score: np.ndarray, ax=None, title: str = "KS-статистика"):
    """Кумулятивные распределения score для событий/не-событий + точка максимального разрыва."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 5))
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    order = np.argsort(y_score)
    y_sorted = y_true[order]
    score_sorted = y_score[order]

    cum_event = np.cumsum(y_sorted) / y_sorted.sum()
    cum_nonevent = np.cumsum(1 - y_sorted) / (1 - y_sorted).sum()
    ks_vals = np.abs(cum_event - cum_nonevent)
    ks_idx = np.argmax(ks_vals)

    ax.plot(score_sorted, cum_event, label="Кумулятивная доля событий (default)", color="#D97A3C", lw=2)
    ax.plot(score_sorted, cum_nonevent, label="Кумулятивная доля не-событий", color="#3B6FA0", lw=2)
    ax.vlines(score_sorted[ks_idx], cum_nonevent[ks_idx], cum_event[ks_idx], color="black", lw=2, ls="--")
    ax.annotate(f"KS={ks_vals[ks_idx]:.3f}", xy=(score_sorted[ks_idx], (cum_event[ks_idx] + cum_nonevent[ks_idx]) / 2), xytext=(10, 0), textcoords="offset points", fontsize=11, fontweight="bold")
    ax.set_xlabel("Score (предсказанная вероятность)")
    ax.set_ylabel("Кумулятивная доля")
    ax.set_title(title)
    ax.legend(fontsize=9)
    sns.despine(ax=ax)
    return ax


def plot_score_distribution(y_true: np.ndarray, y_score: np.ndarray, ax=None, title: str = "Распределение скора по классам", bins: int = 40, log_x: bool = False):
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    df = pd.DataFrame({"score": y_score, "target": np.where(np.asarray(y_true) == 1, "default", "no default")})
    sns.histplot(data=df, x="score", hue="target", bins=bins, stat="density", common_norm=False, ax=ax, palette={"default": "#D97A3C", "no default": "#3B6FA0"}, alpha=0.6)
    if log_x:
        ax.set_xscale("log")
    ax.set_title(title)
    sns.despine(ax=ax)
    return ax


def plot_calibration_curve(results: dict[str, tuple[np.ndarray, np.ndarray]], ax=None, n_bins: int = 10, title: str = "Калибровочная кривая (reliability diagram)"):
    """results: {"label": (y_true, y_prob)}."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], ls="--", color="grey", lw=1, label="идеальная калибровка")
    for name, (y_true, y_prob) in results.items():
        tbl = metrics_mod.calibration_table(y_true, y_prob, n_bins=n_bins, strategy="quantile")
        color = PALETTE.get(name.lower(), None)
        ax.plot(tbl["mean_predicted"], tbl["observed_rate"], marker="o", lw=2, label=name, color=color)
    ax.set_xlabel("Средняя предсказанная вероятность в бине")
    ax.set_ylabel("Фактическая частота события в бине")
    ax.set_title(title)
    ax.legend(fontsize=9)
    ax.set(aspect="equal", xlim=(-0.02, None), ylim=(-0.02, None))
    sns.despine(ax=ax)
    return ax


def plot_woe_bins(binner_summary: pd.DataFrame, ax=None, title: str | None = None):
    """binner_summary: WOEBinner.summary_ для одного признака."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4))
    feature = binner_summary["feature"].iloc[0]
    iv = binner_summary["iv_total"].iloc[0]
    x = np.arange(len(binner_summary))
    bars = ax.bar(x, binner_summary["woe"], color=["#B0B0B0" if b == "MISSING" else "#3B6FA0" for b in binner_summary["bin"]])
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(binner_summary["bin"], rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("WOE")
    ax.set_title(title or f"{feature}: WOE по бинам (IV={iv:.3f})")

    ax2 = ax.twinx()
    ax2.plot(x, binner_summary["event_rate"], color="#D97A3C", marker="o", lw=2)
    ax2.set_ylabel("Event rate (default)", color="#D97A3C")
    ax2.tick_params(axis="y", colors="#D97A3C")
    sns.despine(ax=ax, right=False)
    return ax


def plot_iv_bar(iv_table: pd.DataFrame, ax=None, top_k: int = 24, title: str = "Information Value по признакам"):
    if ax is None:
        _, ax = plt.subplots(figsize=(6, max(4, top_k / 2.8)))
    tbl = iv_table.sort_values("iv", ascending=True).tail(top_k)
    colors = ["#B0B0B0" if v < 0.02 else ("#8FBF8F" if v < 0.1 else ("#3B6FA0" if v < 0.3 else "#D97A3C")) for v in tbl["iv"]]
    bars = ax.barh(tbl["feature"], tbl["iv"], color=colors)
    ax.bar_label(bars, tbl["iv"].round(3), fontsize=8, padding=2)
    for thr, lbl in [(0.02, "weak"), (0.1, "medium"), (0.3, "strong")]:
        ax.axvline(thr, color="grey", lw=0.8, ls=":")
    ax.set_xlabel("Information Value")
    ax.set_title(title)
    sns.despine(ax=ax)
    return ax


def plot_lgbm_importance(model, importance_type: str = "gain", top_k: int = 20, ax=None, title: str | None = None):
    if ax is None:
        _, ax = plt.subplots(figsize=(6, top_k / 2.8))
    imps = model.feature_importance(importance_type=importance_type)
    features = np.array(model.feature_name())
    idx = np.argsort(imps)[::-1][:top_k][::-1]
    bars = ax.barh(features[idx], imps[idx], color="#D97A3C")
    ax.bar_label(bars, np.round(imps[idx], 1), fontsize=8, padding=2)
    ax.set_xlabel(importance_type)
    ax.set_title(title or f"LightGBM: важность признаков ({importance_type})")
    sns.despine(ax=ax)
    return ax


def plot_logit_coefficients(model, ax=None, title: str = "Логрегрессия (WOE): коэффициенты"):
    if ax is None:
        _, ax = plt.subplots(figsize=(6, max(3, len(model.params) / 2.5)))
    coefs = model.params.drop("const").sort_values()
    pvals = model.pvalues.drop("const").loc[coefs.index]
    colors = ["#D97A3C" if p > 0.05 else "#3B6FA0" for p in pvals]
    bars = ax.barh(coefs.index, coefs.values, color=colors)
    ax.bar_label(bars, coefs.round(3), fontsize=8, padding=2)
    ax.axvline(0, color="black", lw=0.8)
    ax.margins(x=0.18)
    ax.set_xlabel("Коэффициент (log-odds на единицу WOE)")
    ax.set_title(title)
    sns.despine(ax=ax)
    return ax


def plot_correlation_heatmap(df: pd.DataFrame, features: list[str], ax=None, title: str = "Матрица корреляций сырых признаков"):
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 8))
    corr = df[features].corr()
    sns.heatmap(corr, center=0, cmap="PuOr", vmin=-1, vmax=1, annot=True, fmt=".2f", annot_kws={"size": 7}, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title(title)
    return ax


def plot_psi_over_score(y_expected_score: np.ndarray, y_actual_score: np.ndarray, n_bins: int = 10, ax=None, title: str = "Стабильность скора: train vs test"):
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    edges = np.unique(np.quantile(y_expected_score, np.linspace(0, 1, n_bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    exp_counts, _ = np.histogram(y_expected_score, bins=edges)
    act_counts, _ = np.histogram(y_actual_score, bins=edges)
    exp_pct = exp_counts / exp_counts.sum()
    act_pct = act_counts / act_counts.sum()

    x = np.arange(len(exp_pct))
    width = 0.35
    ax.bar(x - width / 2, exp_pct, width, label="train (expected)", color="#3B6FA0")
    ax.bar(x + width / 2, act_pct, width, label="test (actual)", color="#D97A3C")
    ax.set_xticks(x)
    ax.set_xticklabels([f"bin {i+1}" for i in x])
    ax.set_ylabel("Доля наблюдений")
    psi_val = metrics_mod.psi(y_expected_score, y_actual_score, n_bins=n_bins)
    ax.set_title(f"{title} (PSI={psi_val:.3f})")
    ax.legend(fontsize=9)
    sns.despine(ax=ax)
    return ax


def plot_feature_dendrogram(Z, feature_names: list[str], corr_threshold: float = 0.5, ax=None, title: str = "Дендрограмма признаков (1 - |corr| на WOE)"):
    """
    Дендрограмма иерархической кластеризации признаков. Вертикальная линия
    отмечает порог корреляции, по которому определяются плоские группы
    (`segmentation.feature_groups_from_linkage`) -- всё, что сливается ЛЕВЕЕ
    порога, считается "похожей" группой признаков.
    """
    from scipy.cluster.hierarchy import dendrogram

    if ax is None:
        _, ax = plt.subplots(figsize=(10, 7))
    dendrogram(
        Z,
        labels=feature_names,
        orientation="left",
        ax=ax,
        color_threshold=1 - corr_threshold,
        above_threshold_color="#B0B0B0",
    )
    ax.axvline(1 - corr_threshold, color="#D97A3C", ls="--", lw=1.5, label=f"порог |corr| >= {corr_threshold}")
    ax.set_xlabel("Расстояние (1 - |corr|)")
    ax.set_title(title)
    ax.legend(fontsize=9, loc="lower right")
    sns.despine(ax=ax)
    return ax


def plot_influence_diagnostics(fitted_logit: np.ndarray, cooks_d: np.ndarray, resid_studentized: np.ndarray, y: np.ndarray, ax=None):
    """
    Диагностика влиятельных наблюдений для логрегрессии: квадрат стьюдентизированного
    остатка от предсказанной вероятности (выбросы) и расстояние Кука от
    предсказанной вероятности (влиятельные наблюдения).
    """
    if ax is None:
        _, ax = plt.subplots(1, 2, figsize=(13, 5))
    p_hat = 1 / (1 + np.exp(-fitted_logit))
    colors = np.where(y == 1, "#D97A3C", "#3B6FA0")

    ax[0].scatter(p_hat, resid_studentized ** 2, c=colors, s=10, alpha=0.5)
    ax[0].set_yscale("log")
    ax[0].set_xlabel("Предсказанная вероятность")
    ax[0].set_ylabel("Стьюдентизированный остаток² (лог. шкала)")
    ax[0].set_title("Выбросы (квадрат стьюд. остатка)")

    ax[1].scatter(p_hat, cooks_d, c=colors, s=10, alpha=0.5)
    ax[1].set_xlabel("Предсказанная вероятность")
    ax[1].set_ylabel("Расстояние Кука")
    ax[1].set_title("Влиятельные наблюдения (Cook's distance)")

    from matplotlib.lines import Line2D
    legend_elems = [Line2D([0], [0], marker='o', color='w', markerfacecolor='#D97A3C', label='default=1', markersize=8),
                    Line2D([0], [0], marker='o', color='w', markerfacecolor='#3B6FA0', label='default=0', markersize=8)]
    ax[0].legend(handles=legend_elems, fontsize=9)
    sns.despine(ax=ax[0]); sns.despine(ax=ax[1])
    return ax

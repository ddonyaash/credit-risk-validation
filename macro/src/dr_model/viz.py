"""
viz.py
======
Все графики: ряд DR, факт vs модель, диагностика остатков, ACF/PACF, OOS

"""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import statsmodels.api as sm
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

from .transforms import inv_logit

plt.rcParams["figure.figsize"] = (11, 4)
plt.rcParams["axes.grid"] = True


def plot_dr_series(dr_monthly: pd.Series, dr_quarterly: pd.Series, save: str | None = None) -> None:
    """Исходный ряд DR: месячный и квартальный, с подписью ключевых эпизодов.

    Подписи вычисляются динамически (idxmax/idxmin), а не по захардкоженным индексам -
    иначе правка данных выше по пайплайну рассинхронизирует подпись с фактом.
    """
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(dr_monthly.index, dr_monthly * 100, lw=1, alpha=.55, label="DR месячный")
    ax.plot(dr_quarterly.index.to_timestamp(), dr_quarterly * 100, "o-", lw=2,
            label="DR квартальный (среднее)")
    ax.set_ylabel("DR, %")
    ax.set_title("Default Rate портфеля потребительских кредитов")

    devaluation_peak = dr_quarterly.idxmax()
    covid_window = dr_quarterly.loc["2019Q4":"2021Q1"]
    covid_peak = covid_window.idxmax()

    for period, txt in [(devaluation_peak, "девальвация тенге 2015"), (covid_peak, "COVID-19")]:
        x, y_ = period.to_timestamp(), dr_quarterly.loc[period] * 100
        ax.annotate(txt, (x, y_), xytext=(10, 8), textcoords="offset points", fontsize=8)
    ax.legend()
    plt.tight_layout()
    if save:
        plt.savefig(save, dpi=120, bbox_inches="tight")
    plt.show()


def plot_fact_vs_model(
    actual_logit: pd.Series, fitted_logit: pd.Series,
    title: str = "", save: str | None = None,
) -> None:
    """Факт vs модель + панель ошибок."""
    a, f = inv_logit(actual_logit) * 100, inv_logit(fitted_logit) * 100
    idx = a.index.to_timestamp()
    fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                           gridspec_kw={"height_ratios": [3, 1]})
    ax[0].plot(idx, a, "o-", lw=2, label="Факт DR")
    ax[0].plot(idx, f, "s--", lw=2, label="Модель DR")
    ax[0].set_ylabel("DR, %")
    ax[0].set_title(title or "Default Rate: факт vs модель")
    ax[0].legend()
    ax[1].bar(idx, a - f, width=60, color="tab:red", alpha=.65)
    ax[1].axhline(0, color="k", lw=.8)
    ax[1].set_ylabel("Ошибка, п.п.")
    plt.tight_layout()
    if save:
        plt.savefig(save, dpi=120, bbox_inches="tight")
    plt.show()


def plot_residual_diagnostics(model, fitted_logit: pd.Series, save: str | None = None) -> None:
    """Три панели: факт-модель, остатки, Q-Q."""
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
    a = inv_logit(model.model.endog) * 100
    f = inv_logit(fitted_logit) * 100
    lim = [min(a.min(), f.min()) - .5, max(a.max(), f.max()) + .5]
    ax[0].scatter(f, a)
    ax[0].plot(lim, lim, "k--", lw=.8)
    ax[0].set_xlabel("Модель, %"); ax[0].set_ylabel("Факт, %"); ax[0].set_title("Факт vs модель")
    ax[1].scatter(f, model.resid)
    ax[1].axhline(0, color="k", lw=.8)
    ax[1].set_xlabel("Модель DR, %"); ax[1].set_ylabel("Остаток (логит)")
    ax[1].set_title("Остатки")
    sm.qqplot(model.resid, line="s", ax=ax[2])
    ax[2].set_title("Q-Q остатков")
    plt.tight_layout()
    if save:
        plt.savefig(save, dpi=120, bbox_inches="tight")
    plt.show()


def plot_acf_pacf(series: pd.Series, lags: int = 10, save: str | None = None) -> None:
    """ACF/PACF - для оценки структуры автокорреляции ряда или остатков."""
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.4))
    plot_acf(series.dropna(), lags=lags, ax=ax[0])
    plot_pacf(series.dropna(), lags=lags, ax=ax[1], method="ywm")
    plt.tight_layout()
    if save:
        plt.savefig(save, dpi=120, bbox_inches="tight")
    plt.show()


def plot_oos(oos_df: pd.DataFrame, save: str | None = None) -> None:
    """Out-of-sample прогноз против факта."""
    idx = oos_df["period"].apply(lambda p: p.to_timestamp())
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(idx, oos_df["actual_DR"] * 100, "o-", lw=2, label="Факт")
    ax.plot(idx, oos_df["pred_DR"] * 100, "s--", lw=2, label="OOS прогноз")
    ax.set_ylabel("DR, %")
    ax.set_title("Out-of-sample: прогноз на 1 квартал вперёд (expanding window)")
    ax.legend()
    plt.tight_layout()
    if save:
        plt.savefig(save, dpi=120, bbox_inches="tight")
    plt.show()

"""
validation.py
=============
Метрики в п.п. DR, два вида out-of-sample бэктеста, сценарный прогноз для IFRS 9

"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .transforms import inv_logit, shift_feature


def metrics_pp(actual_logit: pd.Series, fitted_logit: pd.Series) -> dict:
    """MAE / RMSE / MAPE в процентных пунктах DR (после обратного логит-преобразования).

    Ошибка "0.6 п.п. DR" интерпретируема, ошибка "0.11 логита" - нет.
    """
    a, f = inv_logit(actual_logit), inv_logit(fitted_logit)
    err = a - f
    return {
        "MAE_pp": round(np.abs(err).mean() * 100, 3),
        "RMSE_pp": round(np.sqrt((err ** 2).mean()) * 100, 3),
        "MAPE_%": round((np.abs(err) / a).mean() * 100, 2),
        "bias_pp": round(err.mean() * 100, 3),
    }


def expanding_window_oos(
    y: pd.Series, design: pd.DataFrame, cols: list[str], horizon: int = 6,
) -> pd.DataFrame:
    """Out-of-sample прогноз на 1 шаг вперед с расширяющимся окном - бэктест спецификации.

    Параметры честно переобучаются только на данных до момента прогноза. Но признаки
    тестовой точки -  уже сдвинутые лид-признаки, построенные один раз из полного
    macro: для лида +2/+3 они физически равны реализованным будущим значениям, которых
    на дату "прогноза" в реальности ещё не существовало бы. Значит функция отвечает на
    вопрос "устойчива ли связь macro->DR", а не "насколько точен прогноз в реальном
    времени" - для честной real-time оценки  `expanding_window_oos_realtime`.

    Обычная кросс-валидация с перемешиванием здесь неприменима: наблюдения упорядочены
    во времени и автокоррелированы, случайные фолды дали бы оптимистично смещенную оценку.
    """
    data = pd.concat([y.rename("y"), design], axis=1).dropna()
    rows = []
    for i in range(len(data) - horizon, len(data)):
        train, test = data.iloc[:i], data.iloc[i : i + 1]
        model = sm.OLS(train["y"], sm.add_constant(train[cols])).fit()
        pred_logit = model.params["const"] + sum(
            model.params[c] * test[c].values[0] for c in cols
        )
        rows.append({
            "period": test.index[0],
            "actual_DR": float(inv_logit(test["y"].values[0])),
            "pred_DR": float(inv_logit(pred_logit)),
            "n_train": len(train),
        })
    out = pd.DataFrame(rows)
    out["error_pp"] = (out["actual_DR"] - out["pred_DR"]) * 100
    return out


def expanding_window_oos_realtime(
    y: pd.Series, raw_features: pd.DataFrame, spec: dict[str, int], horizon: int = 6,
) -> pd.DataFrame:
    """Честный real-time OOS: лид-признаки заменены наивным (persistence) прогнозом.

    Для лид-признака X(t+sh) на момент принятия решения t подставляется НЕ реализованное
    будущее значение, а последнее известное на момент t значение того же сырого фактора
    ("будет как сейчас"). Разница между ошибкой этой функции и `expanding_window_oos` -
    цена неопределённости самого макропрогноза, отдельно от ошибки спецификации.

    Parameters
    ----------
    raw_features : pd.DataFrame
        несдвинутые признаки (выход `build_features`), не design-матрица.
    """
    design_realized = pd.DataFrame(
        {f"{f}|s{sh:+d}": shift_feature(raw_features[f], sh) for f, sh in spec.items()}
    )
    cols = list(design_realized.columns)
    data = pd.concat([y.rename("y"), design_realized], axis=1).dropna()

    rows = []
    for i in range(len(data) - horizon, len(data)):
        t = data.index[i]
        train = data.iloc[:i]
        model = sm.OLS(train["y"], sm.add_constant(train[cols])).fit()

        pred_logit = model.params["const"]
        for f, sh in spec.items():
            naive_value = raw_features[f].loc[t]
            pred_logit += model.params[f"{f}|s{sh:+d}"] * naive_value

        rows.append({
            "period": t,
            "actual_DR": float(inv_logit(data.loc[t, "y"])),
            "pred_DR_realtime": float(inv_logit(pred_logit)),
        })
    out = pd.DataFrame(rows)
    out["error_pp"] = (out["actual_DR"] - out["pred_DR_realtime"]) * 100
    return out


def compare_models(
    y: pd.Series, design: pd.DataFrame, candidates: dict[str, list[str]],
    horizon: int = 6, hac_lags: int = 3,
) -> pd.DataFrame:
    """Сравнение нескольких спецификаций: in-sample против out-of-sample (бэктест спецификации)."""
    from .diagnostics import fit_hac

    data = pd.concat([y.rename("y"), design], axis=1).dropna()
    rows = []
    for name, cols in candidates.items():
        model = fit_hac(data["y"], data[cols], maxlags=hac_lags)
        ins = metrics_pp(data["y"], model.fittedvalues)
        oos = expanding_window_oos(y, design, cols, horizon)
        rows.append({
            "модель": name, "k": len(cols), "adj_R2": round(model.rsquared_adj, 3),
            "MAE_in_pp": ins["MAE_pp"], "MAE_oos_pp": round(oos["error_pp"].abs().mean(), 3),
            "bias_oos_pp": round(oos["error_pp"].mean(), 3),
        })
    return pd.DataFrame(rows).sort_values("MAE_oos_pp").reset_index(drop=True)


def scenario_forecast(model, cols: list[str], scenarios: dict[str, dict]) -> pd.DataFrame:
    """Прогноз DR под макросценарии - то, ради чего модель строится для IFRS 9.

    Parameters
    ----------
    scenarios : dict
        {'название сценария': {'имя_регрессора': значение, ...}}
    """
    rows = []
    for name, values in scenarios.items():
        logit_pred = model.params["const"] + sum(model.params[c] * values[c] for c in cols)
        rows.append({"сценарий": name, **{c: values[c] for c in cols},
                     "DR_прогноз_%": round(float(inv_logit(logit_pred)) * 100, 2)})
    return pd.DataFrame(rows)


def outlier_influence(
    y: pd.Series, design: pd.DataFrame, cols: list[str], drop_period: str,
    hac_lags: int = 3,
) -> pd.DataFrame:
    """Насколько модель зависит от одного наблюдения (leave-one-out по периоду).

    Нужна, когда тест Jarque-Bera отвергает нормальность остатков: важно различать
    две принципиально разные ситуации -
      (а) модель хрупкая, и удаление точки заметно двигает коэффициенты;
      (б) модель устойчива, а ненормальность вызвана единственным выбросом в хвосте
          (типично для короткой выборки с кризисным эпизодом).

    Возвращает сравнение коэффициентов, adj R2 и p-значения JB на полной выборке
    и без указанного периода.
    """
    from .diagnostics import fit_hac, residual_diagnostics

    data = pd.concat([y.rename("y"), design], axis=1).dropna()
    sub = data.drop(index=pd.Period(drop_period, freq="Q"))

    full = fit_hac(data["y"], data[cols], maxlags=hac_lags)
    drop = fit_hac(sub["y"], sub[cols], maxlags=hac_lags)

    rows = []
    for c in cols:
        change_pct = (drop.params[c] - full.params[c]) / abs(full.params[c]) * 100
        rows.append({
            "переменная": c,
            "β (полная выборка)": round(full.params[c], 5),
            f"β (без {drop_period})": round(drop.params[c], 5),
            "изменение, %": round(change_pct, 1),
            f"p (без {drop_period})": round(drop.pvalues[c], 4),
        })
    out = pd.DataFrame(rows)
    out.attrs["adj_R2_full"] = round(full.rsquared_adj, 3)
    out.attrs["adj_R2_drop"] = round(drop.rsquared_adj, 3)
    out.attrs["JB_p_full"] = round(residual_diagnostics(full, data[cols], bg_lags=hac_lags)["JB_p"], 4)
    out.attrs["JB_p_drop"] = round(residual_diagnostics(drop, sub[cols], bg_lags=hac_lags)["JB_p"], 4)
    return out

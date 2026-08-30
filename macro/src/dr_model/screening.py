"""
screening.py
============
Перебор лагов/лидов макро-признаков и фильтр по экономическому знаку

"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .transforms import shift_feature

# Ожидаемый знак коэффициента при регрессии logit(DR) на фактор.
#   -1 : рост фактора снижает дефолтность  (рост экономики, доходов, экспорта)
#   +1 : рост фактора повышает дефолтность (инфляция, девальвация, ставки)
# Знаки фиксируются до просмотра данных - главный барьер против ложных корреляций.
#
# Словарь содержит 27 из 110 построенных признаков
# (build_features создает по 2 трансформации на каждый из 55 сырых рядов). Это не отсев
# по тесту, а заранее (pre-registration) отобранный список показателей, для которых есть
# содержательная экономическая гипотеза о знаке. Остальные 83 признака (кросс-курсы,
# отраслевые ntrade-индикаторы и т.д.) не участвуют в скрининге знаков - потому что их нет в этом словаре.
EXPECTED_SIGNS: dict[str, int] = {
    "real_gdp__yoy": -1, "GDD_R__yoy": -1, "GDD_Min_R__yoy": -1, "GDD_Con_R__yoy": -1,
    "GDD_Trd_R__yoy": -1, "GDD_Man_R__yoy": -1,
    "Rwage_q__yoy": -1, "Rincpop_q__yoy": -1, "Rexppop_q__yoy": -1,
    "imp__yoy": -1, "exp__yoy": -1, "poil__yoy": -1, "index_stock_weighted__yoy": -1,
    "cpi__lvl": +1, "cpi__d4": +1, "GDP_DEF__lvl": +1,
    "usdkzt__yoy": +1, "eurkzt__yoy": +1, "rurkzt__yoy": +1,
    "rate_kzt_indv_0y_1y__lvl": +1, "rate_kzt_indv_1y_iy__lvl": +1,
    "rate_kzt_indv_0y_1y__d4": +1, "rate_kzt_indv_1y_iy__d4": +1,
    "tonia_rate__lvl": +1, "tonia_rate__d4": +1,
    "govsec_rate_kzt_3m__lvl": +1, "govsec_rate_kzt_1y__lvl": +1,
}


def screen_shifts(
    y: pd.Series, features: pd.DataFrame,
    shifts: range = range(-4, 5), min_obs: int = 18,
) -> pd.DataFrame:
    """Корреляция каждого признака с таргетом на каждом сдвиге.

    shift > 0 - лид (макро из будущего), shift < 0 - лаг.

    Returns
    -------
    DataFrame [feature, shift, corr, n, abs_corr]
    """
    rows = []
    for c in features.columns:
        for sh in shifts:
            joined = pd.concat([y, shift_feature(features[c], sh)], axis=1).dropna()
            joined.columns = ["y", "x"]
            if len(joined) < min_obs:
                continue
            rows.append({"feature": c, "shift": sh,
                        "corr": joined["y"].corr(joined["x"]), "n": len(joined)})
    out = pd.DataFrame(rows)
    out["abs_corr"] = out["corr"].abs()
    return out


def best_shift_per_feature(screen: pd.DataFrame) -> pd.DataFrame:
    """Для каждого признака - сдвиг с максимальной |корреляцией|."""
    idx = screen.groupby("feature")["abs_corr"].idxmax()
    return screen.loc[idx].sort_values("abs_corr", ascending=False)


def apply_sign_filter(
    screen: pd.DataFrame, expected: dict[str, int] | None = None,
) -> pd.DataFrame:
    """Оставляет (признак, сдвиг) со знаком, совпавшим с экономическим ожиданием.

    Возвращает по одной строке на признак словаря `expected` - с максимальной
    |корреляцией| среди сдвигов с правильным знаком, либо статусом "отбракован".
    """
    expected = EXPECTED_SIGNS if expected is None else expected
    rows = []
    for feat, exp_sign in expected.items():
        sub = screen[screen["feature"] == feat]
        if sub.empty:
            continue
        ok = sub[np.sign(sub["corr"]) == exp_sign]
        if ok.empty:
            best_wrong = sub.loc[sub["abs_corr"].idxmax()]
            rows.append({"feature": feat, "expected_sign": exp_sign, "shift": np.nan,
                        "corr": np.nan, "status": "отбракован: знак не совпал",
                        "wrong_sign_corr": round(best_wrong["corr"], 3)})
        else:
            b = ok.loc[ok["abs_corr"].idxmax()]
            rows.append({"feature": feat, "expected_sign": exp_sign,
                        "shift": int(b["shift"]), "corr": round(b["corr"], 3),
                        "status": "принят", "wrong_sign_corr": np.nan})
    return pd.DataFrame(rows).sort_values("corr", key=lambda s: s.abs(), ascending=False)


# Признаки-прокси линейного тренда: накопленные индексы, чей уровень монотонно растёт.
# Исключаются из отбора до перебора моделей - см. diagnostics.trend_proxy_check.
# cpi__lvl: |corr| с линейным трендом = 0.966 (следующий кандидат - 0.73).
TREND_PROXY_FEATURES: tuple[str, ...] = ("cpi__lvl", "GDP_DEF__lvl")


def drop_trend_proxies(spec: dict[str, int],
                       proxies: tuple[str, ...] = TREND_PROXY_FEATURES) -> dict[str, int]:
    """Убирает из спецификации признаки-прокси тренда (см. TREND_PROXY_FEATURES)."""
    return {k: v for k, v in spec.items() if k not in proxies}

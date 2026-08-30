"""
data.py
=======
Загрузка макроданных и Default Rate, выравнивание частот для задачи макро-DR

"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

MACRO_SHEET = "Sheet5"

# Два горизонтальных блока на одном листе: (строка кварталов, первая строка данных, последняя)
_MACRO_BLOCKS = [(2, 3, 62), (66, 68, 126)]

# Показатели, уже выраженные в процентах (ставки/индексы) - для них берём уровень и годовое
# изменение, а не темп прироста (см. transforms.build_features).
RATE_LIKE_KEYS = (
    "rate", "tonia", "fed_fund", "GDP_DEF", "cpi",
    "realest_resed_prim", "realest_resed_sec", "realest_comm", "ntrade",
)


def is_rate_like(name: str) -> bool:
    """True, если показатель - ставка/индекс в процентах (а не уровневый ряд)."""
    return any(k in name for k in RATE_LIKE_KEYS)


@dataclass
class DRDataset:
    """Контейнер для выровненных данных задачи."""

    macro: pd.DataFrame       # [квартал x показатель], PeriodIndex freq='Q'
    dr_quarterly: pd.Series   # DR, усреднённый по кварталам - модельная выборка
    dr_monthly: pd.Series     # DR, исходная месячная частота - только для графиков

    def summary(self) -> pd.Series:
        return pd.Series({
            "n_macro_features": self.macro.shape[1],
            "macro_start": str(self.macro.index.min()),
            "macro_end": str(self.macro.index.max()),
            "n_dr_quarterly": len(self.dr_quarterly),
            "dr_start": str(self.dr_quarterly.index.min()),
            "dr_end": str(self.dr_quarterly.index.max()),
        })


def _quarter_to_period(label: str) -> pd.Period:
    """'Q1-2010' -> Period('2010Q1')."""
    q, year = label.split("-")
    return pd.Period(f"{year}Q{q[1]}", freq="Q")


def _parse_block(raw: pd.DataFrame, qrow: int, r0: int, r1: int) -> pd.DataFrame:
    """Разбирает один горизонтальный блок листа в таблицу [показатель x квартал]."""
    quarters = [str(x) for x in raw.iloc[qrow, 4:].tolist() if str(x) != "nan"]
    block = raw.iloc[r0 : r1 + 1, :]
    block = block[block.iloc[:, 3].notna()]  # колонка 3 - техническое имя показателя
    out = pd.DataFrame(
        block.iloc[:, 4 : 4 + len(quarters)].values,
        index=block.iloc[:, 3].values,
        columns=quarters,
    )
    return out.apply(pd.to_numeric, errors="coerce")


def load_macro(path: str | Path = "data/макро.xlsx", min_obs: int = 30) -> pd.DataFrame:
    """Читает макрофакторы из двухблочного листа Excel.

    Parameters
    ----------
    min_obs : int
        Минимум непропущенных наблюдений, чтобы оставить показатель. Часть рядов
        (govsec_rate_usd_*) имеют всего 16 точек из 52 - на них нельзя строить YoY.

    Returns
    -------
    DataFrame [квартал x показатель], индекс - PeriodIndex freq='Q'.
    """
    raw = pd.read_excel(path, sheet_name=MACRO_SHEET, header=None)
    macro = pd.concat([_parse_block(raw, *b) for b in _MACRO_BLOCKS], axis=1)
    macro = macro[macro.index != "macroparameter"]
    macro.columns = [_quarter_to_period(c) for c in macro.columns]
    macro = macro.sort_index(axis=1).T
    keep = macro.columns[macro.notna().sum() >= min_obs]
    return macro[keep]


def load_dr(path: str | Path = "data/DR тест.csv") -> pd.Series:
    """Читает месячный Default Rate (одна строка-сегмент, даты в шапке)."""
    dr = pd.read_csv(path, encoding="cp1251").set_index("segment_merged").T
    dr.index = pd.to_datetime(dr.index, format="%d.%m.%Y")
    return dr.iloc[:, 0].rename("DR").astype(float)


def dr_to_quarterly(dr_monthly: pd.Series) -> pd.Series:
    """Агрегирует месячный DR в квартальный усреднением.

    Не интерполяция макро в месяцы: это дало бы 81 "наблюдение" при 27 фактически
    независимых точках - заниженные стандартные ошибки, ложная значимость факторов.
    """
    return dr_monthly.groupby(dr_monthly.index.to_period("Q")).mean()


def load_dataset(
    macro_path: str | Path = "data/макро.xlsx",
    dr_path: str | Path = "data/DR тест.csv",
) -> DRDataset:
    """Загружает и выравнивает все данные задачи в один контейнер."""
    macro = load_macro(macro_path)
    dr_m = load_dr(dr_path)
    return DRDataset(macro=macro, dr_quarterly=dr_to_quarterly(dr_m), dr_monthly=dr_m)

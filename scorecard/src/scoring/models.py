"""
models.py
=========
Две модели скоринга + пайплайн отбора признаков для логрегрессии.

1) Логистическая регрессия на WOE-признаках (`fit_logistic_woe`)
   -----------------------------------------------------------
   Обучается через statsmodels.Logit, чтобы получить полный набор
   статистических показателей (коэффициенты, std err, z-статистики,
   p-values, доверительные интервалы, McFadden pseudo-R2).

   Отбор признаков идёт в три шага:
     a) IV-фильтр -- отбрасываем признаки с IV < iv_threshold (шум);
     b) VIF-фильтр -- жадно убираем признак с наибольшим VIF, пока
        максимальный VIF не станет ниже vif_threshold (контроль
        мультиколлинеарности, которая после WOE обычно слабее, чем в
        сырых признаках);
     c) backward elimination по p-value -- убираем наименее значимый
        признак (p > p_threshold), пока все оставшиеся не значимы
        на заданном уровне.

   Дополнительно: `check_coefficient_signs` проверяет, что все
   коэффициенты имеют одинаковый (ожидаемый) знак --  стандартная
   диагностика скоркарты: раз WOE каждого отдельного признака уже
   монотонно ориентирован (выше WOE = ниже риск), в правильно
   специфицированной модели коэффициент при WOE должен быть
   отрицательным (таргет=1 значит дефолт: выше WOE -> ниже логит
   дефолта). Положительный коэффициент = красный флаг (остаточная
   мультиколлинеарность / плохой бин).

2) LightGBM (`tune_lightgbm`, `fit_lightgbm_final`)
   -------------------------------------------------
   Нелинейная модель на сырых признаках (пропуски и выбросы бустинг
   обрабатывает нативно). Гиперпараметры подбираются
   через Optuna по 5-fold Stratified CV (метрика -- AUC)
   на train-выборке. Финальное число деревьев
   выбирается через early stopping на отдельной valid-выборке.

Обе модели возвращают "сырые" вероятности -- калибровку поверх них
делает отдельный модуль `calibration.py`.
"""
from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import statsmodels.api as sm
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression as SkLogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor

optuna.logging.set_verbosity(optuna.logging.WARNING)


# =========================================================================== #
# 1. Логистическая регрессия на WOE
# =========================================================================== #
def compute_vif(X: pd.DataFrame) -> pd.Series:
    """VIF для каждого столбца X (без константы -- добавляется внутри)."""
    Xc = sm.add_constant(X, has_constant="add")
    vifs = {
        col: variance_inflation_factor(Xc.values, i + 1)  # +1: пропускаем константу
        for i, col in enumerate(X.columns)
    }
    return pd.Series(vifs).sort_values(ascending=False)


def select_by_iv(iv_table: pd.DataFrame, iv_threshold: float = 0.02) -> list[str]:
    """Отбрасывает признаки с IV < iv_threshold (см. woe.iv_strength_label)."""
    return iv_table.loc[iv_table["iv"] >= iv_threshold, "feature"].tolist()


def select_by_vif(X: pd.DataFrame, features: list[str], vif_threshold: float = 5.0, verbose: bool = False) -> tuple[list[str], pd.DataFrame]:
    """
    Жадно убирает признак с наибольшим VIF, пока max(VIF) <= vif_threshold.
    Возвращает финальный список признаков и лог удалений.
    """
    features = list(features)
    log_rows = []
    while len(features) > 1:
        vifs = compute_vif(X[features])
        max_vif = vifs.iloc[0]
        if max_vif <= vif_threshold:
            break
        dropped = vifs.index[0]
        log_rows.append({"dropped_feature": dropped, "vif": max_vif})
        if verbose:
            print(f"  VIF-фильтр: убираем {dropped} (VIF={max_vif:.2f})")
        features.remove(dropped)
    return features, pd.DataFrame(log_rows)


def backward_elimination_logit(
    X: pd.DataFrame, y: pd.Series, features: list[str], p_threshold: float = 0.05, min_features: int = 3, verbose: bool = False
) -> tuple["sm.discrete.discrete_model.BinaryResultsWrapper", list[str], pd.DataFrame]:
    """
    Пошаговое обратное исключение признаков по p-value статистики Вальда.
    Возвращает финальную обученную модель statsmodels, список признаков и лог исключений.
    """
    features = list(features)
    log_rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        while True:
            X_design = sm.add_constant(X[features], has_constant="add")
            model = sm.Logit(y, X_design).fit(disp=0)
            pvalues = model.pvalues.drop("const")
            worst_p = pvalues.max()
            if worst_p <= p_threshold or len(features) <= min_features:
                break
            worst_feature = pvalues.idxmax()
            log_rows.append({"dropped_feature": worst_feature, "p_value": worst_p})
            if verbose:
                print(f"  Backward elimination: убираем {worst_feature} (p={worst_p:.4f})")
            features.remove(worst_feature)
    return model, features, pd.DataFrame(log_rows)


def check_coefficient_signs(model: "sm.discrete.discrete_model.BinaryResultsWrapper", expected_sign: int = -1) -> pd.DataFrame:
    """
    Проверка знаков коэффициентов при WOE-признаках. При target=1=дефолт
    и WOE = ln(nonevent/event) ожидаемый знак -- отрицательный (expected_sign=-1)
    для каждого признака: чем "безопаснее" бин (выше WOE), тем ниже логит дефолта.
    """
    coefs = model.params.drop("const")
    ok = np.sign(coefs) == expected_sign
    return pd.DataFrame({"coef": coefs, "expected_sign": expected_sign, "sign_ok": ok})


def fit_logistic_woe(
    X_woe_train: pd.DataFrame,
    y_train: pd.Series,
    iv_table: pd.DataFrame,
    iv_threshold: float = 0.02,
    vif_threshold: float = 5.0,
    p_threshold: float = 0.05,
    verbose: bool = True,
) -> dict:
    """
    Полный пайплайн: IV-фильтр -> VIF-фильтр -> backward elimination -> финальная модель.
    Возвращает словарь с моделью и всеми промежуточными логами (нужно для
    "полного описания этапов отбора переменных" из задания).
    """
    iv_selected = select_by_iv(iv_table, iv_threshold)
    if verbose:
        print(f"[1/3] IV-фильтр (>= {iv_threshold}): {len(iv_selected)} из {len(iv_table)} признаков прошли")

    vif_selected, vif_log = select_by_vif(X_woe_train, iv_selected, vif_threshold, verbose=verbose)
    if verbose:
        print(f"[2/3] VIF-фильтр (<= {vif_threshold}): осталось {len(vif_selected)} признаков, убрано {len(vif_log)}")

    model, final_features, be_log = backward_elimination_logit(X_woe_train, y_train, vif_selected, p_threshold, verbose=verbose)
    if verbose:
        print(f"[3/3] Backward elimination (p <= {p_threshold}): осталось {len(final_features)} признаков, убрано {len(be_log)}")

    sign_check = check_coefficient_signs(model)
    final_vif = compute_vif(X_woe_train[final_features])

    return {
        "model": model,
        "features": final_features,
        "iv_selected": iv_selected,
        "vif_log": vif_log,
        "backward_elim_log": be_log,
        "sign_check": sign_check,
        "final_vif": final_vif,
    }


def predict_logit(model, X_woe: pd.DataFrame, features: list[str]) -> np.ndarray:
    X_design = sm.add_constant(X_woe[features], has_constant="add")
    # выравниваем порядок столбцов под обученную модель на случай разного порядка
    X_design = X_design[model.params.index]
    return model.predict(X_design).to_numpy()


def fit_raw_logistic_baseline(X_train: pd.DataFrame, y_train: pd.Series, features: list[str], winsor_q: tuple[float, float] = (0.01, 0.99)) -> dict:
    """
    "Наивный" baseline без WOE: winsorization по перцентилям (обрезка
    экстремальных значений на границы winsor_q, посчитанные НА TRAIN) +
    медианная импутация + стандартизация + sklearn LogisticRegression(L2)
    на сырых признаках.

    """
    X_use = X_train[features].copy()
    clip_lo = clip_hi = None
    if winsor_q is not None:
        clip_lo = X_use.quantile(winsor_q[0])
        clip_hi = X_use.quantile(winsor_q[1])
        X_use = X_use.clip(lower=clip_lo, upper=clip_hi, axis=1)

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_imp = imputer.fit_transform(X_use)
    X_scaled = scaler.fit_transform(X_imp)

    model = SkLogisticRegression(C=1.0, max_iter=2000, random_state=42)
    model.fit(X_scaled, y_train)
    return {"model": model, "imputer": imputer, "scaler": scaler, "features": features, "clip_lo": clip_lo, "clip_hi": clip_hi}


def predict_raw_logistic_baseline(pipeline: dict, X: pd.DataFrame) -> np.ndarray:
    X_use = X[pipeline["features"]]
    if pipeline.get("clip_lo") is not None:
        X_use = X_use.clip(lower=pipeline["clip_lo"], upper=pipeline["clip_hi"], axis=1)
    X_imp = pipeline["imputer"].transform(X_use)
    X_scaled = pipeline["scaler"].transform(X_imp)
    return pipeline["model"].predict_proba(X_scaled)[:, 1]


def forward_select_logit(X: pd.DataFrame, y: pd.Series, candidates: list[str], p_threshold: float = 0.05, max_vars: int = 15) -> list[str]:
    """
    Пошаговое прямое включение (forward selection): на каждом шаге
    добавляется кандидат, дающий наименьший p-value среди уже отобранных +
    этот кандидат; останавливается, когда лучший оставшийся кандидат уже
    не проходит p_threshold. Используется как независимая перекрёстная
    проверка backward elimination.
    """
    selected: list[str] = []
    remaining = list(candidates)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        while remaining and len(selected) < max_vars:
            best_p, best_feat = 1.0, None
            for feat in remaining:
                trial = selected + [feat]
                X_design = sm.add_constant(X[trial], has_constant="add")
                try:
                    model = sm.Logit(y, X_design).fit(disp=0)
                except Exception:
                    continue
                p = model.pvalues[feat]
                if p < best_p:
                    best_p, best_feat = p, feat
            if best_feat is not None and best_p <= p_threshold:
                selected.append(best_feat)
                remaining.remove(best_feat)
            else:
                break
    return selected


def classification_table(y_true: np.ndarray, p: np.ndarray, cutoff: float) -> dict:
    """
    Матрица ошибок (confusion matrix) при заданном пороге отсечения +
    чувствительность/специфичность
    """
    y_true = np.asarray(y_true)
    pred = (np.asarray(p) >= cutoff).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    specificity = tn / (fp + tn) if (fp + tn) > 0 else np.nan
    return {
        "cutoff": cutoff,
        "TP": tp, "FN": fn, "FP": fp, "TN": tn,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "overall_accuracy": (tp + tn) / len(y_true),
    }


# =========================================================================== #
# 2. LightGBM
# =========================================================================== #
LGB_BASE_PARAMS = {
    "objective": "binary",
    "metric": "auc",
    "verbosity": -1,
    "seed": 42,
    "deterministic": True,
}


def _lgb_objective(trial: "optuna.Trial", X_train: pd.DataFrame, y_train: pd.Series, n_splits: int = 5) -> float:
    params = dict(LGB_BASE_PARAMS)
    params.update(
        {
            "num_leaves": trial.suggest_int("num_leaves", 7, 47),
            "max_depth": trial.suggest_int("max_depth", 2, 5),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 20, 200),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.6, 1.0),
            "bagging_freq": 1,
            "lambda_l1": trial.suggest_float("lambda_l1", 1e-3, 10.0, log=True),
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 10.0, log=True),
            "min_gain_to_split": trial.suggest_float("min_gain_to_split", 0.0, 0.5),
        }
    )

    dtrain = lgb.Dataset(X_train, y_train)
    cv_results = lgb.cv(
        params,
        dtrain,
        num_boost_round=3000,
        nfold=n_splits,
        stratified=True,
        seed=42,
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    auc_key = [k for k in cv_results if k.endswith("mean") and "auc" in k][0]
    best_auc = max(cv_results[auc_key])
    trial.set_user_attr("best_num_boost_round", int(np.argmax(cv_results[auc_key]) + 1))
    return best_auc


def tune_lightgbm(X_train: pd.DataFrame, y_train: pd.Series, n_trials: int = 40, n_splits: int = 5, seed: int = 42) -> optuna.Study:
    """
    Optuna-тюнинг гиперпараметров LightGBM по CV на train
    """
    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(lambda t: _lgb_objective(t, X_train, y_train, n_splits=n_splits), n_trials=n_trials, show_progress_bar=False)
    return study


def fit_lightgbm_final(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_valid: pd.DataFrame,
    y_valid: pd.Series,
    best_params: dict,
    num_boost_round: int = 3000,
    early_stopping_rounds: int = 50,
) -> lgb.Booster:
    """Финальное обучение на train с ранней остановкой по отдельной valid-выборке."""
    params = dict(LGB_BASE_PARAMS)
    params.update(best_params)

    dtrain = lgb.Dataset(X_train, y_train)
    dvalid = lgb.Dataset(X_valid, y_valid, reference=dtrain)

    model = lgb.train(
        params,
        dtrain,
        num_boost_round=num_boost_round,
        valid_sets=[dvalid],
        valid_names=["valid"],
        callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False), lgb.log_evaluation(0)],
    )
    return model


def cv_auc_manual(X: pd.DataFrame, y: pd.Series, params: dict, n_splits: int = 5, seed: int = 42) -> dict:
    """
    Ручная k-fold CV (не через lgb.cv) -- используется как независимая
    проверка/устойчивость итоговых гиперпараметров и для доверительного
    интервала AUC на train (не для выбора модели).
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    aucs = []
    p = dict(LGB_BASE_PARAMS)
    p.update(params)
    for train_idx, test_idx in skf.split(X, y):
        dtr = lgb.Dataset(X.iloc[train_idx], y.iloc[train_idx])
        dte = lgb.Dataset(X.iloc[test_idx], y.iloc[test_idx], reference=dtr)
        booster = lgb.train(p, dtr, num_boost_round=3000, valid_sets=[dte], callbacks=[lgb.early_stopping(50, verbose=False)])
        preds = booster.predict(X.iloc[test_idx], num_iteration=booster.best_iteration)
        aucs.append(roc_auc_score(y.iloc[test_idx], preds))
    return {"mean_auc": float(np.mean(aucs)), "std_auc": float(np.std(aucs)), "fold_aucs": aucs}

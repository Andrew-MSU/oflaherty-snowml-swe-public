"""Fixed-hyperparameter XGBoost, LightGBM, and CatBoost regressors."""

from __future__ import annotations

import os

MODEL_ORDER = ("xgboost", "lightgbm", "catboost")

MODEL_LABELS = {
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "catboost": "CatBoost",
    "ensemble": "Ensemble",
    "raw_hrrr": "Raw HRRR",
}


def resolve_n_jobs(n_jobs: int | None) -> int:
    if n_jobs is None or int(n_jobs) < 0:
        return os.cpu_count() or 1
    return int(n_jobs)


def make_regressor(name: str, model_cfg: dict, *, seed: int, n_jobs: int, n_estimators: int | None = None):
    """Build one tree model. A new instance is required for every fold."""
    n_estimators = int(model_cfg["n_estimators"] if n_estimators is None else n_estimators)
    learning_rate = float(model_cfg["learning_rate"])
    jobs = resolve_n_jobs(n_jobs)
    if name == "xgboost":
        from xgboost import XGBRegressor

        return XGBRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=int(model_cfg["max_depth"]),
            subsample=float(model_cfg["subsample"]),
            colsample_bytree=float(model_cfg["colsample_bytree"]),
            reg_lambda=float(model_cfg["reg_lambda"]),
            objective="reg:squarederror",
            tree_method="hist",
            n_jobs=jobs,
            random_state=int(seed),
            verbosity=0,
        )
    if name == "lightgbm":
        from lightgbm import LGBMRegressor

        return LGBMRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            num_leaves=int(model_cfg["num_leaves"]),
            subsample=float(model_cfg["subsample"]),
            colsample_bytree=float(model_cfg["colsample_bytree"]),
            bagging_freq=int(model_cfg["lightgbm_bagging_freq"]),
            random_state=int(seed),
            bagging_seed=int(seed),
            feature_fraction_seed=int(seed),
            data_random_seed=int(seed),
            deterministic=True,
            force_row_wise=True,
            n_jobs=jobs,
            verbose=-1,
        )
    if name == "catboost":
        from catboost import CatBoostRegressor

        return CatBoostRegressor(
            iterations=n_estimators,
            learning_rate=learning_rate,
            depth=int(model_cfg["max_depth"]),
            l2_leaf_reg=float(model_cfg["l2_leaf_reg"]),
            loss_function="RMSE",
            bootstrap_type=str(model_cfg["catboost_bootstrap_type"]),
            subsample=float(model_cfg["subsample"]),
            random_seed=int(seed),
            thread_count=jobs,
            allow_writing_files=False,
            verbose=False,
        )
    raise KeyError(name)

"""The same seed and data produce the same predictions."""

import numpy as np

from snowml.models import make_regressor
from snowml.splits import make_folds


MODEL_CFG = {
    "n_estimators": 30,
    "learning_rate": 0.1,
    "max_depth": 3,
    "num_leaves": 8,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "l2_leaf_reg": 3.0,
    "lightgbm_bagging_freq": 1,
    "catboost_bootstrap_type": "Bernoulli",
}


def _data():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(500, 6))
    y = x[:, 0] * 4.0 + x[:, 1] * -2.0 + rng.normal(scale=0.3, size=500)
    return x, y


def _predict(name, n_jobs):
    x, y = _data()
    model = make_regressor(name, MODEL_CFG, seed=42, n_jobs=n_jobs, n_estimators=30)
    model.fit(x, y)
    return np.asarray(model.predict(x[:40]), dtype=float)


def test_each_model_is_deterministic():
    for name in ("xgboost", "lightgbm", "catboost"):
        for jobs in (1, 4):
            first = _predict(name, jobs)
            second = _predict(name, jobs)
            assert np.allclose(first, second), name
            assert np.max(np.abs(first - second)) == 0.0


def test_ensemble_mean_is_deterministic():
    members = [_predict(name, 1) for name in ("xgboost", "lightgbm", "catboost")]
    again = [_predict(name, 1) for name in ("xgboost", "lightgbm", "catboost")]
    assert np.allclose(np.mean(members, axis=0), np.mean(again, axis=0))


def test_kfold_indices_do_not_depend_on_call_order():
    stations = np.array(["s"] * 40)
    years = np.array([2020] * 40)
    a = make_folds("random_5fold", stations, years, seed=42, n_splits=5)
    b = make_folds("random_5fold", stations, years, seed=42, n_splits=5)
    for left, right in zip(a, b):
        assert np.array_equal(left.train_idx, right.train_idx)
        assert np.array_equal(left.test_idx, right.test_idx)

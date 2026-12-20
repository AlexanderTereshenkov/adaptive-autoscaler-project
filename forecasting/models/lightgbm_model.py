from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from models.base_model import BaseForecaster
from models.features import (MAX_LAG, add_target_calendar, build_feature_frame, make_training_table,)

DEFAULT_PARAMS: dict[str, Any] = {
    "n_estimators": 600,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 40,
    "subsample": 0.9,
    "subsample_freq": 1,
    "colsample_bytree": 0.9,
    "random_state": 42,
    "n_jobs": -1,
    "verbosity": -1,
}


class LightGBMModel(BaseForecaster):
    name: str = "lightgbm"

    def __init__(
        self,
        horizon: int = 15,
        **params: Any,
    ) -> None:
        self.horizon: int = horizon
        self._params: dict[str, Any] = {**DEFAULT_PARAMS, **params}
        self._model: LGBMRegressor | None = None
        self._feature_names: list[str] | None = None

    def fit(self, train: pd.Series) -> "LightGBMModel":
        if self._model is not None:
            return self
        if not isinstance(train.index, pd.DatetimeIndex):
            raise TypeError("lightgbm: train должен иметь DatetimeIndex")
        if len(train) < MAX_LAG + 1440 + self.horizon:
            raise ValueError("lightgbm: недостаточно данных для обучения и валидации")

        X, y = make_training_table(train, self.horizon)

        # Последние 1440 минут train — валидация для early stopping.
        # Минус 1439 = начало последнего полного дня при минутном индексе.
        val_start = train.index[-1] - pd.Timedelta(minutes=1439)
        is_train = X.index < val_start
        X_fit, y_fit = X[is_train], y[is_train]
        X_val, y_val = X[~is_train], y[~is_train]

        self._model = LGBMRegressor(**self._params)
        self._model.fit(
            X_fit,
            y_fit,
            eval_set=[(X_val, y_val)],
            eval_metric="l1",
            callbacks=[
                lgb.early_stopping(50, verbose=False),
                lgb.log_evaluation(0),
            ],
        )
        self._feature_names = list(X.columns)

        # best_iteration_ может быть None без early stopping; 0 — валидное значение,
        # поэтому не используем "or" (он принял бы 0 за отсутствие значения).
        n_trees = self._model.best_iteration_
        if n_trees is None:
            n_trees = self._params["n_estimators"]
        val_mae = self._model.best_score_["valid_0"]["l1"]
        print(f"[lightgbm] деревьев: {n_trees}, val MAE: {val_mae:.1f}")
        return self

    def predict(self, history: pd.Series, horizon: int) -> np.ndarray:
        self._check_inputs(history, horizon, min_length=MAX_LAG, require_datetime=True)
        if self._model is None or self._feature_names is None:
            raise RuntimeError("lightgbm: модель не обучена (нужен fit)")
        if horizon > self.horizon:
            raise ValueError(f"lightgbm: модель обучена на horizon <= {self.horizon}")

        # Достаточно последних MAX_LAG точек: самая длинная лаговая фича — 1439 минут назад.
        tail = history.iloc[-MAX_LAG:]
        base = build_feature_frame(tail).iloc[[-1]]

        # По строке на каждый горизонт h (direct multi-horizon, без рекурсии).
        rows = []
        for h in range(1, horizon + 1):
            row = base.copy()
            row["h"] = h
            target_time = history.index[-1] + pd.Timedelta(minutes=h)
            row = add_target_calendar(row, pd.DatetimeIndex([target_time]))
            rows.append(row)

        X = pd.concat(rows)[self._feature_names]
        return self._model.predict(X)
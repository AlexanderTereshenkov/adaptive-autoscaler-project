import numpy as np
import pandas as pd

from models.base_model import BaseForecaster


class NaiveModel(BaseForecaster):
    """Naive: прогноз на все h минут = последнее наблюдение."""

    name = "naive"

    def predict(self, history: pd.Series, horizon: int) -> np.ndarray:
        self._check_inputs(history, horizon, min_length=1)

        values = history.dropna()
        if values.empty:
            raise ValueError("naive: в history нет ни одного валидного значения")

        last_value = float(values.iloc[-1])
        return np.full(horizon, last_value, dtype=float)


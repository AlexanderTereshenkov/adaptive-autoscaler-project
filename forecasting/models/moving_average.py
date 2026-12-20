import numpy as np
import pandas as pd

from models.base_model import BaseForecaster


class MovingAverageModel(BaseForecaster):
    """Moving Average: среднее последних k значений, рекурсивно на H шагов."""

    name = "moving_average"

    def __init__(self, k: int = 15):
        if not isinstance(k, (int, np.integer)) or k < 1:
            raise ValueError("k должен быть целым >= 1")
        self.k = int(k)
        self.name = f"ma_{self.k}"

    def predict(self, history: pd.Series, horizon: int) -> np.ndarray:
        self._check_inputs(history, horizon, min_length=self.k)

        window = history.iloc[-self.k:].to_numpy(dtype=float)
        if np.isnan(window).any():
            raise ValueError(f"{self.name}: в последних {self.k} значениях есть NaN")

        preds = np.empty(horizon, dtype=float)
        window = window.copy()
        for h in range(horizon):
            p = window.mean()
            preds[h] = p
            # рекурсивно: прогноз подмешиваем обратно в окно
            window[:-1] = window[1:]
            window[-1] = p

        return preds
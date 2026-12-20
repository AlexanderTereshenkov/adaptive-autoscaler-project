import numpy as np
import pandas as pd

from models.base_model import BaseForecaster


class SeasonalNaiveModel(BaseForecaster):
    """Seasonal naive: прогноз = значение той же минуты предыдущего цикла."""

    name = "seasonal_naive"

    def __init__(self, season: int = 1440):
        self.season = season

    def predict(self, history: pd.Series, horizon: int) -> np.ndarray:
        self._check_inputs(history, horizon, min_length=self.season)

        # last_cycle[0] = iloc[-season] — та же минута суток, что и первый прогнозный шаг
        last_cycle = history.iloc[-self.season:].to_numpy(dtype=float)
        if np.isnan(last_cycle).any():
            raise ValueError(f"{self.name}: в последних {self.season} значениях есть NaN")
        
        repeats = (horizon - 1) // self.season + 1
        return np.tile(last_cycle, repeats)[:horizon]
import pickle
from pathlib import Path

import numpy as np
import pandas as pd


class BaseForecaster:
    name: str = "base"

    def fit(self, train: pd.Series) -> "BaseForecaster":
        """Обучение на train."""
        return self

    def predict(self, history: pd.Series, horizon: int) -> np.ndarray:
        """Обязателен к переопределению в каждой модели."""
        raise NotImplementedError(f"{self.name}: метод predict не реализован")

    def save(self, path: str | Path) -> None:
        """Сохраняет обученную модель в pickle."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str | Path) -> "BaseForecaster":
        with open(path, "rb") as f:
            return pickle.load(f)

    def _check_inputs(
        self,
        history: pd.Series,
        horizon: int,
        min_length: int = 1,
        require_datetime: bool = False,
    ) -> None:
        """Общие проверки, чтобы не дублировать их в каждой модели."""
        if not isinstance(history, pd.Series):
            raise TypeError(
                f"{self.name}: history должен быть pd.Series, "
                f"получен {type(history).__name__}"
            )
        if len(history) < min_length:
            raise ValueError(
                f"{self.name}: нужно минимум {min_length} наблюдений, "
                f"получено {len(history)}"
            )
        # bool — подкласс int, поэтому отсекаем его отдельно
        if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)) or horizon < 1:
            raise ValueError(f"{self.name}: horizon должен быть целым >= 1")
        # Модели на минутной сетке (SARIMA/LightGBM) требуют DatetimeIndex
        if require_datetime and not isinstance(history.index, pd.DatetimeIndex):
            raise TypeError(
                f"{self.name}: history должен иметь DatetimeIndex, "
                f"получен {type(history.index).__name__}"
            )

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} name={self.name}>"

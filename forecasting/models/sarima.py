from itertools import product

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX, SARIMAXResultsWrapper
from statsmodels.tsa.stattools import adfuller

from models.base_model import BaseForecaster


class SarimaModel(BaseForecaster):
    name: str = "sarima"

    def __init__(
        self,
        season: int = 1440,
        k_grid: tuple[int, ...] = (3, 5, 10),
        max_p: int = 3,
        max_q: int = 3,
    ) -> None:
        self.season: int = season
        self.k_grid: tuple[int, ...] = tuple(k_grid)
        self.max_p: int = max_p
        self.max_q: int = max_q
        self.order: tuple[int, int, int] | None = None
        self.fourier_k: int | None = None
        self._result: SARIMAXResultsWrapper | None = None
        self._origin: pd.Timestamp | None = None
        self._n_seen: int = 0

    # Признаки Фурье    
    def _fourier(self, index: pd.DatetimeIndex) -> pd.DataFrame:
        # Минуты от начала train. Фаза не сбрасывается при прогнозе,
        # поэтому train и future используют одну систему координат.
        t = (index - self._origin).total_seconds().to_numpy() / 60.0
        cols = {}
        for k in range(1, self.fourier_k + 1):
            angle = 2 * np.pi * k * t / self.season
            cols[f"sin_{k}"] = np.sin(angle)
            cols[f"cos_{k}"] = np.cos(angle)
        return pd.DataFrame(cols, index=index)

    # Выбор d через тест Дика-Фуллера
    def _select_d(self, series: pd.Series) -> int:
        for d in (0, 1):
            s = series.diff(d).dropna() if d else series
            if adfuller(s, autolag="AIC")[1] < 0.05:
                return d
        return 1

    def fit(self, train: pd.Series) -> "SarimaModel":
        if self._result is not None:
            return self
        if not isinstance(train.index, pd.DatetimeIndex):
            raise TypeError("sarima: train должен иметь DatetimeIndex")
        if len(train) < 2 * self.season or train.isna().any():
            raise ValueError("sarima: нужно >= 2 суток непрерывных данных без NaN")

        train = train.astype(float)
        self._origin = train.index[0]
        d = self._select_d(train)

        best = None
        # Перебор К
        for K in self.k_grid:
            self.fourier_k = K
            exog = self._fourier(train.index)
            # Перебор комбинаций p,q (3 * 16 = 48 комбинаций)
            for p, q in product(range(self.max_p + 1), range(self.max_q + 1)):
                try:
                    res = SARIMAX(
                        train, exog=exog, order=(p, d, q),
                        trend="c" if d == 0 else "n",
                        enforce_stationarity=False, enforce_invertibility=False,
                    ).fit(disp=False)
                except Exception:
                    continue
                # Запоминаем лучшую комбинацию
                if np.isfinite(res.aic) and (best is None or res.aic < best[0]):
                    best = (res.aic, (p, d, q), K, res)

        if best is None:
            raise RuntimeError("sarima: не удалось обучить ни одну конфигурацию")
        _, self.order, self.fourier_k, self._result = best
        self._n_seen = len(train)
        print(f"[sarima] order={self.order}, K={self.fourier_k}, AIC={best[0]:.1f}")
        return self

    def predict(self, history: pd.Series, horizon: int) -> np.ndarray:
        self._check_inputs(history, horizon, min_length=self.season, require_datetime=True)
        if self._result is None:
            raise RuntimeError("sarima: модель не обучена (нужен fit)")
        if len(history) < self._n_seen:
            raise ValueError("sarima: history короче обучающего ряда")

        new_obs = history.iloc[self._n_seen:]
        if len(new_obs) > 0:
            # Догоняем реальную историю: фильтруем только новые точки без переобучения.
            # extend переносит состояние фильтра с конца train на новые данные.
            self._result = self._result.extend(
                new_obs, exog=self._fourier(new_obs.index)
            )
            self._n_seen = len(history)

        future_index = pd.date_range(
            history.index[-1] + pd.Timedelta(minutes=1), periods=horizon, freq="1min"
        )
        return self._result.forecast(steps=horizon, exog=self._fourier(future_index)).to_numpy(dtype=float)
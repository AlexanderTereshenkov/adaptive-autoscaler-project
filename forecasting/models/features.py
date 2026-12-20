import numpy as np
import pandas as pd

LAGS: tuple[int, ...] = (1, 2, 5, 15, 30, 60, 1440)
ROLLING_WINDOWS: tuple[int, ...] = (15, 60)
MAX_LAG: int = max(LAGS)
MINUTES_PER_DAY: int = 1440


def build_feature_frame(series: pd.Series) -> pd.DataFrame:
    df = pd.DataFrame(index=series.index)
    # Соглашение: lag_1 — текущее значение (shift(0)), lag_N — значение N-1 минут назад.
    for lag in LAGS:
        df[f"lag_{lag}"] = series.shift(lag - 1)
    for window in ROLLING_WINDOWS:
        df[f"roll_mean_{window}"] = series.rolling(window).mean()
        df[f"roll_std_{window}"] = series.rolling(window).std()
    return df


def add_target_calendar(df: pd.DataFrame, target_index: pd.DatetimeIndex) -> pd.DataFrame:
    minute = target_index.hour * 60 + target_index.minute
    df["time_sin"] = np.sin(2 * np.pi * minute / MINUTES_PER_DAY)
    df["time_cos"] = np.cos(2 * np.pi * minute / MINUTES_PER_DAY)
    df["is_weekend"] = np.asarray(target_index.dayofweek >= 5, dtype=int)
    return df


def make_training_table(series: pd.Series, horizon: int) -> tuple[pd.DataFrame, pd.Series]:
    # Direct multi-horizon: строка индексирована временем таргета, фича "h" — горизонт,
    # признаки считаются от момента t = target_time - h.
    base = build_feature_frame(series)
    frames = []
    for h in range(1, horizon + 1):
        df = base.copy()
        df["h"] = h
        target_time = series.index + pd.Timedelta(minutes=h)
        df = add_target_calendar(df, target_time)
        df["target"] = series.shift(-h).to_numpy()
        df.index = target_time
        frames.append(df)

    table = pd.concat(frames).dropna().sort_index()
    return table.drop(columns="target"), table["target"]

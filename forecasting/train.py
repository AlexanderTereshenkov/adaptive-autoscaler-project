"""Обучение и оценка всех моделей на минутном ряде Azure.

Артефакты кладутся в artifacts/<дата_время>/:
- run_meta.json   — параметры прогона;
- metrics.csv     — метрики по каждому origin;
- summary.csv     — средние метрики по моделям;
- predictions.csv — прогнозы по горизонтам;
- test_actual.csv — реальный тестовый ряд;
- models/*.pkl    — обученные модели;
- plots/*.png     — графики.

Запуск из корня проекта: python forecasting/train.py
"""

import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from models.base_model import BaseForecaster
from models.lightgbm_model import LightGBMModel
from models.lstm_model import LSTMModel
from models.moving_average import MovingAverageModel
from models.naive import NaiveModel
from models.sarima import SarimaModel
from models.seasonal_naive import SeasonalNaiveModel
from plot_forecast import plot_forecast_overview, plot_forecast_zoom
from plot_quality import plot_metrics_grid

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "azure_timeseries_1min.csv"
ARTIFACTS_ROOT = PROJECT_ROOT / "artifacts"

HORIZON = 15
# Шаг равен горизонту: 15-минутные окна идут встык и покрывают весь тестовый день
STEP = 15
VAL_SIZE = 1440
TEST_SIZE = 1440
SEASON = 1440
K_CANDIDATES = (5, 15, 30, 60)
FOURIER_K_GRID = (3, 5, 10)
MAX_P = 3
MAX_Q = 3


def load_data(path: str | Path = DATA_PATH) -> pd.Series:
    df = pd.read_csv(path, parse_dates=["TIMESTAMP"], index_col="TIMESTAMP")
    if df.index.tz is not None:
        # UTC без таймзоны: проще для сравнений и графиков
        df.index = df.index.tz_localize(None)
    df = df.asfreq("1min")
    series = df["RequestCount"].astype(float)
    if series.isna().any():
        raise ValueError("В ряде есть пропуски после asfreq — проверьте исходные данные")
    return series


def split_series(
    series: pd.Series,
    val_size: int = VAL_SIZE,
    test_size: int = TEST_SIZE,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    # val и test — последние два дня, train — всё остальное
    train = series.iloc[: -(val_size + test_size)]
    val = series.iloc[-(val_size + test_size): -test_size]
    test = series.iloc[-test_size:]
    return train, val, test


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    e = y_true - y_pred
    denom = np.abs(y_true) + np.abs(y_pred)
    return {
        "mae": float(np.abs(e).mean()),
        "rmse": float(np.sqrt((e ** 2).mean())),
        "smape": float(np.mean(2 * np.abs(e) / np.where(denom == 0, 1.0, denom)) * 100),
    }


def build_models(
    k: int,
    horizon: int = HORIZON,
    season: int = SEASON,
    fourier_k_grid: tuple[int, ...] = FOURIER_K_GRID,
    max_p: int = MAX_P,
    max_q: int = MAX_Q,
) -> list[BaseForecaster]:
    """Единственное место, где перечислены все модели и их параметры."""
    return [
        NaiveModel(),
        SeasonalNaiveModel(season=season),
        MovingAverageModel(k=k),
        SarimaModel(season=season, k_grid=fourier_k_grid, max_p=max_p, max_q=max_q),
        LightGBMModel(horizon=horizon),
        LSTMModel(horizon=horizon),
    ]


def walk_forward(
    model: BaseForecaster,
    series: pd.Series,
    part: pd.Series,
    start_pos: int,
    horizon: int = HORIZON,
    step: int = STEP,
) -> tuple[list[dict], list[dict]]:
    """Walk-forward по part; start_pos — положение part в полном ряду."""
    metric_rows, pred_rows = [], []
    for t in range(0, len(part) - horizon + 1, step):
        history = series.iloc[: start_pos + t]
        y_true = part.iloc[t: t + horizon]
        y_pred = model.predict(history, horizon)
        metric_rows.append({
            "model": model.name,
            "origin": t,
            "origin_time": part.index[t],
            **compute_metrics(y_true.to_numpy(), y_pred),
        })
        for h in range(horizon):
            pred_rows.append({
                "model": model.name,
                "origin": t,
                "h": h + 1,
                "target_time": part.index[t + h],
                "actual": float(y_true.iloc[h]),
                "prediction": float(y_pred[h]),
            })
    return metric_rows, pred_rows


def select_k(
    series: pd.Series,
    train: pd.Series,
    val: pd.Series,
    k_candidates: tuple[int, ...] = K_CANDIDATES,
    horizon: int = HORIZON,
    step: int = STEP,
) -> int:
    """Подбор k для moving average по MAE на валидации."""
    best_k, best_mae = None, float("inf")
    for k in k_candidates:
        rows, _ = walk_forward(MovingAverageModel(k=k), series, val, len(train), horizon, step)
        mae = float(np.mean([r["mae"] for r in rows]))
        if mae < best_mae:
            best_k, best_mae = k, mae
    return best_k


def summarize(metrics_df: pd.DataFrame) -> pd.DataFrame:
    summary = metrics_df.groupby("model")[["mae", "rmse", "smape"]].mean().sort_values("mae")
    summary["mae_vs_seasonal"] = summary["mae"] / summary.loc["seasonal_naive", "mae"]
    return summary


def save_run(
    run_dir: Path,
    meta: dict,
    summary: pd.DataFrame,
    metrics_df: pd.DataFrame,
    predictions_df: pd.DataFrame,
    test: pd.Series,
) -> None:
    (run_dir / "run_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    metrics_df.to_csv(run_dir / "metrics.csv", index=False)
    summary.to_csv(run_dir / "summary.csv", index=True)
    predictions_df.to_csv(run_dir / "predictions.csv", index=False)
    test.rename_axis("target_time").rename("actual").to_csv(run_dir / "test_actual.csv")


def make_plots(
    run_dir: Path,
    summary: pd.DataFrame,
    test: pd.Series,
    predictions_df: pd.DataFrame,
) -> None:
    plots_dir = run_dir / "plots"
    plot_metrics_grid(summary, plots_dir / "quality.png")
    plot_forecast_overview(test, predictions_df, plots_dir / "forecast_overview.png")
    plot_forecast_zoom(test, predictions_df, plots_dir / "forecast_zoom.png")
    plt.close("all")


def run_experiment(
    data_path: str | Path = DATA_PATH,
    artifacts_root: str | Path = ARTIFACTS_ROOT,
    horizon: int = HORIZON,
    step: int = STEP,
    val_size: int = VAL_SIZE,
    test_size: int = TEST_SIZE,
    season: int = SEASON,
    k_candidates: tuple[int, ...] = K_CANDIDATES,
    fourier_k_grid: tuple[int, ...] = FOURIER_K_GRID,
    max_p: int = MAX_P,
    max_q: int = MAX_Q,
) -> Path:
    series = load_data(data_path)
    train, val, test = split_series(series, val_size, test_size)
    k = select_k(series, train, val, k_candidates, horizon, step)

    run_dir = Path(artifacts_root) / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    (run_dir / "models").mkdir(parents=True, exist_ok=True)
    (run_dir / "plots").mkdir(parents=True, exist_ok=True)

    models = build_models(k, horizon, season, fourier_k_grid, max_p, max_q)
    for m in models:
        m.fit(train)
        # Сохраняем ДО walk-forward: extend у SARIMA меняет состояние
        m.save(run_dir / "models" / f"{m.name}.pkl")

    metric_rows, pred_rows = [], []
    for m in models:
        mr, pr = walk_forward(m, series, test, len(train) + len(val), horizon, step)
        metric_rows.extend(mr)
        pred_rows.extend(pr)

    metrics_df = pd.DataFrame(metric_rows)
    predictions_df = pd.DataFrame(pred_rows)
    summary = summarize(metrics_df)

    meta = {
        "timestamp": run_dir.name,
        "data_path": str(data_path),
        "horizon": horizon,
        "step": step,
        "val_size": val_size,
        "test_size": test_size,
        "season": season,
        "k_candidates": list(k_candidates),
        "selected_k": k,
        "fourier_k_grid": list(fourier_k_grid),
        "max_p": max_p,
        "max_q": max_q,
        "train": {"start": train.index[0].isoformat(), "end": train.index[-1].isoformat()},
        "val": {"start": val.index[0].isoformat(), "end": val.index[-1].isoformat()},
        "test": {"start": test.index[0].isoformat(), "end": test.index[-1].isoformat()},
    }
    save_run(run_dir, meta, summary, metrics_df, predictions_df, test)
    make_plots(run_dir, summary, test, predictions_df)
    return run_dir


def list_runs(artifacts_root: str | Path = ARTIFACTS_ROOT) -> list[Path]:
    """Список папок прогонов, отсортированный по дате."""
    root = Path(artifacts_root)
    if not root.is_dir():
        return []
    return sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.name)


def load_run(run_dir: str | Path) -> dict:
    """Загрузка прогона по пути или по метке даты из artifacts/."""
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        run_dir = ARTIFACTS_ROOT / run_dir
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Прогон не найден: {run_dir}")

    meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))

    models = {}
    for path in sorted((run_dir / "models").glob("*.pkl")):
        model = BaseForecaster.load(path)
        if isinstance(model, BaseForecaster):
            models[model.name] = model

    summary = pd.read_csv(run_dir / "summary.csv", index_col=0)
    metrics = pd.read_csv(run_dir / "metrics.csv", parse_dates=["origin_time"])
    predictions = pd.read_csv(run_dir / "predictions.csv", parse_dates=["target_time"])
    test_actual = pd.read_csv(
        run_dir / "test_actual.csv", parse_dates=["target_time"], index_col="target_time"
    )["actual"]
    test_actual.index.name = "target_time"

    return {
        "run_dir": run_dir,
        "meta": meta,
        "models": models,
        "summary": summary,
        "metrics": metrics,
        "predictions": predictions,
        "test_actual": test_actual,
    }


def main() -> None:
    run_dir = run_experiment()
    print(f"Прогон сохранён: {run_dir}")


if __name__ == "__main__":
    main()

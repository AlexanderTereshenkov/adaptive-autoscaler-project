"""Настройки оформления графиков: названия, подписи, стили.

Все тексты и стили собраны здесь, чтобы их можно было менять,
не трогая логику построения в plot_quality.py / plot_forecast.py.
"""

from dataclasses import dataclass

MODEL_COLORS: dict[str, str] = {
    "naive": "#1f77b4",
    "seasonal_naive": "#ff7f0e",
    "moving_average": "#2ca02c",
    "sarima": "#d62728",
    "lightgbm": "#9467bd",
    "lstm": "#8c564b",
}
FALLBACK_COLOR: str = "#7f7f7f"


def get_color(model: str) -> str:
    """Цвет для модели; moving_average сохраняется под именем ma_<k>."""
    if model in MODEL_COLORS:
        return MODEL_COLORS[model]
    if model.startswith("ma_"):
        return MODEL_COLORS["moving_average"]
    return FALLBACK_COLOR


@dataclass
class PlotConfig:
    # общие параметры
    figure_width: float = 14
    figure_height: float = 9
    dpi: int = 300
    grid_alpha: float = 0.3
    title_fontsize: int = 13
    label_fontsize: int = 11
    legend_fontsize: int = 10
    tick_fontsize: int = 9

    # график качества моделей
    quality_title: str = "Качество моделей на тестовых данных"
    mae_label: str = "MAE (запросы/мин)"
    rmse_label: str = "RMSE (запросы/мин)"
    smape_label: str = "sMAPE (%)"
    mae_vs_seasonal_label: str = "MAE / seasonal naive"
    bar_edgecolor: str = "none"

    # график факт против прогноза
    overview_title: str = "Предсказания моделей на тестовый день"
    zoom_title: str = "Предсказания моделей (увеличенно)"
    zoom_n_origins: int = 3
    xlabel: str = "Время"
    ylabel: str = "Запросы/мин"
    actual_label: str = "Тестовые данные"
    actual_color: str = "#111111"
    actual_lw: float = 1.8
    forecast_lw: float = 1.4
    forecast_alpha: float = 1.0
    forecast_marker: str = "o"
    forecast_markersize: float = 4.0
    legend_loc: str = "best"


PLOT_CONFIG = PlotConfig()

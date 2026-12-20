"""Графики реальных тестовых данных и предсказаний моделей."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from plot_config import PLOT_CONFIG, PlotConfig, get_color


def _style_axes(ax, config: PlotConfig) -> None:
    ax.set_xlabel(config.xlabel, fontsize=config.label_fontsize)
    ax.set_ylabel(config.ylabel, fontsize=config.label_fontsize)
    ax.tick_params(labelsize=config.tick_fontsize)
    ax.grid(alpha=config.grid_alpha)


def plot_forecast_overview(
    actual: pd.Series,
    predictions: pd.DataFrame,
    save_path: str | Path | None = None,
    config: PlotConfig | None = None,
):
    """Обзор за день: факт + непрерывный прогноз по всем минутам (шаг = горизонту)."""
    config = config or PLOT_CONFIG

    fig, ax = plt.subplots(figsize=(config.figure_width * 1.4, config.figure_height))
    ax.plot(
        actual.index,
        actual.values,
        color=config.actual_color,
        lw=config.actual_lw,
        label=config.actual_label,
        zorder=2,
        alpha=0.4,
        linestyle="-."
    )

    # Объединяем окна всех origin по target_time: при шаге 15 и горизонте 15
    # получается ровно один прогноз на каждую минуту. Пропуски дают разрыв линии.
    for model in predictions["model"].unique():
        grp = (
            predictions[predictions["model"] == model]
            .groupby("target_time")["prediction"]
            .mean()
            .reindex(actual.index)
        )
        ax.plot(
            grp.index,
            grp.to_numpy(),
            color=get_color(model),
            lw=config.forecast_lw,
            alpha=config.forecast_alpha,
            label=model,
            zorder=3,
        )

    _style_axes(ax, config)
    ax.set_title(config.overview_title, fontsize=config.title_fontsize)
    ax.legend(loc=config.legend_loc, fontsize=config.legend_fontsize)
    fig.autofmt_xdate(rotation=30)
    fig.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=config.dpi, bbox_inches="tight")
    return fig


def plot_forecast_zoom(
    actual: pd.Series,
    predictions: pd.DataFrame,
    save_path: str | Path | None = None,
    config: PlotConfig | None = None,
):
    """Зум первых окон: полные 15-минутные сегменты прогноза."""
    config = config or PLOT_CONFIG

    origins = sorted(predictions["origin"].unique())[: config.zoom_n_origins]
    sub = predictions[predictions["origin"].isin(origins)]
    t_min, t_max = sub["target_time"].min(), sub["target_time"].max()

    fig, ax = plt.subplots(figsize=(config.figure_width * 1.2, config.figure_height))

    mask = (actual.index >= t_min) & (actual.index <= t_max)
    ax.plot(
        actual.index[mask],
        actual.values[mask],
        color=config.actual_color,
        lw=config.actual_lw,
        label=config.actual_label,
        zorder=2,
    )

    for model in sub["model"].unique():
        grp = sub[sub["model"] == model].sort_values(["origin", "h"])
        color = get_color(model)
        first = True
        for _, seg in grp.groupby("origin", sort=True):
            ax.plot(
                seg["target_time"],
                seg["prediction"],
                color=color,
                lw=config.forecast_lw,
                alpha=config.forecast_alpha,
                marker=config.forecast_marker,
                markersize=config.forecast_markersize,
                label=model if first else None,
                zorder=3,
            )
            first = False

    ax.set_xlim(t_min, t_max)
    _style_axes(ax, config)
    ax.set_title(config.zoom_title, fontsize=config.title_fontsize)
    ax.legend(loc=config.legend_loc, fontsize=config.legend_fontsize)
    fig.autofmt_xdate(rotation=30)
    fig.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=config.dpi, bbox_inches="tight")
    return fig

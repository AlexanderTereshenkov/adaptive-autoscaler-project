"""Графики качества моделей: сравнение метрик на тестовом дне."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from plot_config import PLOT_CONFIG, PlotConfig, get_color


def plot_metrics_grid(
    summary: pd.DataFrame,
    save_path: str | Path | None = None,
    config: PlotConfig | None = None,
):
    """Сетка 2x2: MAE, RMSE, sMAPE и MAE относительно seasonal naive."""
    config = config or PLOT_CONFIG

    fig, axes = plt.subplots(
        2, 2, figsize=(config.figure_width * 1.3, config.figure_height * 1.3)
    )
    panels = [
        ("mae", config.mae_label),
        ("rmse", config.rmse_label),
        ("smape", config.smape_label),
        ("mae_vs_seasonal", config.mae_vs_seasonal_label),
    ]

    for ax, (col, ylabel) in zip(axes.flat, panels):
        names = list(summary.index)
        ax.bar(
            names,
            summary[col].to_numpy(),
            color=[get_color(n) for n in names],
            edgecolor=config.bar_edgecolor,
        )
        ax.set_ylabel(ylabel, fontsize=config.label_fontsize)
        ax.tick_params(axis="x", rotation=45, labelsize=config.tick_fontsize)
        ax.grid(axis="y", alpha=config.grid_alpha)

    fig.suptitle(config.quality_title, fontsize=config.title_fontsize)
    fig.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=config.dpi, bbox_inches="tight")
    return fig

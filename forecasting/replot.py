"""Перерисовать графики из сохранённого прогона без повторного обучения.

Запуск из корня проекта:
    python forecasting/replot.py 2026-11-19_01-16-59
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plot_forecast import plot_forecast_overview, plot_forecast_zoom
from plot_quality import plot_metrics_grid
from train import load_run


def main() -> None:
    if len(sys.argv) != 2:
        print("Использование: python forecasting/replot.py <метка_даты>")
        raise SystemExit(1)

    run = load_run(sys.argv[1])
    plots_dir = run["run_dir"] / "plots"

    plot_metrics_grid(run["summary"], plots_dir / "quality.png")
    plot_forecast_overview(run["test_actual"], run["predictions"], plots_dir / "forecast_overview.png")
    plot_forecast_zoom(run["test_actual"], run["predictions"], plots_dir / "forecast_zoom.png")
    print(f"Графики перерисованы в {plots_dir}")


if __name__ == "__main__":
    main()

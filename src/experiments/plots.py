from collections.abc import Mapping, Sequence
from math import isfinite
from typing import TypedDict

from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from src.logger import BaseWriter


class EpochRecord(TypedDict):
    epoch: int
    training: dict[str, float]
    validation: dict[str, float]
    learning_rates: list[float]


def _publish(figure: Figure, writer: BaseWriter, name: str) -> None:
    FigureCanvasAgg(figure)
    try:
        writer.add_plot(name, figure)
    except NotImplementedError:
        pass
    finally:
        figure.clear()


def _draw_series(
    axes: Axes,
    series: Mapping[str, Sequence[tuple[int, float]]],
    *,
    title: str,
    xlabel: str = "Epoch",
    stepped: str | None = None,
) -> None:
    for index, (name, points) in enumerate(series.items()):
        x, y = zip(*points, strict=True)
        axes.plot(
            x,
            y,
            marker="o",
            markersize=4,
            linewidth=1.8,
            color=("#2563a6", "#b75b25", "#278373", "#7953a2", "#5f697a")[index % 5],
            label=name,
            drawstyle="steps-post" if name == stepped else "default",
        )
    axes.set_title(title, loc="left", fontsize=12, weight="bold", pad=9)
    axes.set_xlabel(xlabel, labelpad=7)
    axes.set_axisbelow(True)
    axes.spines[["top", "right"]].set_visible(False)
    axes.spines[["left", "bottom"]].set_color("#c5ccd6")
    axes.tick_params(colors="#455468", labelsize=9)
    axes.margins(x=0.06)
    axes.xaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
    axes.grid(axis="y", color="#dbe2ec", linewidth=0.8)
    axes.legend(frameon=False, fontsize=9)


def log_training_plots(
    writer: BaseWriter,
    history: Sequence[EpochRecord],
    *,
    loss_names: Sequence[str],
    validation_splits: Sequence[str],
) -> None:
    """Publish epoch-level training and validation curves for available metrics."""
    loss_curves: dict[str, list[tuple[int, float]]] = {}
    metric_curves: dict[str, list[tuple[int, float]]] = {}
    rate_curves: dict[str, list[tuple[int, float]]] = {}
    grad_curve: list[tuple[int, float]] = []
    losses = set(loss_names) | {"loss"}
    validation_losses = {
        f"{split}_{name}" for split in validation_splits for name in losses
    }
    for record in history:
        epoch = record["epoch"]
        for name, value in record["training"].items():
            if not isfinite(value):
                continue
            if name == "grad_norm":
                grad_curve.append((epoch, value))
            else:
                target = loss_curves if name in losses else metric_curves
                target.setdefault(f"train / {name}", []).append((epoch, value))
        for name, value in record["validation"].items():
            if isfinite(value):
                target = loss_curves if name in validation_losses else metric_curves
                target.setdefault(name, []).append((epoch, value))
        for group, rate in enumerate(record["learning_rates"], start=1):
            if isfinite(rate):
                rate_curves.setdefault(f"Group {group}", []).append((epoch, rate))

    for name, title, series in (
        ("loss", "Loss", loss_curves),
        ("metrics", "Metrics", metric_curves),
    ):
        if series:
            figure = Figure(figsize=(8, 4.5), layout="constrained")
            _draw_series(figure.subplots(), series, title=title)
            _publish(figure, writer, f"plots/{name}")

    diagnostics = [
        (title, series)
        for title, series in (
            ("Learning rate", rate_curves),
            ("Gradient norm", {"train": grad_curve} if grad_curve else {}),
        )
        if series
    ]
    if diagnostics:
        figure = Figure(figsize=(8, 3.2 * len(diagnostics)), layout="constrained")
        for index, (title, series) in enumerate(diagnostics, start=1):
            _draw_series(
                figure.add_subplot(len(diagnostics), 1, index), series, title=title
            )
        _publish(figure, writer, "plots/optimizer")


def log_objective_plot(
    writer: BaseWriter,
    scores: Sequence[tuple[int, float]],
    *,
    metric: str,
    minimize: bool,
) -> None:
    """Plot successful validation scores and the best score up to each trial."""
    best = min if minimize else max
    running: list[tuple[int, float]] = []
    for number, score in scores:
        top = best(score, running[-1][1]) if running else score
        running.append((number, top))
    figure = Figure(figsize=(8, 4.5), layout="constrained")
    axes = figure.subplots()
    _draw_series(
        axes,
        {"Completed trial": scores, "Best so far": running},
        title=f"Validation objective · {metric}",
        xlabel="Trial number",
        stepped="Best so far",
    )
    _publish(figure, writer, "plots/objective")

"""Figures for the report: learning curves per experiment and a per-tree confusion matrix."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only, no window; also works on CI without a display
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# Validated reference palette (categorical slots 1 and 2, blue ramp, text and grid tokens).
TRAINING_COLOUR = "#257de0"
VALIDATION_COLOUR = "#f47230"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRIDLINE = "#e7e7e7"
BLUE_RAMP = ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96", "#0e3d7e"]
FIGURE_DPI = 150

CURVE_PANELS = [
    ("Loss (weighted cross-entropy)", "train/loss", "val/loss", "training", "validation"),
    (
        "Macro-F1",
        "train/macro_f1",
        "val/tree_macro_f1",
        "training (per image)",
        "validation (per tree)",
    ),
]


def style_axes(axes) -> None:
    axes.grid(axis="y", color=GRIDLINE, linewidth=0.8)
    axes.set_axisbelow(True)
    for side in ["top", "right"]:
        axes.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        axes.spines[side].set_color(GRIDLINE)
    axes.tick_params(colors=TEXT_SECONDARY, labelsize=8)
    axes.xaxis.label.set_color(TEXT_SECONDARY)
    axes.yaxis.label.set_color(TEXT_SECONDARY)


def epoch_table(csv_log: Path) -> pd.DataFrame:
    """One row per epoch from a CSVLogger file, which writes training and validation rows apart."""
    log = pd.read_csv(csv_log)
    return log.groupby("epoch").first()


def read_fold_logs(run_directory: Path) -> list[pd.DataFrame]:
    logs = sorted(run_directory.glob("fold_*/csv/metrics.csv"))
    if not logs:
        raise FileNotFoundError(f"no fold_*/csv/metrics.csv under {run_directory}")
    return [epoch_table(path) for path in logs]


def learning_curves(fold_logs: list[pd.DataFrame], title: str, path: Path) -> None:
    """Loss and macro-F1 per epoch: thin line per fold, thick line for the mean over folds."""
    figure, panels = plt.subplots(1, 2, figsize=(9, 3.4), dpi=FIGURE_DPI)
    for axes, (panel_title, train_key, validation_key, train_name, validation_name) in zip(
        panels, CURVE_PANELS, strict=True
    ):
        for key, colour, name in [
            (train_key, TRAINING_COLOUR, train_name),
            (validation_key, VALIDATION_COLOUR, validation_name),
        ]:
            series = [log[key].dropna() for log in fold_logs if key in log]
            for fold_series in series:
                axes.plot(
                    fold_series.index, fold_series.values, color=colour, linewidth=0.8, alpha=0.3
                )
            if series:
                # Only epochs that every fold reached: folds stop early at different
                # epochs, and averaging the survivors would draw jumps that are not there.
                mean = pd.concat(series, axis=1).dropna().mean(axis=1)
                axes.plot(mean.index, mean.values, color=colour, linewidth=2, label=name)
        axes.set_title(panel_title, color=TEXT_PRIMARY, fontsize=10, loc="left")
        axes.set_xlabel("epoch")
        style_axes(axes)
        axes.legend(frameon=False, fontsize=8, labelcolor=TEXT_PRIMARY)
    panels[1].set_ylim(0, 1.02)
    figure.suptitle(
        f"{title}: thin lines are the 5 folds, thick lines their mean while all folds run",
        color=TEXT_PRIMARY,
        fontsize=10,
        x=0.01,
        ha="left",
    )
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, facecolor="white")
    plt.close(figure)


def confusion_matrix_figure(predictions: pd.DataFrame, title: str, path: Path) -> None:
    """Per-tree confusion matrix (counts) of pooled cross-validation predictions."""
    probability_columns = [column for column in predictions.columns if column.startswith("p_")]
    classes = [column[2:] for column in probability_columns]
    predicted = np.array(classes)[predictions[probability_columns].to_numpy().argmax(axis=1)]
    counts = pd.crosstab(
        pd.Categorical(predictions["true_class"], categories=classes),
        pd.Categorical(predicted, categories=classes),
        dropna=False,
    ).to_numpy()

    figure, axes = plt.subplots(figsize=(5.2, 4.6), dpi=FIGURE_DPI)
    colour_map = LinearSegmentedColormap.from_list("blue_ramp", BLUE_RAMP)
    axes.imshow(counts, cmap=colour_map, vmin=0, vmax=max(counts.max(), 1))
    threshold = counts.max() * 0.55
    for row in range(len(classes)):
        for column in range(len(classes)):
            value = counts[row, column]
            if value:
                axes.text(
                    column,
                    row,
                    str(value),
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="#ffffff" if value > threshold else TEXT_PRIMARY,
                )
    axes.set_xticks(range(len(classes)), classes, rotation=30, ha="right")
    axes.set_yticks(range(len(classes)), classes)
    axes.set_xlabel("predicted genus")
    axes.set_ylabel("true genus")
    axes.tick_params(colors=TEXT_SECONDARY, labelsize=8, length=0)
    axes.xaxis.label.set_color(TEXT_SECONDARY)
    axes.yaxis.label.set_color(TEXT_SECONDARY)
    for spine in axes.spines.values():
        spine.set_visible(False)
    axes.set_title(
        f"{title}\nper tree, pooled over the 5 validation folds ({len(predictions)} trees)",
        color=TEXT_PRIMARY,
        fontsize=9,
        loc="left",
    )
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, facecolor="white")
    plt.close(figure)

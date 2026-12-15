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
# Sequential orange ramp for Grad-CAM overlays: one hue, light to dark.
ORANGE_RAMP = ["#fde0cc", "#f9b48a", "#f47230", "#c4531a", "#8a3510"]
CORRECT_COLOUR = "#1f8a4c"
WRONG_COLOUR = "#c62828"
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
        f"{title}\nthin lines: the 5 folds; thick lines: their mean while all folds run",
        color=TEXT_PRIMARY,
        fontsize=10,
        x=0.01,
        ha="left",
    )
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, facecolor="white")
    plt.close(figure)


def confusion_matrix_figure(
    predictions: pd.DataFrame,
    title: str,
    path: Path,
    subtitle: str = "per tree, pooled over the 5 validation folds",
) -> None:
    """Per-tree confusion matrix (counts) of pooled cross-validation or test predictions."""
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
        f"{title}\n{subtitle} ({len(predictions)} trees)",
        color=TEXT_PRIMARY,
        fontsize=9,
        loc="left",
    )
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, facecolor="white")
    plt.close(figure)


def save_figure(figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, facecolor="white")
    plt.close(figure)


def thumbnail(image, height_pixels: int = 320):
    """A PIL image scaled to a fixed height, for figure panels."""
    width = max(1, round(image.width * height_pixels / image.height))
    return image.resize((width, height_pixels))


def worst_mistakes_figure(mistakes: pd.DataFrame, images: list, title: str, path: Path) -> None:
    """One photo per wrongly predicted tree, with true genus, prediction and its probability."""
    columns = max(len(mistakes), 1)
    figure, axes_row = plt.subplots(1, columns, figsize=(2.3 * columns, 3.3), dpi=FIGURE_DPI)
    axes_row = np.atleast_1d(axes_row)
    for axes, row, image in zip(axes_row, mistakes.itertuples(), images, strict=False):
        axes.imshow(thumbnail(image))
        axes.set_xticks([])
        axes.set_yticks([])
        for spine in axes.spines.values():
            spine.set_visible(False)
        axes.set_title(
            f"true {row.true_class}\npredicted {row.predicted_class} ({row.confidence:.2f})",
            fontsize=8,
            color=TEXT_PRIMARY,
        )
    figure.suptitle(title, x=0.01, ha="left", fontsize=10, color=TEXT_PRIMARY)
    figure.tight_layout()
    save_figure(figure, path)


def coverage_figure(curve: pd.DataFrame, title: str, path: Path) -> None:
    """Accuracy and macro-F1 against the share of trees answered (most confident first)."""
    figure, axes = plt.subplots(figsize=(6.0, 3.6), dpi=FIGURE_DPI)
    for column, colour, label in [
        ("accuracy", TRAINING_COLOUR, "accuracy"),
        ("macro_f1", VALIDATION_COLOUR, "macro-F1"),
    ]:
        axes.plot(curve["share_kept"], curve[column], color=colour, linewidth=2, label=label)
    axes.set_xlim(0, 1.02)
    axes.set_ylim(0, 1.02)
    axes.set_xlabel("share of trees answered (most confident first)")
    axes.set_ylabel("score on the answered trees")
    style_axes(axes)
    axes.legend(frameon=False, fontsize=8, loc="lower left")
    axes.set_title(title, color=TEXT_PRIMARY, fontsize=10, loc="left")
    figure.tight_layout()
    save_figure(figure, path)


def grad_cam_figure(panels: list[dict], title: str, path: Path) -> None:
    """Grad-CAM overlays, 6 per row; a panel has image, heatmap, caption and right (bool)."""
    columns = 6
    rows = max(1, -(-len(panels) // columns))
    figure, axes_grid = plt.subplots(
        rows, columns, figsize=(2.1 * columns, 2.75 * rows), dpi=FIGURE_DPI, squeeze=False
    )
    colour_map = LinearSegmentedColormap.from_list("orange_ramp", ORANGE_RAMP)
    for axes in axes_grid.ravel():
        axes.set_axis_off()
    for axes, panel in zip(axes_grid.ravel(), panels, strict=False):
        # The photo in grey, so the orange heatmap stands out against autumn foliage.
        grey = panel["image"] @ np.array([0.299, 0.587, 0.114])
        axes.imshow(grey, cmap="gray", vmin=0, vmax=1)
        heatmap = panel["heatmap"]
        # Opacity follows the heatmap, so regions the class score ignores stay visible.
        overlay = colour_map(heatmap)
        overlay[..., 3] = 0.65 * heatmap
        axes.imshow(overlay)
        axes.set_title(
            panel["caption"],
            fontsize=7,
            color=CORRECT_COLOUR if panel["right"] else WRONG_COLOUR,
        )
    figure.suptitle(title, x=0.01, ha="left", fontsize=10, color=TEXT_PRIMARY)
    figure.tight_layout()
    save_figure(figure, path)


def shap_figure(importance: pd.DataFrame, title: str, path: Path) -> None:
    """Heatmap of mean |SHAP| per genus class (rows) and feature group (columns)."""
    figure, axes = plt.subplots(figsize=(6.4, 3.8), dpi=FIGURE_DPI)
    colour_map = LinearSegmentedColormap.from_list("blue_ramp", BLUE_RAMP)
    values = importance.to_numpy()
    axes.imshow(values, cmap=colour_map, vmin=0, vmax=values.max(), aspect="auto")
    threshold = values.max() * 0.55
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            axes.text(
                column,
                row,
                f"{values[row, column]:.3f}",
                ha="center",
                va="center",
                fontsize=7,
                color="#ffffff" if values[row, column] > threshold else TEXT_PRIMARY,
            )
    axes.set_xticks(range(values.shape[1]), importance.columns, rotation=20, ha="right")
    axes.set_yticks(range(values.shape[0]), importance.index)
    axes.tick_params(colors=TEXT_SECONDARY, labelsize=8, length=0)
    for spine in axes.spines.values():
        spine.set_visible(False)
    axes.set_title(title, color=TEXT_PRIMARY, fontsize=9, loc="left")
    figure.tight_layout()
    save_figure(figure, path)


def reconstruction_figure(
    points: np.ndarray,
    camera_centres: np.ndarray,
    axes_vectors: tuple[np.ndarray, np.ndarray, np.ndarray],
    title: str,
    path: Path,
) -> None:
    """Sparse point cloud seen from the front and from above, with the camera path; no scale."""
    up, viewing, sideways = axes_vectors
    origin = camera_centres.mean(axis=0)
    relative_points, relative_cameras = points - origin, camera_centres - origin
    figure, (side, top) = plt.subplots(1, 2, figsize=(9.0, 4.4), dpi=FIGURE_DPI)
    for axes, vertical, label in [(side, up, "up"), (top, viewing, "viewing direction")]:
        axes.scatter(
            relative_points @ sideways,
            relative_points @ vertical,
            s=1.5,
            color=TRAINING_COLOUR,
            alpha=0.5,
            linewidths=0,
            label="3D points",
        )
        axes.plot(
            relative_cameras @ sideways,
            relative_cameras @ vertical,
            color=VALIDATION_COLOUR,
            linewidth=2,
            label="camera path",
        )
        axes.set_aspect("equal", adjustable="datalim")
        axes.set_xlabel("sideways (no scale)")
        axes.set_ylabel(f"{label} (no scale)")
        style_axes(axes)
    side.set_title("front view (as the camera sees it)", color=TEXT_PRIMARY, fontsize=9, loc="left")
    top.set_title("from above", color=TEXT_PRIMARY, fontsize=9, loc="left")
    side.legend(frameon=False, fontsize=8, loc="lower left", markerscale=6)
    figure.suptitle(title, x=0.01, ha="left", fontsize=10, color=TEXT_PRIMARY)
    figure.tight_layout()
    save_figure(figure, path)

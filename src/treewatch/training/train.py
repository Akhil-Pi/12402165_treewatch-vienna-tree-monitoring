"""Hydra entry point: train one configuration on all grouped folds and score it per tree.

Run from the repository root, for example
`uv run python -m treewatch.training.train experiment=m2_dinov2_linear`.
Structured after lightning-hydra-template (configs/ tree, instantiate from config), without
rootutils: the package is installed, and paths are relative to the working directory.
"""

from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import torch
from lightning import Callback, Trainer, seed_everything
from lightning.pytorch.tuner import Tuner
from omegaconf import DictConfig, open_dict

from treewatch import evaluation
from treewatch.baselines import METRIC_COLUMNS, POOLED, genus_metric_rows, size_metric_rows
from treewatch.training.datamodules import GENUS_TARGET

TREE_TASK = "genus"
IMAGE_TASK = "genus (image level)"
# Learning-rate finder range and length (rung M6); short, because each step is a ViT pass.
LEARNING_RATE_SEARCH = {"min_lr": 1e-6, "max_lr": 1e-2, "num_training": 40}


def instantiate_all(group: DictConfig | None) -> list:
    """Every _target_ entry of a callbacks or logger group (empty or null gives none)."""
    if not group:
        return []
    return [hydra.utils.instantiate(entry) for entry in group.values() if "_target_" in entry]


def best_checkpoint(callbacks: list[Callback]) -> str:
    for callback in callbacks:
        path = getattr(callback, "best_model_path", "")
        if path:
            return path
    return ""


def predict(model, dataloader) -> np.ndarray:
    """The model's predict_step over a data loader: probabilities, or sizes for a regressor."""
    model.eval()
    with torch.no_grad():
        outputs = [model.predict_step(batch, index) for index, batch in enumerate(dataloader)]
    return torch.cat(outputs).cpu().numpy()


def labels_of(datamodule, samples: pd.DataFrame) -> np.ndarray:
    """True genus classes, or true sizes, of the given samples."""
    if getattr(datamodule, "target", GENUS_TARGET) == GENUS_TARGET:
        return samples["genus_class"].to_numpy()
    return samples[datamodule.target].to_numpy(dtype=float)


def find_learning_rate(cfg: DictConfig, trainer: Trainer, model, datamodule) -> None:
    """Set model.learning_rate with Lightning's learning-rate finder (fastai's lr_find idea).

    Runs on the first fold only; train() reuses the value for the other folds so that every
    fold trains with the same configuration.
    """
    finder = Tuner(trainer).lr_find(model, datamodule=datamodule, **LEARNING_RATE_SEARCH)
    suggestion = finder.suggestion() if finder is not None else None
    if suggestion is None:
        return
    model.learning_rate = float(suggestion)
    with open_dict(cfg):
        cfg.model.learning_rate = float(suggestion)
        cfg.find_learning_rate = False
    print(f"learning rate from lr_find: {suggestion:.2e}")


def train_fold(cfg: DictConfig, fold: int) -> dict:
    """Fit one fold and return its validation predictions per image."""
    with open_dict(cfg):
        cfg.fold = fold
    seed_everything(cfg.seed, workers=True)
    datamodule = hydra.utils.instantiate(cfg.data)
    datamodule.setup("fit")
    model = hydra.utils.instantiate(cfg.model, **datamodule.model_arguments())
    callbacks = instantiate_all(cfg.get("callbacks"))
    loggers = instantiate_all(cfg.get("logger"))
    trainer: Trainer = hydra.utils.instantiate(cfg.trainer, callbacks=callbacks, logger=loggers)
    if cfg.get("find_learning_rate") and not trainer.fast_dev_run:
        find_learning_rate(cfg, trainer, model, datamodule)
    trainer.fit(model, datamodule=datamodule)

    checkpoint = best_checkpoint(callbacks)
    best_epoch = trainer.current_epoch
    if checkpoint:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state["state_dict"])
        best_epoch = int(state["epoch"])
    return {
        "fold": fold,
        "classes": datamodule.classes,
        "tree_ids": datamodule.validation_tree_ids,
        "labels": labels_of(datamodule, datamodule.validation_samples),
        "probabilities": predict(model, datamodule.val_dataloader()),
        "best_checkpoint": checkpoint,
        "best_epoch": best_epoch,
        "train_accuracy": float(trainer.callback_metrics.get("train/accuracy", float("nan"))),
    }


def size_metrics(name: str, task: str, results: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-tree size errors (mean prediction over a tree's images) per fold and pooled."""
    rows: list[dict] = []
    tables = []
    for result in results:
        if len(result["labels"]) == 0:
            continue  # a fold without any tree of known size
        table = (
            pd.DataFrame(
                {
                    "tree_id": np.asarray(result["tree_ids"]),
                    "true_value": result["labels"],
                    "predicted_value": result["probabilities"],
                }
            )
            .groupby("tree_id", as_index=False)[["true_value", "predicted_value"]]
            .mean()
        )
        table.insert(1, "fold", result["fold"])
        tables.append(table)
        rows += size_metric_rows(
            name, task, result["fold"], table["true_value"].values, table["predicted_value"].values
        )
    predictions = pd.concat(tables, ignore_index=True)
    rows += size_metric_rows(
        name, task, POOLED, predictions["true_value"].values, predictions["predicted_value"].values
    )
    return pd.DataFrame(rows).reindex(columns=METRIC_COLUMNS), predictions


def fold_metrics(name: str, results: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-tree and per-image metric rows per fold and pooled, plus per-tree predictions."""
    classes = results[0]["classes"]
    rows: list[dict] = []
    predictions = []
    pooled = {TREE_TASK: ([], []), IMAGE_TASK: ([], [])}
    for result in results:
        tree_ids, truth, tree_probabilities = evaluation.tree_truth_and_probabilities(
            result["tree_ids"], result["labels"], result["probabilities"]
        )
        for task, true_classes, probabilities in [
            (TREE_TASK, truth, tree_probabilities),
            (IMAGE_TASK, result["labels"], result["probabilities"]),
        ]:
            fold_rows = genus_metric_rows(
                name, result["fold"], true_classes, probabilities, classes
            )
            rows += [row | {"task": task} for row in fold_rows]
            pooled[task][0].append(true_classes)
            pooled[task][1].append(probabilities)
        tree_table = pd.DataFrame(
            tree_probabilities, columns=[f"p_{class_name}" for class_name in classes]
        )
        tree_table.insert(0, "true_class", truth)
        tree_table.insert(0, "fold", result["fold"])
        tree_table.insert(0, "tree_id", tree_ids)
        predictions.append(tree_table)
    for task, (truth_parts, probability_parts) in pooled.items():
        pooled_rows = genus_metric_rows(
            name, POOLED, np.concatenate(truth_parts), np.concatenate(probability_parts), classes
        )
        rows += [row | {"task": task} for row in pooled_rows]
    metrics = pd.DataFrame(rows).reindex(columns=METRIC_COLUMNS)
    return metrics, pd.concat(predictions, ignore_index=True)


def train(cfg: DictConfig) -> tuple[float, pd.DataFrame, pd.DataFrame]:
    """All folds of one configuration; returns (mean per-tree macro-F1, metrics, predictions)."""
    results = [train_fold(cfg, fold) for fold in cfg.folds]
    for result in results:
        accuracy = result["train_accuracy"]
        accuracy_text = "" if np.isnan(accuracy) else f", final training accuracy {accuracy:.3f}"
        print(f"fold {result['fold']}: best epoch {result['best_epoch']}{accuracy_text}")
    target = cfg.data.get("target", GENUS_TARGET)
    if target == GENUS_TARGET:
        metrics, predictions = fold_metrics(cfg.display_name, results)
    else:
        metrics, predictions = size_metrics(cfg.display_name, target, results)
    if cfg.report:
        output_directory = Path(cfg.paths.output_dir)
        output_directory.mkdir(parents=True, exist_ok=True)
        metrics.to_csv(output_directory / "metrics.csv", index=False, lineterminator="\n")
        predictions.to_csv(output_directory / "predictions.csv", index=False, lineterminator="\n")
        # The final test refit trains for the median best epoch, with the same learning rate
        # (lr_find's value for fine-tuning), so both are kept with the run.
        best_epochs = pd.DataFrame(
            {
                "fold": [result["fold"] for result in results],
                "best_epoch": [result["best_epoch"] for result in results],
                "learning_rate": cfg.model.get("learning_rate"),
            }
        )
        best_epochs.to_csv(output_directory / "best_epochs.csv", index=False, lineterminator="\n")
    headline_metric = "macro_f1" if target == GENUS_TARGET else "mae_cm"
    headline_task = TREE_TASK if target == GENUS_TARGET else target
    per_fold = metrics[
        (metrics["task"] == headline_task)
        & (metrics["metric"] == headline_metric)
        & (metrics["fold"] != POOLED)
    ]
    return float(per_fold["value"].mean()), metrics, predictions


@hydra.main(version_base="1.3", config_path="../../../configs", config_name="train")
def main(cfg: DictConfig) -> float:
    """Train and return the mean validation per-tree macro-F1 (what a sweep optimises)."""
    fold_mean, metrics, _ = train(cfg)
    pooled = metrics[(metrics["fold"] == POOLED) & (metrics["task"] != IMAGE_TASK)]
    print(pooled[["metric", "value", "ci_low", "ci_high", "trees"]].round(3).to_string(index=False))
    print(f"mean over folds of the headline metric: {fold_mean:.3f}")
    print(f"outputs in {cfg.paths.output_dir}")
    # A sweep maximises this value; an error (MAE) is returned negated so larger is better.
    return fold_mean if cfg.data.get("target", GENUS_TARGET) == GENUS_TARGET else -fold_mean


if __name__ == "__main__":
    main()

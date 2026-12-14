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
from omegaconf import DictConfig, open_dict

from treewatch import evaluation
from treewatch.baselines import METRIC_COLUMNS, POOLED, genus_metric_rows

TREE_TASK = "genus"
IMAGE_TASK = "genus (image level)"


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


def train_fold(cfg: DictConfig, fold: int) -> dict:
    """Fit one fold and return its validation predictions per image."""
    with open_dict(cfg):
        cfg.fold = fold
    seed_everything(cfg.seed, workers=True)
    datamodule = hydra.utils.instantiate(cfg.data)
    datamodule.setup("fit")
    model = hydra.utils.instantiate(
        cfg.model,
        input_dimension=datamodule.input_dimension,
        class_count=len(datamodule.classes),
        class_weights=datamodule.class_weights,
    )
    callbacks = instantiate_all(cfg.get("callbacks"))
    loggers = instantiate_all(cfg.get("logger"))
    trainer: Trainer = hydra.utils.instantiate(cfg.trainer, callbacks=callbacks, logger=loggers)
    trainer.fit(model, datamodule=datamodule)

    checkpoint = best_checkpoint(callbacks)
    if checkpoint:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state["state_dict"])
    model.eval()
    features, labels = datamodule.validation_dataset.tensors
    with torch.no_grad():
        probabilities = model(features).softmax(dim=1).numpy()
    return {
        "fold": fold,
        "classes": datamodule.classes,
        "tree_ids": datamodule.validation_tree_ids,
        "labels": np.array(datamodule.classes)[labels.numpy()],
        "probabilities": probabilities,
        "best_checkpoint": checkpoint,
        "train_accuracy": float(trainer.callback_metrics.get("train/accuracy", float("nan"))),
    }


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
        print(f"fold {result['fold']}: final training accuracy {result['train_accuracy']:.3f}")
    metrics, predictions = fold_metrics(cfg.display_name, results)
    if cfg.report:
        output_directory = Path(cfg.paths.output_dir)
        output_directory.mkdir(parents=True, exist_ok=True)
        metrics.to_csv(output_directory / "metrics.csv", index=False, lineterminator="\n")
        predictions.to_csv(output_directory / "predictions.csv", index=False, lineterminator="\n")
    per_fold = metrics[
        (metrics["task"] == TREE_TASK)
        & (metrics["metric"] == "macro_f1")
        & (metrics["fold"] != POOLED)
    ]
    return float(per_fold["value"].mean()), metrics, predictions


@hydra.main(version_base="1.3", config_path="../../../configs", config_name="train")
def main(cfg: DictConfig) -> float:
    """Train and return the mean validation per-tree macro-F1 (what a sweep optimises)."""
    mean_macro_f1, metrics, _ = train(cfg)
    pooled = metrics[(metrics["fold"] == POOLED) & (metrics["task"] == TREE_TASK)]
    print(pooled[["metric", "value", "ci_low", "ci_high", "trees"]].round(3).to_string(index=False))
    print(f"mean validation per-tree macro-F1 over folds: {mean_macro_f1:.3f}")
    print(f"outputs in {cfg.paths.output_dir}")
    return mean_macro_f1


if __name__ == "__main__":
    main()

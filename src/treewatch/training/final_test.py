"""The single evaluation on the test split: refit the chosen configuration, score the test trees.

Run once, after cross-validation has chosen the configuration, for example
`uv run python -m treewatch.training.final_test experiment=m2_dinov2_linear`.
The chosen experiment's latest cross-validation run supplies the number of epochs (median best
epoch over its folds) and, for fine-tuning, the learning rate found by lr_find. The model is
trained on every development tree (cross-validation trees plus owner-genus trees) without
looking at the test trees, then predicts them once. A second run is refused unless
`allow_repeat=true`, which the README must then state.
"""

from dataclasses import dataclass
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
from lightning import LightningDataModule, LightningModule, Trainer, seed_everything
from lightning.pytorch.loggers import CSVLogger
from omegaconf import DictConfig, open_dict

from treewatch import evaluation
from treewatch.baselines import METRIC_COLUMNS, TEST_FOLD, genus_metric_rows
from treewatch.training.train import IMAGE_TASK, TREE_TASK, labels_of, predict

FINAL_TEST_DIRECTORY = Path("runs/final_test")
REFIT_LOG_NAME = "refit"


def previous_final_tests(final_test_directory: Path = FINAL_TEST_DIRECTORY) -> list[Path]:
    return sorted(final_test_directory.glob("*/metrics.csv"))


def latest_cross_validation_run(experiment_directory: Path) -> Path:
    """The newest runs/<experiment>/<time>/ that recorded its best epochs."""
    runs = sorted(
        run
        for run in experiment_directory.glob("*")
        if (run / "best_epochs.csv").exists() and not run.name.startswith("multirun_")
    )
    if not runs:
        raise FileNotFoundError(
            f"no cross-validation run with best_epochs.csv under {experiment_directory}"
        )
    return runs[-1]


def refit_settings(best_epochs: pd.DataFrame) -> tuple[int, float | None]:
    """Epoch count (median best epoch, counted from 1) and the recorded learning rate."""
    epochs = int(np.median(best_epochs["best_epoch"])) + 1
    rates = best_epochs.get("learning_rate", pd.Series(dtype=float)).dropna()
    return epochs, (float(rates.iloc[0]) if len(rates) else None)


def metrics_on_test_split(
    name: str, tree_ids, labels: np.ndarray, probabilities: np.ndarray, classes
):
    """Per-tree and per-image genus rows for the test split, with bootstrap intervals."""
    tree_order, truth, tree_probabilities = evaluation.tree_truth_and_probabilities(
        tree_ids, labels, probabilities
    )
    rows = [
        row | {"task": task}
        for task, true_classes, task_probabilities in [
            (TREE_TASK, truth, tree_probabilities),
            (IMAGE_TASK, labels, probabilities),
        ]
        for row in genus_metric_rows(name, TEST_FOLD, true_classes, task_probabilities, classes)
    ]
    predictions = pd.DataFrame(
        tree_probabilities, columns=[f"p_{class_name}" for class_name in classes]
    )
    predictions.insert(0, "true_class", truth)
    predictions.insert(0, "fold", TEST_FOLD)
    predictions.insert(0, "tree_id", tree_order)
    return pd.DataFrame(rows).reindex(columns=METRIC_COLUMNS), predictions


@dataclass
class FinalRefit:
    """The model refit on every development tree, with what it was refit like."""

    model: LightningModule
    datamodule: LightningDataModule
    source_run: Path
    epochs: int
    learning_rate: float | None


def refit_final_model(cfg: DictConfig, output_directory: Path) -> FinalRefit:
    """Train the chosen configuration on all development trees, as the final evaluation does.

    Shared by the single test evaluation and the model export, so the exported model is the
    evaluated one. Only the training data loader is used: no validation during the refit, so the
    test trees cannot influence training in any way.
    """
    source_run = latest_cross_validation_run(Path("runs") / cfg.experiment_name)
    epochs, learning_rate = refit_settings(pd.read_csv(source_run / "best_epochs.csv"))
    print(f"refit like {source_run}: {epochs} epochs, learning rate {learning_rate}")
    with open_dict(cfg):
        cfg.fold = -1
        cfg.data.final = True
        if learning_rate is not None and "learning_rate" in cfg.model:
            cfg.model.learning_rate = learning_rate
    seed_everything(cfg.seed, workers=True)
    datamodule = hydra.utils.instantiate(cfg.data)
    datamodule.setup("fit")
    model = hydra.utils.instantiate(cfg.model, **datamodule.model_arguments())
    trainer = Trainer(
        accelerator="cpu",
        devices=1,
        min_epochs=epochs,
        max_epochs=epochs,
        limit_val_batches=0,
        num_sanity_val_steps=0,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        deterministic=True,
        logger=CSVLogger(output_directory, name=REFIT_LOG_NAME, version=""),
        log_every_n_steps=1,
    )
    trainer.fit(model, train_dataloaders=datamodule.train_dataloader())
    return FinalRefit(model, datamodule, source_run, epochs, learning_rate)


def final_test(cfg: DictConfig) -> pd.DataFrame:
    if previous_final_tests() and not cfg.allow_repeat:
        raise SystemExit(
            f"the test split was already evaluated ({previous_final_tests()[0]}); "
            "rerun only with allow_repeat=true and say so in the README"
        )
    output_directory = Path(cfg.paths.output_dir)
    refit = refit_final_model(cfg, output_directory)
    datamodule = refit.datamodule
    probabilities = predict(refit.model, datamodule.val_dataloader())
    metrics, predictions = metrics_on_test_split(
        cfg.display_name,
        datamodule.validation_tree_ids,
        labels_of(datamodule, datamodule.validation_samples),
        probabilities,
        datamodule.classes,
    )
    output_directory.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_directory / "metrics.csv", index=False, lineterminator="\n")
    predictions.to_csv(output_directory / "predictions.csv", index=False, lineterminator="\n")
    (output_directory / "source_run.txt").write_text(
        f"{refit.source_run.as_posix()}\nepochs={refit.epochs}\n"
        f"learning_rate={refit.learning_rate}\n",
        encoding="utf-8",
    )
    return metrics


@hydra.main(version_base="1.3", config_path="../../../configs", config_name="final_test")
def main(cfg: DictConfig) -> None:
    """Evaluate the chosen configuration once on the test split."""
    metrics = final_test(cfg)
    shown = metrics[metrics["task"] == TREE_TASK]
    print(shown[["metric", "value", "ci_low", "ci_high", "trees"]].round(3).to_string(index=False))
    print(f"outputs in {cfg.paths.output_dir}")


if __name__ == "__main__":
    main()

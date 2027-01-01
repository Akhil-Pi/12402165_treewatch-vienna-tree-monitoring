"""The trained heads of M2 and S1, scored without picking an epoch on the scored trees.

Each head trains for a fixed number of epochs with early stopping off. That number is the
median best epoch of the experiment's old folds, which were chosen on the same trees, so
these scores stay slightly flattering; the logistic recipes have no such number.
"""

from functools import partial
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import torch
from hydra import compose, initialize_config_dir
from lightning import Trainer, seed_everything
from omegaconf import DictConfig

from treewatch.baselines import development_samples
from treewatch.splits import SPLIT_CROSS_VALIDATION
from treewatch.training.datamodules import EmbeddingDataModule
from treewatch.training.final_test import refit_settings
from treewatch.training.train import predict as predict_probabilities

CONFIG_DIRECTORY = Path(__file__).resolve().parents[3] / "configs"
# Only a marker for the data module: which rows are held out is decided by the caller.
TRAINING_FOLD = 0
HELD_OUT_FOLD = 1


def recorded_epochs(experiment: str, runs_directory: Path = Path("runs")) -> int:
    """Median best epoch over the folds of the newest run, read from its checkpoints."""
    runs = sorted(
        path
        for path in (runs_directory / experiment).glob("*")
        if not path.name.startswith("multirun_") and list(path.glob("fold_*/checkpoints/best.ckpt"))
    )
    if not runs:
        raise FileNotFoundError(f"no run of {experiment} with checkpoints under {runs_directory}")
    epochs = [
        int(torch.load(path, map_location="cpu", weights_only=True)["epoch"])
        for path in sorted(runs[-1].glob("fold_*/checkpoints/best.ckpt"))
    ]
    return refit_settings(pd.DataFrame({"best_epoch": epochs}))[0]


def experiment_config(experiment: str) -> DictConfig:
    with initialize_config_dir(config_dir=str(CONFIG_DIRECTORY), version_base="1.3"):
        return compose(config_name="train", overrides=[f"experiment={experiment}"])


def _predict_held_out(
    cfg: DictConfig,
    embeddings: pd.DataFrame,
    seed: int,
    classes: list[str],
    epochs: int,
    training: pd.DataFrame,
    validation: pd.DataFrame,
) -> np.ndarray:
    # The data module wants a label per row. A class from the training trees is filled in for
    # the held-out ones; it is never used, because nothing is validated during training.
    placeholder = training["genus_class"].iloc[0]
    held_out = validation.assign(
        split=SPLIT_CROSS_VALIDATION,
        fold=HELD_OUT_FOLD,
        label_source="register",
        genus_class=placeholder,
    )
    samples = pd.concat([training.assign(fold=TRAINING_FOLD), held_out], ignore_index=True)
    if len(development_samples(samples)) != len(samples):
        raise AssertionError("test samples reached a fair score")

    seed_everything(seed, workers=True, verbose=False)
    datamodule = EmbeddingDataModule(
        cfg.data.samples_csv,
        cfg.data.embeddings_path,
        HELD_OUT_FOLD,
        include_frames=cfg.data.include_frames,
        include_owner_trees=cfg.data.include_owner_trees,
        batch_size=cfg.data.batch_size,
        samples=samples,
        embeddings=embeddings,
    )
    datamodule.setup("fit")
    if list(datamodule.validation_samples["image_path"]) != list(validation["image_path"]):
        raise AssertionError("held-out images are missing or out of order")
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
        logger=False,
    )
    trainer.fit(model, train_dataloaders=datamodule.train_dataloader())
    probabilities = predict_probabilities(model, datamodule.val_dataloader())
    return (
        pd.DataFrame(probabilities, columns=datamodule.classes)
        .reindex(columns=classes, fill_value=0.0)
        .to_numpy()
    )


def fixed_epoch_predictor(
    experiment: str, embeddings: pd.DataFrame, seed: int, classes: list[str], epochs: int
):
    """predict(training, validation) for fair_scores, with the experiment's own settings."""
    return partial(
        _predict_held_out, experiment_config(experiment), embeddings, seed, classes, epochs
    )

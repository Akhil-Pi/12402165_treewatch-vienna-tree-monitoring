"""Rung M6b: fastai's default fine-tuning recipe on the same folds, compared with M6 (Lightning).

fastai is an optional dependency group and is never imported by the treewatch package:
    uv sync --group fastai
    python experiments/fastai_recipe.py            # all 5 folds, writes runs/m6b_fastai/<time>/
    python experiments/fastai_recipe.py --smoke    # one tiny batch, writes nothing

Only the training recipe differs from M6: the same backbone (DINOv2-small at 224 px), the same
fold images (photos plus owner-genus trees, no frames, from `split_for_fold`) and the same
per-tree scoring (`fold_metrics`). The recipe is fastai's default: Resize(460) then
aug_transforms(size=224) (no vertical flip), lr_find, and fine_tune (one frozen epoch, then
the whole network unfrozen with discriminative learning rates and one-cycle schedules), with
fastai's unweighted cross-entropy. The test split is never read.
"""

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from fastai.vision.all import (
    CategoryBlock,
    ColSplitter,
    DataBlock,
    ImageBlock,
    PILImage,
    Resize,
    accuracy,
    aug_transforms,
    set_seed,
    vision_learner,
)

from treewatch.baselines import development_samples
from treewatch.dataset import classes_from_samples, read_samples
from treewatch.features import BACKBONES, load_image
from treewatch.training.datamodules import split_for_fold
from treewatch.training.train import fold_metrics

EXPERIMENT_NAME = "m6b_fastai"
DISPLAY_NAME = "M6b DINOv2-small, fastai recipe"
BACKBONE = "dinov2_small"
FOLDS = [0, 1, 2, 3, 4]
FINE_TUNE_EPOCHS = 5
BATCH_SIZE = 16
# fastai's documented default pipeline: large item resize, then random crops on the batch.
ITEM_RESIZE_PIXELS = 460
# Shorter than fastai's default (100 steps): every step is a full ViT forward and backward pass.
LEARNING_RATE_SEARCH_STEPS = 40
SEED = 0


def upright_image(row) -> PILImage:
    """The photo turned upright by its EXIF orientation, as for every other model."""
    return PILImage(load_image(Path(row["image_path"])))


def fold_dataloaders(training: pd.DataFrame, validation: pd.DataFrame, classes: list[str]):
    items = pd.concat(
        [training.assign(is_valid=False), validation.assign(is_valid=True)], ignore_index=True
    )
    block = DataBlock(
        # sort=False keeps our class order, so probability columns line up with `classes`;
        # fastai sorts the vocabulary by default.
        blocks=(ImageBlock, CategoryBlock(vocab=classes, sort=False)),
        get_x=upright_image,
        get_y=lambda row: row["genus_class"],
        splitter=ColSplitter("is_valid"),
        item_tfms=Resize(ITEM_RESIZE_PIXELS),
        batch_tfms=aug_transforms(size=BACKBONES[BACKBONE].image_size),
    )
    # num_workers=0: worker processes on Windows would re-import the whole stack per worker.
    return block.dataloaders(items, bs=BATCH_SIZE, num_workers=0, shuffle=True)


def train_fold(samples: pd.DataFrame, fold: int, classes: list[str], learning_rate, smoke: bool):
    """Fine-tune on one fold; returns validation predictions and the learning rate used."""
    training, validation = split_for_fold(
        samples, fold, include_frames=False, include_owner_trees=True
    )
    if smoke:
        training, validation = training.head(BATCH_SIZE), validation.head(BATCH_SIZE // 2)
    set_seed(SEED, reproducible=True)
    dataloaders = fold_dataloaders(training, validation, classes)
    settings = BACKBONES[BACKBONE]
    learner = vision_learner(
        dataloaders,
        settings.timm_model,
        pretrained=True,
        metrics=accuracy,
        img_size=settings.image_size,
    )
    if smoke:
        learner.fine_tune(1, base_lr=1e-3)
    else:
        if learning_rate is None:
            learning_rate = float(learner.lr_find(num_it=LEARNING_RATE_SEARCH_STEPS).valley)
            print(f"learning rate from lr_find (fold {fold}): {learning_rate:.2e}")
        learner.fine_tune(FINE_TUNE_EPOCHS, base_lr=learning_rate)
    if list(dataloaders.vocab) != list(classes):
        raise ValueError(f"fastai class order {list(dataloaders.vocab)} differs from {classes}")
    probabilities, _ = learner.get_preds(dl=dataloaders.valid)
    return {
        "fold": fold,
        "classes": classes,
        "tree_ids": validation["tree_id"].reset_index(drop=True),
        "labels": validation["genus_class"].to_numpy(),
        "probabilities": probabilities.numpy(),
    }, learning_rate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--samples-csv", type=Path, default=Path("manifests/labelled_samples.csv"))
    parser.add_argument("--smoke", action="store_true", help="one tiny batch, nothing written")
    arguments = parser.parse_args()

    samples = read_samples(arguments.samples_csv)
    classes = classes_from_samples(development_samples(samples))
    learning_rate = None
    results = []
    for fold in FOLDS[:1] if arguments.smoke else FOLDS:
        result, learning_rate = train_fold(samples, fold, classes, learning_rate, arguments.smoke)
        results.append(result)
    metrics, predictions = fold_metrics(DISPLAY_NAME, results)
    tree_rows = metrics[(metrics["task"] == "genus") & (metrics["fold"] == "pooled")]
    print(tree_rows[["metric", "value", "ci_low", "ci_high", "trees"]].round(3).to_string())
    if arguments.smoke:
        return
    folds = metrics[
        (metrics["task"] == "genus")
        & (metrics["metric"] == "macro_f1")
        & (metrics["fold"] != "pooled")
    ]
    print(f"mean validation per-tree macro-F1 over folds: {np.mean(folds['value']):.3f}")
    output = Path("runs") / EXPERIMENT_NAME / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output / "metrics.csv", index=False, lineterminator="\n")
    predictions.to_csv(output / "predictions.csv", index=False, lineterminator="\n")
    (output / "learning_rate.txt").write_text(f"{learning_rate}\n", encoding="utf-8")
    print(f"outputs in {output}")


if __name__ == "__main__":
    main()

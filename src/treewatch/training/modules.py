"""Lightning modules: genus heads on frozen embeddings, a fine-tuned backbone, a size regressor.

The two genus modules share `GenusClassifierBase`, so loss, metrics and per-tree scoring exist
once and every genus model is selected and reported the same way.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd
import torch
from lightning import LightningModule
from torch import nn
from torch.nn import functional
from torchmetrics.classification import MulticlassAccuracy, MulticlassF1Score

from treewatch import evaluation
from treewatch.features import create_backbone


def build_head(
    input_dimension: int, class_count: int, hidden_dimension: int | None, dropout: float
) -> nn.Module:
    """Linear head, or one hidden layer with dropout when hidden_dimension is set."""
    if hidden_dimension is None:
        return nn.Sequential(nn.Dropout(dropout), nn.Linear(input_dimension, class_count))
    return nn.Sequential(
        nn.Linear(input_dimension, hidden_dimension),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dimension, class_count),
    )


class GenusClassifierBase(LightningModule):
    """Weighted cross-entropy; validation scored per image and per tree (mean probabilities).

    Subclasses build the network in __init__ after calling this one, then call
    save_hyperparameters, and define forward.
    """

    def __init__(
        self,
        class_count: int,
        optimizer: Callable[..., torch.optim.Optimizer],
        scheduler: Callable[..., object] | None,
        class_weights: list[float] | None,
    ) -> None:
        super().__init__()
        # The optimiser and scheduler factories are kept as attributes, not hyperparameters:
        # they need not be picklable, and checkpoints then hold only plain values.
        self.optimizer_factory = optimizer
        self.scheduler_factory = scheduler
        weights = torch.tensor(class_weights, dtype=torch.float32) if class_weights else None
        self.register_buffer("class_weights", weights)
        self.train_macro_f1 = MulticlassF1Score(num_classes=class_count, average="macro")
        self.train_accuracy = MulticlassAccuracy(num_classes=class_count, average="micro")
        self.validation_probabilities: list[torch.Tensor] = []
        self.validation_labels: list[torch.Tensor] = []

    def loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return functional.cross_entropy(logits, labels, weight=self.class_weights)

    def training_step(self, batch, batch_index: int) -> torch.Tensor:
        inputs, labels = batch
        logits = self(inputs)
        loss = self.loss(logits, labels)
        self.train_macro_f1(logits, labels)
        self.train_accuracy(logits, labels)
        self.log("train/loss", loss, on_step=False, on_epoch=True)
        self.log("train/macro_f1", self.train_macro_f1, on_step=False, on_epoch=True)
        self.log("train/accuracy", self.train_accuracy, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_index: int) -> None:
        inputs, labels = batch
        logits = self(inputs)
        self.log("val/loss", self.loss(logits, labels), on_step=False, on_epoch=True)
        self.validation_probabilities.append(logits.softmax(dim=1).detach())
        self.validation_labels.append(labels)

    def predict_step(self, batch, batch_index: int = 0) -> torch.Tensor:
        """Class probabilities per image."""
        inputs, _ = batch
        return self(inputs).softmax(dim=1)

    def on_validation_epoch_end(self) -> None:
        probabilities = torch.cat(self.validation_probabilities).cpu().numpy()
        labels = torch.cat(self.validation_labels).cpu().numpy()
        self.validation_probabilities.clear()
        self.validation_labels.clear()
        classes = list(range(self.hparams.class_count))
        image_f1 = evaluation.macro_f1(labels, probabilities.argmax(axis=1), classes)
        self.log("val/macro_f1", image_f1)
        tree_ids = validation_tree_ids(self)
        # overfit_batches validates on training batches, which have no tree IDs to match.
        if tree_ids is None or len(tree_ids) != len(labels):
            self.log("val/tree_macro_f1", image_f1)
            return
        self.log("val/tree_macro_f1", per_tree_macro_f1(tree_ids, labels, probabilities, classes))

    def configure_optimizers(self):
        trainable = [parameter for parameter in self.parameters() if parameter.requires_grad]
        optimizer = self.optimizer_factory(params=trainable)
        if self.scheduler_factory is None:
            return optimizer
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": self.scheduler_factory(optimizer=optimizer)},
        }


class TreeClassifierModule(GenusClassifierBase):
    """Genus head (linear, or one hidden layer) on frozen-backbone embeddings."""

    def __init__(
        self,
        input_dimension: int,
        class_count: int,
        optimizer: Callable[..., torch.optim.Optimizer],
        scheduler: Callable[..., object] | None = None,
        hidden_dimension: int | None = None,
        dropout: float = 0.0,
        class_weights: list[float] | None = None,
    ) -> None:
        super().__init__(class_count, optimizer, scheduler, class_weights)
        self.save_hyperparameters(ignore=["optimizer", "scheduler", "class_weights"])
        self.head = build_head(input_dimension, class_count, hidden_dimension, dropout)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.head(features)


class FineTuneClassifierModule(GenusClassifierBase):
    """A pretrained backbone with its last stage unfrozen and a linear genus head (rung M6).

    The learning rate is an attribute so that Lightning's `Tuner.lr_find` can set it; training
    uses a one-cycle schedule up to that rate (fastai's recipe, inside Lightning).
    """

    def __init__(
        self,
        backbone: str,
        class_count: int,
        optimizer: Callable[..., torch.optim.Optimizer],
        learning_rate: float = 1e-4,
        pretrained: bool = True,
        class_weights: list[float] | None = None,
    ) -> None:
        super().__init__(class_count, optimizer, None, class_weights)
        self.save_hyperparameters(ignore=["optimizer", "class_weights"])
        self.learning_rate = learning_rate
        self.backbone = create_backbone(backbone, pretrained=pretrained)
        for parameter in last_stage_parameters(self.backbone):
            parameter.requires_grad = True
        self.head = nn.Linear(self.backbone.num_features, class_count)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(images))

    def configure_optimizers(self):
        trainable = [parameter for parameter in self.parameters() if parameter.requires_grad]
        optimizer = self.optimizer_factory(params=trainable, lr=self.learning_rate)
        schedule = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=self.learning_rate,
            total_steps=max(int(self.trainer.estimated_stepping_batches), 1),
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": schedule, "interval": "step"},
        }


def last_stage_parameters(backbone: nn.Module) -> list[nn.Parameter]:
    """Parameters of the last stage: a ViT's last block and final norm, or ResNet's layer4."""
    if hasattr(backbone, "blocks"):
        modules = [backbone.blocks[-1], backbone.norm]
    elif hasattr(backbone, "layer4"):
        modules = [backbone.layer4]
    else:
        raise ValueError(f"no known last stage in {type(backbone).__name__}")
    return [parameter for module in modules for parameter in module.parameters()]


class TreeRegressorModule(LightningModule):
    """Linear head on frozen embeddings for a size in cm (rung M7), with L1 loss.

    The head predicts in standard units of the training target, so one learning rate suits
    any size; outputs are converted back to cm.
    """

    def __init__(
        self,
        input_dimension: int,
        optimizer: Callable[..., torch.optim.Optimizer],
        target_mean: float = 0.0,
        target_std: float = 1.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=["optimizer"])
        self.optimizer_factory = optimizer
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(input_dimension, 1))
        self.validation_predictions: list[torch.Tensor] = []
        self.validation_targets: list[torch.Tensor] = []

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        standard_units = self.head(features).squeeze(1)
        return standard_units * self.hparams.target_std + self.hparams.target_mean

    def loss(self, predicted: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return functional.l1_loss(predicted, targets) / self.hparams.target_std

    def training_step(self, batch, batch_index: int) -> torch.Tensor:
        features, targets = batch
        predicted = self(features)
        loss = self.loss(predicted, targets)
        self.log("train/loss", loss, on_step=False, on_epoch=True)
        self.log("train/mae", functional.l1_loss(predicted, targets), on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_index: int) -> None:
        features, targets = batch
        predicted = self(features)
        self.log("val/loss", self.loss(predicted, targets), on_step=False, on_epoch=True)
        self.validation_predictions.append(predicted.detach())
        self.validation_targets.append(targets)

    def predict_step(self, batch, batch_index: int = 0) -> torch.Tensor:
        features, _ = batch
        return self(features)

    def on_validation_epoch_end(self) -> None:
        predicted = torch.cat(self.validation_predictions).cpu().numpy()
        targets = torch.cat(self.validation_targets).cpu().numpy()
        self.validation_predictions.clear()
        self.validation_targets.clear()
        tree_ids = validation_tree_ids(self)
        if tree_ids is not None and len(tree_ids) == len(targets):
            per_tree = (
                pd.DataFrame(
                    {"tree_id": np.asarray(tree_ids), "true": targets, "predicted": predicted}
                )
                .groupby("tree_id")[["true", "predicted"]]
                .mean()
            )
            targets, predicted = per_tree["true"].to_numpy(), per_tree["predicted"].to_numpy()
        self.log("val/tree_mae", evaluation.mean_absolute_error(targets, predicted))

    def configure_optimizers(self):
        return self.optimizer_factory(params=self.parameters())


def validation_tree_ids(module: LightningModule):
    """Tree ID per validation image, from the attached data module (None without one)."""
    trainer = getattr(module, "_trainer", None)
    datamodule = getattr(trainer, "datamodule", None)
    return getattr(datamodule, "validation_tree_ids", None)


def per_tree_macro_f1(tree_ids, labels: np.ndarray, probabilities: np.ndarray, classes: list):
    """Macro-F1 after averaging the class probabilities over each tree's images."""
    _, truth, tree_probabilities = evaluation.tree_truth_and_probabilities(
        tree_ids, labels, probabilities
    )
    return evaluation.macro_f1(truth, tree_probabilities.argmax(axis=1), classes)

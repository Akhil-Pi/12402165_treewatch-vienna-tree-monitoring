"""Lightning module: a small classification head on frozen-backbone embeddings."""

from collections.abc import Callable

import numpy as np
import torch
from lightning import LightningModule
from torch import nn
from torch.nn import functional
from torchmetrics.classification import MulticlassAccuracy, MulticlassF1Score

from treewatch import evaluation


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


class TreeClassifierModule(LightningModule):
    """Genus head with weighted cross-entropy; validation is scored per image and per tree."""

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
        super().__init__()
        # The optimiser and scheduler factories are kept as attributes, not hyperparameters:
        # they need not be picklable, and checkpoints then hold only plain values.
        self.save_hyperparameters(ignore=["optimizer", "scheduler", "class_weights"])
        self.optimizer_factory = optimizer
        self.scheduler_factory = scheduler
        self.head = build_head(input_dimension, class_count, hidden_dimension, dropout)
        weights = torch.tensor(class_weights, dtype=torch.float32) if class_weights else None
        self.register_buffer("class_weights", weights)
        self.train_macro_f1 = MulticlassF1Score(num_classes=class_count, average="macro")
        self.train_accuracy = MulticlassAccuracy(num_classes=class_count, average="micro")
        self.validation_probabilities: list[torch.Tensor] = []
        self.validation_labels: list[torch.Tensor] = []

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.head(features)

    def loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return functional.cross_entropy(logits, labels, weight=self.class_weights)

    def training_step(self, batch, batch_index: int) -> torch.Tensor:
        features, labels = batch
        logits = self(features)
        loss = self.loss(logits, labels)
        self.train_macro_f1(logits, labels)
        self.train_accuracy(logits, labels)
        self.log("train/loss", loss, on_step=False, on_epoch=True)
        self.log("train/macro_f1", self.train_macro_f1, on_step=False, on_epoch=True)
        self.log("train/accuracy", self.train_accuracy, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_index: int) -> None:
        features, labels = batch
        logits = self(features)
        self.log("val/loss", self.loss(logits, labels), on_step=False, on_epoch=True)
        self.validation_probabilities.append(logits.softmax(dim=1).detach())
        self.validation_labels.append(labels)

    def on_validation_epoch_end(self) -> None:
        probabilities = torch.cat(self.validation_probabilities).cpu().numpy()
        labels = torch.cat(self.validation_labels).cpu().numpy()
        self.validation_probabilities.clear()
        self.validation_labels.clear()
        classes = list(range(self.hparams.class_count))
        image_f1 = evaluation.macro_f1(labels, probabilities.argmax(axis=1), classes)
        self.log("val/macro_f1", image_f1)
        tree_ids = self.validation_tree_ids()
        # overfit_batches validates on training batches, which have no tree IDs to match.
        if tree_ids is None or len(tree_ids) != len(labels):
            self.log("val/tree_macro_f1", image_f1)
            return
        self.log("val/tree_macro_f1", per_tree_macro_f1(tree_ids, labels, probabilities, classes))

    def validation_tree_ids(self):
        datamodule = getattr(self.trainer, "datamodule", None)
        return getattr(datamodule, "validation_tree_ids", None)

    def configure_optimizers(self):
        optimizer = self.optimizer_factory(params=self.parameters())
        if self.scheduler_factory is None:
            return optimizer
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": self.scheduler_factory(optimizer=optimizer)},
        }


def per_tree_macro_f1(tree_ids, labels: np.ndarray, probabilities: np.ndarray, classes: list):
    """Macro-F1 after averaging the class probabilities over each tree's images."""
    _, truth, tree_probabilities = evaluation.tree_truth_and_probabilities(
        tree_ids, labels, probabilities
    )
    return evaluation.macro_f1(truth, tree_probabilities.argmax(axis=1), classes)

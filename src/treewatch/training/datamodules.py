"""Lightning data module over cached backbone embeddings, one cross-validation fold at a time."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from lightning import LightningDataModule
from torch.utils.data import DataLoader, TensorDataset

from treewatch.baselines import development_samples, evaluation_images
from treewatch.dataset import LABEL_SOURCE_REGISTER, classes_from_samples, read_samples
from treewatch.features import read_embeddings
from treewatch.splits import SPLIT_CROSS_VALIDATION, SPLIT_TEST

VALIDATION_BATCH_SIZE = 1024


class EmbeddingDataModule(LightningDataModule):
    """Training and validation embeddings for one fold; the test split is never loaded.

    Training: register trees outside the fold, plus owner-genus trees and video frames when
    switched on. Validation: the fold's register trees, judged from their photos (frames only
    for a tree without a photo), so every model is validated on the same images.
    """

    def __init__(
        self,
        samples_csv: str,
        embeddings_path: str,
        fold: int,
        include_frames: bool = False,
        include_owner_trees: bool = True,
        batch_size: int = 32,
        samples: pd.DataFrame | None = None,
        embeddings: pd.DataFrame | None = None,
    ) -> None:
        super().__init__()
        self.samples_csv = samples_csv
        self.embeddings_path = embeddings_path
        self.fold = fold
        self.include_frames = include_frames
        self.include_owner_trees = include_owner_trees
        self.batch_size = batch_size
        # Tables can be passed directly (tests); otherwise they are read in setup().
        self._samples = samples
        self._embeddings = embeddings
        self.classes: list[str] = []

    def setup(self, stage: str | None = None) -> None:
        if self.classes:
            return
        samples = self._samples if self._samples is not None else read_samples(self.samples_csv)
        samples = development_samples(samples)
        if (samples["split"] == SPLIT_TEST).any():
            raise AssertionError("test samples reached the training data module")
        embeddings = (
            self._embeddings
            if self._embeddings is not None
            else read_embeddings(Path(self.embeddings_path))
        )
        self.classes = classes_from_samples(samples)

        is_register = samples["label_source"] == LABEL_SOURCE_REGISTER
        in_fold = (samples["split"] == SPLIT_CROSS_VALIDATION) & (samples["fold"] == self.fold)
        validation = evaluation_images(samples[in_fold])
        training = samples[~in_fold & (is_register | self.include_owner_trees)]
        if not self.include_frames:
            training = evaluation_images(training)

        self.training_samples = training.reset_index(drop=True)
        self.validation_samples = validation.reset_index(drop=True)
        training_features = self.features_of(training, embeddings)
        # Standardise with training statistics only, so validation leaks nothing.
        self.feature_mean = training_features.mean(axis=0)
        self.feature_std = training_features.std(axis=0) + 1e-6
        self.training_dataset = self.tensor_dataset(training, training_features)
        self.validation_dataset = self.tensor_dataset(
            validation, self.features_of(validation, embeddings)
        )
        self.class_weights = self.balanced_class_weights(training["genus_class"])

    @staticmethod
    def features_of(samples: pd.DataFrame, embeddings: pd.DataFrame) -> np.ndarray:
        missing = sorted(set(samples["image_path"]) - set(embeddings.index))
        if missing:
            raise KeyError(f"{len(missing)} images have no embedding, e.g. {missing[:3]}")
        return embeddings.loc[samples["image_path"]].to_numpy(dtype=np.float32)

    def tensor_dataset(self, samples: pd.DataFrame, features: np.ndarray) -> TensorDataset:
        class_index = {name: index for index, name in enumerate(self.classes)}
        standardised = (features - self.feature_mean) / self.feature_std
        labels = samples["genus_class"].map(class_index).to_numpy(dtype=np.int64, copy=True)
        return TensorDataset(
            torch.from_numpy(standardised.astype(np.float32)), torch.from_numpy(labels)
        )

    def balanced_class_weights(self, genus_classes: pd.Series) -> list[float]:
        """n_images / (n_classes * n_images_of_class), as scikit-learn's "balanced"."""
        counts = genus_classes.value_counts().reindex(self.classes, fill_value=0)
        present = counts[counts > 0]
        weights = len(genus_classes) / (len(present) * counts.replace(0, np.nan))
        return weights.fillna(0.0).tolist()

    @property
    def input_dimension(self) -> int:
        return int(self.training_dataset.tensors[0].shape[1])

    @property
    def validation_tree_ids(self) -> pd.Series:
        return self.validation_samples["tree_id"]

    def train_dataloader(self) -> DataLoader:
        return DataLoader(self.training_dataset, batch_size=self.batch_size, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return DataLoader(self.validation_dataset, batch_size=VALIDATION_BATCH_SIZE)

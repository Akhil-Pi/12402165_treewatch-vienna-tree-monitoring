"""Lightning data modules, one cross-validation fold at a time: cached embeddings or images.

Both modules take their training and validation samples from `split_for_fold`, so the split
rules exist once. The test split is loaded only with `final=True`, which the single final
evaluation (`treewatch.training.final_test`) alone sets.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset, TensorDataset

from treewatch.baselines import development_samples, evaluation_images
from treewatch.dataset import LABEL_SOURCE_REGISTER, classes_from_samples, read_samples
from treewatch.features import evaluation_transform, load_image, read_embeddings, training_transform
from treewatch.splits import SPLIT_CROSS_VALIDATION, SPLIT_TEST

VALIDATION_BATCH_SIZE = 1024
IMAGE_VALIDATION_BATCH_SIZE = 32
GENUS_TARGET = "genus"
SIZE_TARGETS = ["trunk_circumference_cm"]


def split_for_fold(
    samples: pd.DataFrame,
    fold: int,
    include_frames: bool,
    include_owner_trees: bool,
    final: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(training, validation) samples of one fold, or of the final refit when final=True.

    Training: register trees outside the fold, plus owner-genus trees and video frames when
    switched on. Validation: the fold's register trees, judged from their photos (frames only
    for a tree without a photo), so every model is validated on the same images. With
    final=True, training is every development tree and validation is the test split.
    """
    development = development_samples(samples)
    is_register = development["label_source"] == LABEL_SOURCE_REGISTER
    if final:
        training = development[is_register | include_owner_trees]
        validation = evaluation_images(samples[samples["split"] == SPLIT_TEST])
    else:
        in_fold = (development["split"] == SPLIT_CROSS_VALIDATION) & (development["fold"] == fold)
        training = development[~in_fold & (is_register | include_owner_trees)]
        validation = evaluation_images(development[in_fold])
    if not include_frames:
        training = evaluation_images(training)
    if (training["split"] == SPLIT_TEST).any():
        raise AssertionError("test samples reached the training data")
    return training.reset_index(drop=True), validation.reset_index(drop=True)


def balanced_class_weights(genus_classes: pd.Series, classes: list[str]) -> list[float]:
    """n_images / (n_classes * n_images_of_class), as scikit-learn's "balanced"."""
    counts = genus_classes.value_counts().reindex(classes, fill_value=0)
    present = counts[counts > 0]
    weights = len(genus_classes) / (len(present) * counts.replace(0, np.nan))
    return weights.fillna(0.0).tolist()


class EmbeddingDataModule(LightningDataModule):
    """Standardised embeddings of one fold, labelled with the genus class or a size target.

    For a size target only register trees with a known value are used (sure matches), so
    owner-genus trees never enter it.
    """

    def __init__(
        self,
        samples_csv: str,
        embeddings_path: str,
        fold: int,
        include_frames: bool = False,
        include_owner_trees: bool = True,
        batch_size: int = 32,
        target: str = GENUS_TARGET,
        final: bool = False,
        samples: pd.DataFrame | None = None,
        embeddings: pd.DataFrame | None = None,
    ) -> None:
        super().__init__()
        if target not in [GENUS_TARGET, *SIZE_TARGETS]:
            raise ValueError(f"unknown target '{target}'; use genus or one of {SIZE_TARGETS}")
        self.samples_csv = samples_csv
        self.embeddings_path = embeddings_path
        self.fold = fold
        self.include_frames = include_frames
        self.include_owner_trees = include_owner_trees
        self.batch_size = batch_size
        self.target = target
        self.final = final
        # Tables can be passed directly (tests); otherwise they are read in setup().
        self._samples = samples
        self._embeddings = embeddings
        self.classes: list[str] = []
        self.is_set_up = False

    def setup(self, stage: str | None = None) -> None:
        if self.is_set_up:
            return
        samples = self._samples if self._samples is not None else read_samples(self.samples_csv)
        embeddings = (
            self._embeddings
            if self._embeddings is not None
            else read_embeddings(Path(self.embeddings_path))
        )
        self.classes = classes_from_samples(development_samples(samples))
        training, validation = split_for_fold(
            samples, self.fold, self.include_frames, self.include_owner_trees, self.final
        )
        if self.target != GENUS_TARGET:
            training = training.dropna(subset=[self.target]).reset_index(drop=True)
            validation = validation.dropna(subset=[self.target]).reset_index(drop=True)

        self.training_samples = training
        self.validation_samples = validation
        training_features = self.features_of(training, embeddings)
        # Standardise with training statistics only, so validation leaks nothing.
        self.feature_mean = training_features.mean(axis=0)
        self.feature_std = training_features.std(axis=0) + 1e-6
        self.training_dataset = self.tensor_dataset(training, training_features)
        self.validation_dataset = self.tensor_dataset(
            validation, self.features_of(validation, embeddings)
        )
        self.is_set_up = True

    @staticmethod
    def features_of(samples: pd.DataFrame, embeddings: pd.DataFrame) -> np.ndarray:
        missing = sorted(set(samples["image_path"]) - set(embeddings.index))
        if missing:
            raise KeyError(f"{len(missing)} images have no embedding, e.g. {missing[:3]}")
        return embeddings.loc[samples["image_path"]].to_numpy(dtype=np.float32)

    def labels_of(self, samples: pd.DataFrame) -> torch.Tensor:
        if self.target == GENUS_TARGET:
            class_index = {name: index for index, name in enumerate(self.classes)}
            labels = samples["genus_class"].map(class_index).to_numpy(dtype=np.int64, copy=True)
        else:
            labels = samples[self.target].to_numpy(dtype=np.float32, copy=True)
        return torch.from_numpy(labels)

    def tensor_dataset(self, samples: pd.DataFrame, features: np.ndarray) -> TensorDataset:
        standardised = (features - self.feature_mean) / self.feature_std
        return TensorDataset(
            torch.from_numpy(standardised.astype(np.float32)), self.labels_of(samples)
        )

    @property
    def class_weights(self) -> list[float]:
        return balanced_class_weights(self.training_samples["genus_class"], self.classes)

    def model_arguments(self) -> dict:
        """What the model config cannot know: sizes and weights that depend on the fold."""
        if self.target == GENUS_TARGET:
            return {
                "input_dimension": self.input_dimension,
                "class_count": len(self.classes),
                "class_weights": self.class_weights,
            }
        values = self.training_samples[self.target].astype(float)
        return {
            "input_dimension": self.input_dimension,
            "target_mean": float(values.mean()),
            "target_std": float(values.std(ddof=0) or 1.0),
        }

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


class ImageDataset(Dataset):
    """Images read from disk and transformed on the fly, with integer genus labels."""

    def __init__(self, image_paths: list[str], labels: list[int], transform) -> None:
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int):
        image = self.transform(load_image(Path(self.image_paths[index])))
        return image, self.labels[index]


class ImageDataModule(LightningDataModule):
    """Images of one fold for fine-tuning: augmented for training, deterministic for validation.

    Augmentation (L08): random resized crop (scale 0.6 to 1), horizontal flip and colour jitter;
    no vertical flip, because trees are never upside down in a phone photo.
    """

    def __init__(
        self,
        samples_csv: str,
        backbone: str,
        fold: int,
        include_frames: bool = False,
        include_owner_trees: bool = True,
        batch_size: int = 16,
        final: bool = False,
        samples: pd.DataFrame | None = None,
    ) -> None:
        super().__init__()
        self.samples_csv = samples_csv
        self.backbone = backbone
        self.fold = fold
        self.include_frames = include_frames
        self.include_owner_trees = include_owner_trees
        self.batch_size = batch_size
        self.final = final
        self._samples = samples
        self.classes: list[str] = []
        self.is_set_up = False

    def setup(self, stage: str | None = None) -> None:
        if self.is_set_up:
            return
        samples = self._samples if self._samples is not None else read_samples(self.samples_csv)
        self.classes = classes_from_samples(development_samples(samples))
        self.training_samples, self.validation_samples = split_for_fold(
            samples, self.fold, self.include_frames, self.include_owner_trees, self.final
        )
        class_index = {name: index for index, name in enumerate(self.classes)}
        self.training_dataset = ImageDataset(
            self.training_samples["image_path"].tolist(),
            self.training_samples["genus_class"].map(class_index).tolist(),
            training_transform(self.backbone),
        )
        self.validation_dataset = ImageDataset(
            self.validation_samples["image_path"].tolist(),
            self.validation_samples["genus_class"].map(class_index).tolist(),
            evaluation_transform(self.backbone),
        )
        self.is_set_up = True

    @property
    def class_weights(self) -> list[float]:
        return balanced_class_weights(self.training_samples["genus_class"], self.classes)

    def model_arguments(self) -> dict:
        return {"class_count": len(self.classes), "class_weights": self.class_weights}

    @property
    def validation_tree_ids(self) -> pd.Series:
        return self.validation_samples["tree_id"]

    def train_dataloader(self) -> DataLoader:
        return DataLoader(self.training_dataset, batch_size=self.batch_size, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return DataLoader(self.validation_dataset, batch_size=IMAGE_VALIDATION_BATCH_SIZE)

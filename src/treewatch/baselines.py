"""Baselines on the grouped cross-validation folds; the test split is never read.

Genus: B0 majority class, B1 city-wide genus frequencies, B2 colour + texture random forest
(trained on register trees only, and with the owner-identified trees added).
Size: B0 city median / most common class, B1 the same per true genus ("oracle genus").
"""

from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from skimage.feature import local_binary_pattern
from sklearn.ensemble import RandomForestClassifier

from treewatch import evaluation
from treewatch.dataset import LABEL_SOURCE_REGISTER, OTHER_CLASS
from treewatch.splits import NO_FOLD, SPLIT_CROSS_VALIDATION, SPLIT_EXTRA_TRAINING

FEATURE_IMAGE_WIDTH_PIXELS = 384
HUE_BINS = 16
SATURATION_BINS = 8
VALUE_BINS = 8
# (points, radius) pairs; uniform LBP gives points + 2 bins and is rotation invariant, so
# portrait and landscape images of the same bark give the same histogram.
LOCAL_BINARY_PATTERNS = [(8, 1), (16, 2)]
FOREST_TREES = 500
FOREST_SEED = 0

B0_MAJORITY = "B0 majority"
B1_GENUS_PRIOR = "B1 city genus frequencies"
B2_FOREST = "B2 colour+texture forest"
B2_FOREST_WITH_OWNER = "B2 colour+texture forest + owner trees"
B0_CITY = "B0 city-wide"
B1_ORACLE_GENUS = "B1 per genus (oracle genus)"

METRIC_COLUMNS = ["baseline", "task", "fold", "metric", "value", "ci_low", "ci_high", "trees"]
POOLED = "pooled"
# The single final evaluation on the test split; like pooled rows it carries a bootstrap CI.
TEST_FOLD = "test"
INTERVAL_FOLDS = (POOLED, TEST_FOLD)


def read_image_for_features(path: Path) -> np.ndarray:
    """Read at a quarter of the size (fast for 4000 px photos), then scale to a fixed width."""
    image = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_4)
    if image is None:
        raise ValueError(f"cannot read image {path}")
    scale = FEATURE_IMAGE_WIDTH_PIXELS / image.shape[1]
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def handcrafted_features(image: np.ndarray) -> np.ndarray:
    """Normalised HSV colour histograms and uniform LBP texture histograms."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    parts = []
    for channel, bins, upper in [
        (0, HUE_BINS, 180),
        (1, SATURATION_BINS, 256),
        (2, VALUE_BINS, 256),
    ]:
        histogram = cv2.calcHist([hsv], [channel], None, [bins], [0, upper]).ravel()
        parts.append(histogram / histogram.sum())
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    for points, radius in LOCAL_BINARY_PATTERNS:
        codes = local_binary_pattern(grey, points, radius, method="uniform")
        histogram, _ = np.histogram(codes, bins=points + 2, range=(0, points + 2))
        parts.append(histogram / histogram.sum())
    return np.concatenate(parts)


def load_features(image_paths: list[str], cache_path: Path) -> pd.DataFrame:
    """Features indexed by image path; computed once and kept in a parquet cache."""
    cache = pd.read_parquet(cache_path) if cache_path.exists() else pd.DataFrame()
    missing = [path for path in dict.fromkeys(image_paths) if path not in cache.index]
    if missing:
        computed = pd.DataFrame(
            [handcrafted_features(read_image_for_features(Path(path))) for path in missing],
            index=pd.Index(missing, name="image_path"),
        )
        computed.columns = [f"feature_{index}" for index in computed.columns]
        cache = pd.concat([cache, computed])
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache.to_parquet(cache_path)
    return cache.loc[image_paths]


def development_samples(samples: pd.DataFrame) -> pd.DataFrame:
    """Cross-validation and extra-training samples only: the test split is never read."""
    return samples[samples["split"].isin([SPLIT_CROSS_VALIDATION, SPLIT_EXTRA_TRAINING])]


def evaluation_images(samples: pd.DataFrame) -> pd.DataFrame:
    """A tree is judged from its photos; from its video frames only if it has no photo."""
    has_photo = samples.groupby("tree_id")["image_kind"].transform(
        lambda kinds: (kinds == "photo").any()
    )
    return samples[(samples["image_kind"] == "photo") | ~has_photo]


def one_row_per_tree(samples: pd.DataFrame) -> pd.DataFrame:
    return samples.drop_duplicates("tree_id").set_index("tree_id").sort_index()


def city_genus_prior(register: pd.DataFrame, classes: list[str]) -> np.ndarray:
    """Share of each class among all register trees (genera outside the classes are Other)."""
    genus_class = register["genus"].where(register["genus"].isin(classes), OTHER_CLASS)
    shares = genus_class.value_counts(normalize=True).reindex(classes, fill_value=0.0)
    return shares.to_numpy()


def forest_probabilities(
    training: pd.DataFrame, validation: pd.DataFrame, features: pd.DataFrame, classes: list[str]
) -> np.ndarray:
    """Per-image class probabilities, with columns in class order (absent classes get 0)."""
    forest = RandomForestClassifier(
        n_estimators=FOREST_TREES, class_weight="balanced", random_state=FOREST_SEED, n_jobs=-1
    )
    forest.fit(features.loc[training["image_path"]].to_numpy(), training["genus_class"])
    probabilities = forest.predict_proba(features.loc[validation["image_path"]].to_numpy())
    columns = pd.DataFrame(probabilities, columns=forest.classes_)
    return columns.reindex(columns=classes, fill_value=0.0).to_numpy()


def genus_metric_rows(
    baseline: str, fold, true_classes: np.ndarray, probabilities: np.ndarray, classes: list[str]
) -> list[dict]:
    predicted = np.array(classes)[probabilities.argmax(axis=1)]
    values = {
        "macro_f1": evaluation.macro_f1(true_classes, predicted, classes),
        "accuracy": evaluation.accuracy(true_classes, predicted),
        "top3_accuracy": evaluation.top_k_accuracy(true_classes, probabilities, classes),
    }
    rows = [
        {
            "baseline": baseline,
            "task": "genus",
            "fold": str(fold),
            "metric": name,
            "value": value,
            "trees": len(true_classes),
        }
        for name, value in values.items()
    ]
    if fold in INTERVAL_FOLDS:
        interval_metrics: dict[str, Callable] = {
            "macro_f1": lambda true, probs: evaluation.macro_f1(
                true, np.array(classes)[probs.argmax(axis=1)], classes
            ),
            "accuracy": lambda true, probs: evaluation.accuracy(
                true, np.array(classes)[probs.argmax(axis=1)]
            ),
            "top3_accuracy": lambda true, probs: evaluation.top_k_accuracy(true, probs, classes),
        }
        for row in rows:
            row["ci_low"], row["ci_high"] = evaluation.bootstrap_interval(
                interval_metrics[row["metric"]], true_classes, probabilities
            )
    return rows


def genus_baselines(
    samples: pd.DataFrame,
    register: pd.DataFrame,
    classes: list[str],
    features: pd.DataFrame | None,
) -> list[dict]:
    """Genus metrics per fold and pooled over all validation trees, per baseline."""
    images = evaluation_images(development_samples(samples))
    register_images = images[images["label_source"] == LABEL_SOURCE_REGISTER]
    prior = city_genus_prior(register, classes)
    pooled: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    rows: list[dict] = []
    folds = sorted(set(register_images["fold"]) - {NO_FOLD})
    for fold in folds:
        validation = register_images[register_images["fold"] == fold]
        training_register = register_images[register_images["fold"] != fold]
        training_with_owner = pd.concat(
            [training_register, images[images["label_source"] != LABEL_SOURCE_REGISTER]]
        )
        validation_trees = one_row_per_tree(validation)
        true_classes = validation_trees["genus_class"].to_numpy()

        majority = one_row_per_tree(training_register)["genus_class"].value_counts().idxmax()
        predictions = {
            B0_MAJORITY: np.tile(np.array(classes) == majority, (len(true_classes), 1)).astype(
                float
            ),
            B1_GENUS_PRIOR: np.tile(prior, (len(true_classes), 1)),
        }
        if features is not None:
            for name, training in [
                (B2_FOREST, training_register),
                (B2_FOREST_WITH_OWNER, training_with_owner),
            ]:
                image_probabilities = forest_probabilities(training, validation, features, classes)
                tree_ids, tree_probabilities = evaluation.aggregate_per_tree(
                    validation["tree_id"], image_probabilities
                )
                if list(tree_ids) != list(validation_trees.index):
                    raise AssertionError("per-tree predictions are out of order")
                predictions[name] = tree_probabilities
        for name, probabilities in predictions.items():
            rows += genus_metric_rows(name, fold, true_classes, probabilities, classes)
            pooled.setdefault(name, []).append((true_classes, probabilities))
    for name, parts in pooled.items():
        true_classes = np.concatenate([true for true, _ in parts])
        probabilities = np.concatenate([probs for _, probs in parts])
        rows += genus_metric_rows(name, POOLED, true_classes, probabilities, classes)
    return rows


def size_metric_rows(
    baseline: str, task: str, fold, true_values: np.ndarray, predicted: np.ndarray
) -> list[dict]:
    if task == "trunk_circumference_cm":
        metrics = {"mae_cm": evaluation.mean_absolute_error}
    else:
        metrics = {
            "accuracy": evaluation.accuracy,
            "within_one_accuracy": evaluation.within_one_accuracy,
        }
    rows = []
    for name, metric in metrics.items():
        row = {
            "baseline": baseline,
            "task": task,
            "fold": str(fold),
            "metric": name,
            "value": metric(true_values, predicted),
            "trees": len(true_values),
        }
        if fold in INTERVAL_FOLDS and len(true_values) > 1:
            row["ci_low"], row["ci_high"] = evaluation.bootstrap_interval(
                metric, true_values, predicted
            )
        rows.append(row)
    return rows


def size_baselines(samples: pd.DataFrame, register: pd.DataFrame) -> list[dict]:
    """Circumference MAE and height-class accuracy from city-wide and per-genus statistics."""
    trees = one_row_per_tree(development_samples(samples))
    trees = trees[(trees["label_source"] == LABEL_SOURCE_REGISTER) & (trees["fold"] != NO_FOLD)]
    rows: list[dict] = []
    statistics = {
        "trunk_circumference_cm": lambda values: values.median(),
        "height_class": lambda values: values.mode().iloc[0],
    }
    for task, statistic in statistics.items():
        known = register.dropna(subset=[task])
        city_value = statistic(known[task])
        genus_value = known.groupby("genus")[task].agg(statistic)
        labelled = trees.dropna(subset=[task])
        pooled: dict[str, list] = {B0_CITY: [], B1_ORACLE_GENUS: []}
        for fold in sorted(set(labelled["fold"])):
            in_fold = labelled[labelled["fold"] == fold]
            true_values = in_fold[task].to_numpy(dtype=float)
            predictions = {
                B0_CITY: np.full(len(in_fold), float(city_value)),
                B1_ORACLE_GENUS: in_fold["genus"]
                .map(genus_value)
                .fillna(city_value)
                .to_numpy(dtype=float),
            }
            for name, predicted in predictions.items():
                rows += size_metric_rows(name, task, fold, true_values, predicted)
                pooled[name].append((true_values, predicted))
        for name, parts in pooled.items():
            if parts:
                rows += size_metric_rows(
                    name,
                    task,
                    POOLED,
                    np.concatenate([true for true, _ in parts]),
                    np.concatenate([predicted for _, predicted in parts]),
                )
    return rows


def run_baselines(
    samples: pd.DataFrame,
    register: pd.DataFrame,
    classes: list[str],
    features: pd.DataFrame | None,
) -> pd.DataFrame:
    """All baselines; one row per baseline, task, fold (or pooled) and metric."""
    rows = genus_baselines(samples, register, classes, features) + size_baselines(samples, register)
    return pd.DataFrame(rows).reindex(columns=METRIC_COLUMNS)

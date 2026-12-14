"""Per-tree evaluation: aggregate image predictions per tree, metrics, bootstrap intervals."""

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 0
CONFIDENCE_LEVEL = 0.95
TOP_K = 3


def aggregate_per_tree(
    tree_ids: pd.Series, probabilities: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Mean class probabilities over each tree's images; returns (tree_ids, probabilities)."""
    frame = pd.DataFrame(probabilities)
    frame["tree_id"] = tree_ids.to_numpy()
    means = frame.groupby("tree_id", sort=True).mean()
    return means.index.to_numpy(), means.to_numpy()


def tree_truth_and_probabilities(
    tree_ids: pd.Series, labels: np.ndarray, probabilities: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(tree_ids, true label, mean probabilities) per tree, in sorted tree order."""
    ids, tree_probabilities = aggregate_per_tree(tree_ids, probabilities)
    truth = pd.Series(np.asarray(labels), index=tree_ids.to_numpy()).groupby(level=0).first()
    return ids, truth.loc[ids].to_numpy(), tree_probabilities


def macro_f1(true_classes: np.ndarray, predicted_classes: np.ndarray, classes: list) -> float:
    """Macro-F1 over the classes that occur in the truth or the prediction.

    A true class that is never predicted counts as 0; a class absent from both (possible in
    a small validation fold) is left out instead of counting as 0.
    """
    present = set(true_classes) | set(predicted_classes)
    labels = [name for name in classes if name in present]
    return float(
        f1_score(true_classes, predicted_classes, labels=labels, average="macro", zero_division=0)
    )


def accuracy(true_values: np.ndarray, predicted_values: np.ndarray) -> float:
    return float(accuracy_score(true_values, predicted_values))


def top_k_accuracy(
    true_classes: np.ndarray, probabilities: np.ndarray, classes: list, k: int = TOP_K
) -> float:
    """Share of trees whose true class is among the k most probable classes."""
    class_index = {name: index for index, name in enumerate(classes)}
    true_index = np.array([class_index[name] for name in true_classes])
    # Stable sort on the negated probabilities: ties are broken by class order, so a
    # uniform prediction is not counted as correct for every class.
    top_k = np.argsort(-probabilities, axis=1, kind="stable")[:, :k]
    return float(np.mean([true in row for true, row in zip(true_index, top_k, strict=True)]))


def mean_absolute_error(true_values: np.ndarray, predicted_values: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(true_values) - np.asarray(predicted_values))))


def within_one_accuracy(true_classes: np.ndarray, predicted_classes: np.ndarray) -> float:
    """Share of ordinal class predictions at most one class away (height classes)."""
    difference = np.abs(np.asarray(true_classes) - np.asarray(predicted_classes))
    return float(np.mean(difference <= 1))


def bootstrap_interval(
    metric: Callable[..., float],
    *arrays: np.ndarray,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float]:
    """Percentile interval of metric(*arrays) over trees drawn with replacement."""
    arrays = tuple(np.asarray(array) for array in arrays)
    count = len(arrays[0])
    generator = np.random.default_rng(seed)
    values = []
    for _ in range(resamples):
        rows = generator.integers(0, count, count)
        values.append(metric(*(array[rows] for array in arrays)))
    tail = (1 - CONFIDENCE_LEVEL) / 2 * 100
    low, high = np.percentile(values, [tail, 100 - tail])
    return float(low), float(high)

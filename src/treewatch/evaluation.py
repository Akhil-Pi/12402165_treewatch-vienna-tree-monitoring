"""Per-tree evaluation: aggregate image predictions per tree, metrics, bootstrap intervals."""

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 0
CONFIDENCE_LEVEL = 0.95
TOP_K = 3
PLACE_BOOTSTRAP_RESAMPLES = 2000
# One confidently wrong tree may cost at most this much; log(0) would hide everything else.
SMALLEST_PROBABILITY = 1e-6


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
    return _percentile_interval(values)


def class_balanced_log_loss(
    true_classes: np.ndarray, probabilities: np.ndarray, classes: list
) -> float:
    """Mean negative log probability of the true class, averaged per class and then over classes."""
    class_index = {name: index for index, name in enumerate(classes)}
    rows = np.arange(len(true_classes))
    of_true_class = probabilities[rows, [class_index[name] for name in true_classes]]
    losses = -np.log(np.clip(of_true_class, SMALLEST_PROBABILITY, 1))
    return float(pd.Series(losses).groupby(np.asarray(true_classes)).mean().mean())


def probability_matrix(predictions: pd.DataFrame, classes: list) -> np.ndarray:
    """The p_<class> columns of a predictions table, in class order."""
    return predictions[[f"p_{name}" for name in classes]].to_numpy(dtype=float)


def _confusion_counts(predictions: pd.DataFrame, classes: list, places: np.ndarray) -> np.ndarray:
    """Tree counts by [repeat, place, true class, predicted class]."""
    repeats, repeat_index = np.unique(predictions["repeat"], return_inverse=True)
    place_index = np.searchsorted(places, predictions["place"])
    class_index = {name: index for index, name in enumerate(classes)}
    true_index = predictions["true_class"].map(class_index).to_numpy()
    predicted_index = probability_matrix(predictions, classes).argmax(axis=1)
    counts = np.zeros((len(repeats), len(places), len(classes), len(classes)))
    np.add.at(counts, (repeat_index, place_index, true_index, predicted_index), 1)
    return counts


def _macro_f1_from_counts(counts: np.ndarray) -> np.ndarray:
    """macro_f1 from confusion counts [..., true, predicted], with the same class rule."""
    correct = np.diagonal(counts, axis1=-2, axis2=-1)
    named = counts.sum(axis=-1) + counts.sum(axis=-2)
    present = named > 0
    f1 = np.divide(2 * correct, named, out=np.zeros_like(named), where=present)
    return f1.sum(axis=-1) / present.sum(axis=-1)


def macro_f1_per_repeat(predictions: pd.DataFrame, classes: list) -> np.ndarray:
    """Macro-F1 over all trees together, once per repeat of a held-out predictions table."""
    counts = _confusion_counts(predictions, classes, np.unique(predictions["place"]))
    return _macro_f1_from_counts(counts.sum(axis=1))


def _place_draws(place_count: int, resamples: int, seed: int) -> np.ndarray:
    """How often each place is drawn, per resample (places drawn with replacement)."""
    generator = np.random.default_rng(seed)
    return generator.multinomial(place_count, [1 / place_count] * place_count, size=resamples)


def _resampled_macro_f1(counts: np.ndarray, draws: np.ndarray) -> np.ndarray:
    """Macro-F1 of every redraw of the places, averaged over the repeats."""
    redrawn = np.einsum("sp,rptq->srtq", draws, counts)
    return _macro_f1_from_counts(redrawn).mean(axis=1)


def _percentile_interval(values: np.ndarray) -> tuple[float, float]:
    tail = (1 - CONFIDENCE_LEVEL) / 2 * 100
    low, high = np.percentile(values, [tail, 100 - tail])
    return float(low), float(high)


def place_bootstrap_interval(
    predictions: pd.DataFrame,
    classes: list,
    resamples: int = PLACE_BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float]:
    """95% interval of macro-F1 over redrawn places: trees of one place are not independent."""
    places = np.unique(predictions["place"])
    counts = _confusion_counts(predictions, classes, places)
    return _percentile_interval(
        _resampled_macro_f1(counts, _place_draws(len(places), resamples, seed))
    )


def paired_place_bootstrap(
    predictions_a: pd.DataFrame,
    predictions_b: pd.DataFrame,
    classes: list,
    resamples: int = PLACE_BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float]:
    """Macro-F1 of a minus b on the same redraws of the places, and how often a is higher."""
    tree_places = [
        table.drop_duplicates("tree_id").set_index("tree_id")["place"].sort_index()
        for table in (predictions_a, predictions_b)
    ]
    if not tree_places[0].equals(tree_places[1]):
        raise ValueError("a paired comparison needs the same trees and places in both tables")
    places = np.unique(tree_places[0])
    draws = _place_draws(len(places), resamples, seed)
    counts_a, counts_b = (
        _confusion_counts(table, classes, places) for table in (predictions_a, predictions_b)
    )
    differences = _resampled_macro_f1(counts_a, draws) - _resampled_macro_f1(counts_b, draws)
    low, high = _percentile_interval(differences)
    return {
        "difference": float(
            macro_f1_per_repeat(predictions_a, classes).mean()
            - macro_f1_per_repeat(predictions_b, classes).mean()
        ),
        "ci_low": low,
        "ci_high": high,
        "win_share": float((differences > 0).mean()),
    }

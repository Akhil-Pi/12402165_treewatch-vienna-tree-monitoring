import numpy as np
import pandas as pd
import pytest

from treewatch.evaluation import (
    aggregate_per_tree,
    bootstrap_interval,
    macro_f1,
    mean_absolute_error,
    top_k_accuracy,
    within_one_accuracy,
)

CLASSES = ["Acer", "Tilia", "Other"]


def test_tree_probabilities_are_the_mean_over_its_images():
    tree_ids, probabilities = aggregate_per_tree(
        pd.Series(["t2", "t1", "t2"]),
        np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
    )
    assert list(tree_ids) == ["t1", "t2"]
    np.testing.assert_allclose(probabilities, [[0, 1, 0], [0.5, 0, 0.5]])


def test_macro_f1_counts_a_missed_class_as_zero_and_skips_absent_classes():
    # Acer: precision 2/3, recall 1 -> F1 0.8; Tilia never predicted: 0; Other absent: skipped.
    true = np.array(["Acer", "Acer", "Tilia"])
    predicted = np.array(["Acer", "Acer", "Acer"])
    assert macro_f1(true, predicted, CLASSES) == pytest.approx(0.4)


def test_top_k_accuracy_and_ties_do_not_count_for_every_class():
    true = np.array(["Other", "Tilia"])
    probabilities = np.array([[0.5, 0.3, 0.2], [1 / 3, 1 / 3, 1 / 3]])
    assert top_k_accuracy(true, probabilities, CLASSES, k=2) == 0.5
    assert top_k_accuracy(true, probabilities, CLASSES, k=3) == 1.0


def test_size_metrics():
    assert mean_absolute_error(np.array([100, 200]), np.array([110, 170])) == 20
    assert within_one_accuracy(np.array([1, 3, 5]), np.array([2, 3, 2])) == pytest.approx(2 / 3)


def test_bootstrap_interval_contains_the_estimate_and_is_reproducible():
    true = np.array([1, 2, 3, 4, 5, 6, 7, 8])
    predicted = np.array([1, 2, 4, 4, 6, 6, 7, 9])
    estimate = mean_absolute_error(true, predicted)
    low, high = bootstrap_interval(mean_absolute_error, true, predicted, resamples=200)
    assert low <= estimate <= high
    assert (low, high) == bootstrap_interval(mean_absolute_error, true, predicted, resamples=200)

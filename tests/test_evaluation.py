import numpy as np
import pandas as pd
import pytest

from treewatch.evaluation import (
    aggregate_per_tree,
    bootstrap_interval,
    class_balanced_log_loss,
    macro_f1,
    macro_f1_per_repeat,
    mean_absolute_error,
    paired_place_bootstrap,
    place_bootstrap_interval,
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


def test_class_balanced_log_loss_gives_every_class_the_same_say():
    true = np.array(["Acer", "Acer", "Acer", "Tilia"])
    probabilities = np.array([[1.0, 0, 0], [1.0, 0, 0], [1.0, 0, 0], [0.5, 0.5, 0]])
    # Acer costs 0, Tilia costs ln 2; a mean over trees would give ln 2 / 4.
    assert class_balanced_log_loss(true, probabilities, CLASSES) == pytest.approx(np.log(2) / 2)


def test_log_loss_of_an_excluded_true_class_is_large_but_finite():
    loss = class_balanced_log_loss(np.array(["Acer"]), np.array([[0.0, 1.0, 0.0]]), CLASSES)
    assert loss == pytest.approx(-np.log(1e-6))


def make_predictions(true_classes, predicted_classes, places, repeat=0) -> pd.DataFrame:
    one_hot = np.array([[float(name == guess) for name in CLASSES] for guess in predicted_classes])
    table = pd.DataFrame(one_hot, columns=[f"p_{name}" for name in CLASSES])
    table.insert(0, "true_class", true_classes)
    table.insert(0, "place", places)
    table.insert(0, "tree_id", [f"t{number}" for number in range(len(table))])
    table.insert(0, "repeat", repeat)
    return table


TRUE_CLASSES = ["Acer", "Tilia", "Other"] * 6
TREE_PLACES = [number // 3 for number in range(18)]


def test_identical_recipes_have_zero_difference():
    predictions = make_predictions(TRUE_CLASSES, ["Acer"] * 9 + TRUE_CLASSES[9:], TREE_PLACES)
    result = paired_place_bootstrap(predictions, predictions, CLASSES)
    assert result == {"difference": 0.0, "ci_low": 0.0, "ci_high": 0.0, "win_share": 0.0}


def test_clearly_better_recipe_wins_almost_every_redraw():
    good = make_predictions(TRUE_CLASSES, TRUE_CLASSES, TREE_PLACES)
    poor = make_predictions(TRUE_CLASSES, ["Acer"] * 18, TREE_PLACES)
    result = paired_place_bootstrap(good, poor, CLASSES)
    # Always Acer: F1 0.5 for Acer, 0 for the two classes it never names.
    assert result["difference"] == pytest.approx(1 - 0.5 / 3)
    assert result["win_share"] > 0.95
    assert result["ci_low"] > 0


def test_paired_bootstrap_refuses_different_trees():
    first = make_predictions(TRUE_CLASSES, TRUE_CLASSES, TREE_PLACES)
    with pytest.raises(ValueError, match="same trees"):
        paired_place_bootstrap(first, first.iloc[1:], CLASSES)


def test_repeated_macro_f1_is_the_mean_over_the_repeats():
    right = make_predictions(TRUE_CLASSES, TRUE_CLASSES, TREE_PLACES, repeat=0)
    always_acer = make_predictions(TRUE_CLASSES, ["Acer"] * 18, TREE_PLACES, repeat=1)
    both = pd.concat([right, always_acer])
    assert macro_f1_per_repeat(both, CLASSES) == pytest.approx([1.0, 0.5 / 3])


def test_place_interval_draws_whole_places():
    """One place is all wrong, five are all right: a redraw never splits a place."""
    guesses = ["Tilia", "Other", "Acer"] + TRUE_CLASSES[3:]
    predictions = make_predictions(TRUE_CLASSES, guesses, TREE_PLACES)
    low, high = place_bootstrap_interval(predictions, CLASSES)
    assert low < macro_f1_per_repeat(predictions, CLASSES)[0] < high == pytest.approx(1.0)

import numpy as np
import pandas as pd
import pytest

from treewatch.dataset import SAMPLE_COLUMNS
from treewatch.fair_scores import (
    SCHEME_PLACE,
    SCHEME_TREE,
    Recipe,
    apply_switch_rule,
    choose_regularisation,
    class_average_predictor,
    held_out_predictions,
    logistic_predictor,
    majority_predictor,
    nearest_tree_predictor,
    shuffled_tree_labels,
    tree_balanced_weights,
    with_video_vectors,
)

CLASSES = ["Acer", "Platanus", "Other"]
GENUS_OF_CLASS = {"Acer": "Acer", "Platanus": "Platanus", "Other": "Tilia"}
PHOTOS_ONLY = Recipe("P1", "dinov2_small")
# As many as folds, so that every class has a tree for each fold.
PLACE_COUNT = 5


def image_rows(tree_id, genus, split="cv", photos=2, frames=0, baum_id=1) -> list[dict]:
    genus_class = genus if genus in CLASSES else "Other"
    rows = [("photo", f"{tree_id}_p{number}", None) for number in range(photos)]
    rows += [("frame", f"{tree_id}_video", number) for number in range(frames)]
    return [
        {
            "sample_id": f"{media_id}_{frame}",
            "image_kind": kind,
            "media_id": media_id,
            "frame_index": frame,
            "image_path": f"{media_id}_{frame}.jpg",
            "tree_id": tree_id,
            "label_source": "owner" if split == "extra" else "register",
            "genus": genus,
            "genus_class": genus_class,
            "split": split,
            "fold": -1,
        }
        for kind, media_id, frame in rows
    ]


@pytest.fixture
def samples() -> pd.DataFrame:
    """Five places with one tree per class, a hand-identified tree each, and a test tree."""
    rows = []
    for place in range(PLACE_COUNT):
        for genus in GENUS_OF_CLASS.values():
            rows += image_rows(f"{genus}_{place}", genus, frames=3)
        rows += image_rows(f"hand_{place}", "Acer", split="extra")
    rows += image_rows("test_tree", "Acer", split="test")
    return pd.DataFrame(rows).reindex(columns=SAMPLE_COLUMNS)


@pytest.fixture
def places(samples) -> pd.Series:
    trees = samples["tree_id"].unique()
    return pd.Series(
        [0 if tree == "test_tree" else int(tree[-1]) for tree in trees], index=trees, name="place"
    )


@pytest.fixture
def embeddings(samples) -> pd.DataFrame:
    """Three dimensions separate the genera; the test tree has an impossible vector."""
    generator = np.random.default_rng(0)
    axis = {genus: index for index, genus in enumerate(GENUS_OF_CLASS.values())}
    vectors = generator.normal(0, 0.2, (len(samples), 3))
    for row, genus in enumerate(samples["genus"]):
        vectors[row, axis[genus]] += 2.0
    vectors[(samples["tree_id"] == "test_tree").to_numpy()] = np.nan
    return pd.DataFrame(vectors, index=pd.Index(samples["image_path"], name="image_path"))


class RecordingPredictor:
    """Uniform probabilities, and a record of which trees were training and validation."""

    def __init__(self):
        self.calls = []

    def __call__(self, training, validation):
        self.calls.append((training, validation))
        return np.full((len(validation), len(CLASSES)), 1 / len(CLASSES))


def test_held_out_place_never_appears_in_training(samples, places):
    predictor = RecordingPredictor()
    held_out_predictions(samples, places, SCHEME_PLACE, predictor)
    assert len(predictor.calls) == PLACE_COUNT
    for training, validation in predictor.calls:
        held_out_place = set(places[validation["tree_id"]])
        assert len(held_out_place) == 1
        assert held_out_place.isdisjoint(places[training["tree_id"]])
        # Hand-identified trees of the held-out place are gone too, the others stay.
        assert training["tree_id"].str.startswith("hand_").any()


def test_split_by_tree_keeps_every_other_tree_and_all_hand_identified_trees(samples, places):
    predictor = RecordingPredictor()
    held_out_predictions(samples, places, SCHEME_TREE, predictor, repeats=range(2))
    assert len(predictor.calls) == 2 * 5
    for training, validation in predictor.calls:
        assert set(training["tree_id"]).isdisjoint(validation["tree_id"])
        assert {f"hand_{place}" for place in range(PLACE_COUNT)} <= set(training["tree_id"])


@pytest.mark.parametrize(("scheme", "repeats"), [(SCHEME_PLACE, 1), (SCHEME_TREE, 3)])
def test_every_register_tree_is_predicted_once_per_repeat(samples, places, scheme, repeats):
    predictions = held_out_predictions(
        samples, places, scheme, RecordingPredictor(), repeats=range(repeats)
    )
    register_trees = {
        f"{genus}_{place}" for genus in GENUS_OF_CLASS.values() for place in range(PLACE_COUNT)
    }
    assert predictions["repeat"].nunique() == repeats
    for _, repeat in predictions.groupby("repeat"):
        assert sorted(repeat["tree_id"]) == sorted(register_trees)
    assert list(predictions.columns) == [
        "repeat", "tree_id", "place", "true_class", "p_Acer", "p_Platanus", "p_Other",
    ]  # fmt: skip


@pytest.mark.parametrize("scheme", [SCHEME_PLACE, SCHEME_TREE])
def test_test_trees_never_reach_training_or_scoring(samples, places, scheme):
    predictor = RecordingPredictor()
    predictions = held_out_predictions(samples, places, scheme, predictor)
    seen = {tree for call in predictor.calls for table in call for tree in table["tree_id"]}
    assert "test_tree" not in seen
    assert "test_tree" not in set(predictions["tree_id"])


def test_models_never_receive_the_label_of_a_held_out_tree(samples, places):
    predictor = RecordingPredictor()
    held_out_predictions(samples, places, SCHEME_PLACE, predictor)
    for _, validation in predictor.calls:
        assert not any("genus" in column or column == "species" for column in validation.columns)


def test_photos_of_one_tree_share_one_trees_weight():
    images = pd.DataFrame(
        {
            "tree_id": ["a1", "a1", "a1", "a1", "a2", "b1"],
            "genus_class": ["Acer"] * 5 + ["Other"],
        }
    )
    weights = tree_balanced_weights(images)
    per_tree = weights.groupby(images["tree_id"]).sum()
    assert per_tree["a1"] == pytest.approx(per_tree["a2"])
    # The two classes weigh the same, and three trees weigh 3 in total.
    assert per_tree["a1"] + per_tree["a2"] == pytest.approx(per_tree["b1"])
    assert weights.sum() == pytest.approx(3)


def test_logistic_regression_recognises_trees_in_a_new_place(samples, places, embeddings):
    predict = logistic_predictor(PHOTOS_ONLY, embeddings, CLASSES, SCHEME_PLACE)
    predictions = held_out_predictions(samples, places, SCHEME_PLACE, predict)
    guesses = predictions[["p_Acer", "p_Platanus", "p_Other"]].to_numpy().argmax(axis=1)
    assert list(np.array(CLASSES)[guesses]) == list(predictions["true_class"])


def test_regularisation_is_chosen_without_the_held_out_trees(samples, places, embeddings):
    """Scrambling the labels and the features of place 0 changes nothing for place 0."""
    scrambled = samples.copy()
    in_place = scrambled["tree_id"].map(places) == 0
    scrambled.loc[in_place, ["genus", "genus_class"]] = ["Platanus", "Platanus"]
    predict = logistic_predictor(PHOTOS_ONLY, embeddings, CLASSES, SCHEME_PLACE)
    original = held_out_predictions(samples, places, SCHEME_PLACE, predict)
    changed = held_out_predictions(scrambled, places, SCHEME_PLACE, predict)
    probability_columns = ["p_Acer", "p_Platanus", "p_Other"]
    pd.testing.assert_frame_equal(
        original.loc[original["place"] == 0, probability_columns],
        changed.loc[changed["place"] == 0, probability_columns],
    )


def test_regularisation_follows_the_training_trees(samples, places, embeddings):
    """Clean features deserve a weak penalty; pure noise deserves the strongest one."""
    training = samples[samples["split"] != "test"].assign(
        place=lambda table: table["tree_id"].map(places)
    )
    noise = pd.DataFrame(
        np.random.default_rng(1).normal(size=(len(embeddings), 40)), index=embeddings.index
    )
    clean_choice = choose_regularisation(PHOTOS_ONLY, embeddings, CLASSES, SCHEME_PLACE, training)
    noise_choice = choose_regularisation(PHOTOS_ONLY, noise, CLASSES, SCHEME_PLACE, training)
    assert clean_choice > noise_choice


def test_real_genera_probabilities_add_up_to_the_six_classes(samples, places, embeddings):
    other = samples["genus_class"] == "Other"
    samples.loc[other & samples["tree_id"].str.endswith(("0", "1")), "genus"] = "Quercus"
    recipe = Recipe("P3", "dinov2_small", real_genera=True)
    predict = logistic_predictor(recipe, embeddings, CLASSES, SCHEME_PLACE)
    predictions = held_out_predictions(samples, places, SCHEME_PLACE, predict)
    probabilities = predictions[["p_Acer", "p_Platanus", "p_Other"]]
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    is_other = predictions["true_class"] == "Other"
    assert (probabilities.loc[is_other, "p_Other"] > 0.5).all()


def test_one_averaged_vector_per_video():
    images = pd.DataFrame(
        image_rows("t1", "Acer", photos=1, frames=3) + image_rows("t2", "Acer", photos=1)
    )
    embeddings = pd.DataFrame(
        {"x": [9.0, 1.0, 2.0, 6.0, 5.0]}, index=pd.Index(images["image_path"], name="image_path")
    )
    rows, vectors = with_video_vectors(images, embeddings)
    assert list(rows["tree_id"]) == ["t1", "t2", "t1"]
    assert vectors[:, 0].tolist() == [9.0, 5.0, 3.0]


def test_class_missing_from_training_gets_probability_zero(samples, places, embeddings):
    """Platanus stands in place 0 only, so nothing can learn it while place 0 is held out."""
    only_in_place_0 = samples[
        (samples["genus"] != "Platanus") | (samples["tree_id"].str[-1] == "0")
    ]
    predict = logistic_predictor(PHOTOS_ONLY, embeddings, CLASSES, SCHEME_PLACE)
    predictions = held_out_predictions(only_in_place_0, places, SCHEME_PLACE, predict)
    held_out = predictions[predictions["place"] == 0]
    assert (held_out["p_Platanus"] == 0).all()
    np.testing.assert_allclose(held_out[["p_Acer", "p_Other"]].sum(axis=1), 1)


def test_nearest_tree_guess_copies_the_closest_training_tree():
    training = pd.DataFrame(
        image_rows("near", "Platanus", split="extra") + image_rows("far", "Acer")
    )
    validation = pd.DataFrame(image_rows("unknown", "Tilia", photos=2))
    positions = pd.DataFrame(
        {"latitude": [48.2001, 48.21, 48.2], "longitude": [16.37] * 3},
        index=["near", "far", "unknown"],
    )
    probabilities = nearest_tree_predictor(positions, CLASSES)(training, validation)
    assert probabilities.tolist() == [[0, 1, 0], [0, 1, 0]]


def test_nearest_tree_guess_without_gps_falls_back_to_the_most_common_class():
    training = pd.DataFrame(
        image_rows("a", "Platanus") + image_rows("b", "Acer") + image_rows("c", "Acer")
    )
    positions = pd.DataFrame(
        {"latitude": [48.2, 48.2, 48.2, np.nan], "longitude": [16.37, 16.37, 16.37, np.nan]},
        index=["a", "b", "c", "unknown"],
    )
    validation = pd.DataFrame(image_rows("unknown", "Tilia", photos=1))
    assert nearest_tree_predictor(positions, CLASSES)(training, validation).tolist() == [[1, 0, 0]]


def test_majority_guess_counts_register_trees_not_images_or_hand_identified_trees():
    training = pd.DataFrame(
        image_rows("a1", "Acer", photos=9)
        + image_rows("p1", "Platanus")
        + image_rows("p2", "Platanus")
        + [row for name in "xyz" for row in image_rows(name, "Acer", split="extra")]
    )
    validation = pd.DataFrame(image_rows("unknown", "Tilia", photos=1))
    assert majority_predictor(CLASSES)(training, validation).tolist() == [[0, 1, 0]]


def test_class_average_recognises_trees_in_a_new_place(samples, places, embeddings):
    predictions = held_out_predictions(
        samples, places, SCHEME_PLACE, class_average_predictor(embeddings, CLASSES)
    )
    guesses = predictions[["p_Acer", "p_Platanus", "p_Other"]].to_numpy().argmax(axis=1)
    assert list(np.array(CLASSES)[guesses]) == list(predictions["true_class"])


def test_shuffled_labels_move_between_trees_and_keep_the_counts(samples):
    shuffled = shuffled_tree_labels(samples, seed=0)
    development = samples["split"] != "test"
    labels = ["genus", "genus_class"]
    assert (shuffled.loc[development].groupby("tree_id")["genus"].nunique() == 1).all()
    before = samples[development].drop_duplicates("tree_id")[labels].value_counts()
    after = shuffled[development].drop_duplicates("tree_id")[labels].value_counts()
    assert before.sort_index().equals(after.sort_index())
    assert (samples.loc[development, "genus"] != shuffled.loc[development, "genus"]).any()
    assert samples.loc[~development].equals(shuffled.loc[~development])


def recipe_predictions(wrong_trees: set[int]) -> pd.DataFrame:
    """30 trees in 10 places; the trees in wrong_trees get the class after the true one."""
    true_index = np.arange(30) % 3
    guess = [(index + (tree in wrong_trees)) % 3 for tree, index in enumerate(true_index)]
    table = pd.DataFrame(np.eye(3)[guess], columns=[f"p_{name}" for name in CLASSES])
    table.insert(0, "true_class", np.array(CLASSES)[true_index])
    table.insert(0, "place", np.arange(30) // 3)
    table.insert(0, "tree_id", [f"t{tree:02}" for tree in range(30)])
    table.insert(0, "repeat", 0)
    return table


@pytest.mark.parametrize(
    ("candidate_mistakes", "chosen"),
    [
        (set(), "P2"),  # right in all ten places, against three wrong places
        ({0, 3, 6}, "P1"),  # the same predictions
        ({0, 3, 6, 9}, "P1"),  # one more mistake
        ({12, 15}, "P1"),  # one mistake fewer, but in other places: wins too rarely
    ],
)
def test_recipe_changes_only_for_a_higher_score_that_wins_often(candidate_mistakes, chosen):
    tables = {"P1": recipe_predictions({0, 3, 6}), "P2": recipe_predictions(candidate_mistakes)}
    name, comparisons = apply_switch_rule(tables, CLASSES)
    assert name == chosen
    assert comparisons["P2"]["against"] == "P1"


def test_third_recipe_is_compared_with_the_one_that_won_so_far():
    tables = {
        "P1": recipe_predictions({0, 3, 6, 9, 12}),
        "P2": recipe_predictions(set()),
        "P3": recipe_predictions({0}),
    }
    name, comparisons = apply_switch_rule(tables, CLASSES)
    assert name == "P2"
    assert comparisons["P3"]["against"] == "P2"

"""Fair practice scores: nothing about a held-out tree is used, and no epoch is picked on it.

Main score: leave one place out (treewatch.places). Second score: 5 folds by tree, repeated
with different shuffles. Every model is a function `predict(training, validation)` that
returns class probabilities per validation image, so all of them are scored the same way.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestCentroid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from treewatch import evaluation
from treewatch.baselines import (
    development_samples,
    evaluation_images,
    forest_probabilities,
    one_row_per_tree,
)
from treewatch.dataset import OTHER_CLASS, classes_from_samples
from treewatch.geo import distance_metres
from treewatch.splits import FOLD_COUNT, FOLD_SEED, SPLIT_CROSS_VALIDATION, tree_folds

SCHEME_PLACE = "place"
SCHEME_TREE = "tree"

# Inverse strength of the penalty, from strong to weak; ties keep the stronger penalty.
REGULARISATION_STRENGTHS = (0.0001, 0.001, 0.01, 0.1, 1.0)
INNER_TREE_FOLDS = 4
MAXIMUM_ITERATIONS = 5000

# A later recipe replaces an earlier one only if its score is higher and it also wins in at
# least this share of the redraws of the places. Fixed before any score was seen.
REQUIRED_WIN_SHARE = 0.8

# What a model may see of a held-out image: never its genus.
VALIDATION_COLUMNS = ["sample_id", "image_kind", "media_id", "image_path", "tree_id", "place"]

Predictor = Callable[[pd.DataFrame, pd.DataFrame], np.ndarray]


@dataclass(frozen=True)
class Recipe:
    """A frozen backbone with logistic regression, and what the regression is trained on."""

    name: str
    backbone: str
    video_vectors: bool = False
    real_genera: bool = False


def held_out_trees(trees: pd.DataFrame, scheme: str, seed: int, fold_count: int) -> list[set[str]]:
    """Groups of cross-validation trees that are held out together, one group per round."""
    if scheme == SCHEME_PLACE:
        groups = trees["place"]
    elif scheme == SCHEME_TREE:
        groups = tree_folds(trees.reset_index(), seed, fold_count)
    else:
        raise ValueError(f"unknown scheme '{scheme}'; use {SCHEME_PLACE} or {SCHEME_TREE}")
    return [set(groups.index[groups == group]) for group in sorted(groups.unique())]


def held_out_rounds(
    samples: pd.DataFrame, scheme: str, seed: int, fold_count: int
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """(training, validation) images per round, for samples that carry a place column.

    In the place scheme, hand-identified trees of the held-out place leave training too: they
    share its background and day, and would give the place away.
    """
    register = samples[samples["split"] == SPLIT_CROSS_VALIDATION]
    rounds = []
    for held_out in held_out_trees(one_row_per_tree(register), scheme, seed, fold_count):
        is_held_out = samples["tree_id"].isin(held_out)
        blocked = is_held_out
        if scheme == SCHEME_PLACE:
            blocked = samples["place"].isin(samples.loc[is_held_out, "place"])
        rounds.append((samples[~blocked], evaluation_images(samples[is_held_out])))
    return rounds


def held_out_predictions(
    samples: pd.DataFrame,
    places: pd.Series,
    scheme: str,
    predict: Predictor,
    repeats: Iterable[int] = (0,),
) -> pd.DataFrame:
    """Per-tree probabilities of every register tree, predicted while it was held out.

    In the tree scheme a repeat number is the seed of the shuffle. The place scheme has only one
    layout; repeating it makes sense for models with a random start.
    """
    development = development_samples(samples)
    development = development.assign(place=development["tree_id"].map(places))
    if development["place"].isna().any():
        raise ValueError("every development tree needs a place")
    classes = classes_from_samples(development)
    true_classes = one_row_per_tree(development)["genus_class"]
    tables = []
    for repeat in repeats:
        for training, validation in held_out_rounds(development, scheme, repeat, FOLD_COUNT):
            probabilities = predict(training, validation[VALIDATION_COLUMNS])
            tree_ids, tree_probabilities = evaluation.aggregate_per_tree(
                validation["tree_id"], probabilities
            )
            table = pd.DataFrame(tree_probabilities, columns=[f"p_{name}" for name in classes])
            table.insert(0, "true_class", true_classes[tree_ids].to_numpy())
            table.insert(0, "place", places[tree_ids].to_numpy())
            table.insert(0, "tree_id", tree_ids)
            table.insert(0, "repeat", repeat)
            tables.append(table)
    return pd.concat(tables, ignore_index=True)


def tree_balanced_weights(images: pd.DataFrame) -> pd.Series:
    """Image weights: trees count the same however many photos they have, classes in total too.

    The weights sum to the number of trees, so the penalty means the same for every recipe.
    """
    per_image = 1 / images.groupby("tree_id")["tree_id"].transform("size")
    trees_of_class = images.groupby("genus_class")["tree_id"].transform("nunique")
    trees_per_class = images["tree_id"].nunique() / images["genus_class"].nunique()
    return per_image * trees_per_class / trees_of_class


def with_video_vectors(
    images: pd.DataFrame, embeddings: pd.DataFrame
) -> tuple[pd.DataFrame, np.ndarray]:
    """Photos, then one averaged vector per video: 700 frames are near-copies of 100 videos."""
    photos = images[images["image_kind"] == "photo"]
    frames = images[images["image_kind"] == "frame"]
    if frames.empty:
        return photos, embeddings.loc[photos["image_path"]].to_numpy()
    videos = frames.drop_duplicates(["tree_id", "media_id"])
    means = (
        embeddings.loc[frames["image_path"]]
        .groupby([frames["tree_id"].to_numpy(), frames["media_id"].to_numpy()])
        .mean()
    )
    video_vectors = means.loc[list(zip(videos["tree_id"], videos["media_id"], strict=True))]
    vectors = np.concatenate([embeddings.loc[photos["image_path"]], video_vectors])
    return pd.concat([photos, videos]), vectors


def training_table(
    recipe: Recipe, images: pd.DataFrame, embeddings: pd.DataFrame
) -> tuple[pd.DataFrame, np.ndarray]:
    """The rows and vectors a recipe is fitted on."""
    if recipe.video_vectors:
        return with_video_vectors(images, embeddings)
    photos = evaluation_images(images)
    return photos, embeddings.loc[photos["image_path"]].to_numpy()


def fit_logistic(recipe: Recipe, strength: float, rows: pd.DataFrame, vectors: np.ndarray):
    """Standardised multinomial logistic regression, standardised on the training rows only."""
    model = make_pipeline(
        StandardScaler(), LogisticRegression(C=strength, max_iter=MAXIMUM_ITERATIONS)
    )
    labels = rows["genus"] if recipe.real_genera else rows["genus_class"]
    weights = tree_balanced_weights(rows).to_numpy()
    model.fit(vectors, labels.to_numpy(dtype=str), logisticregression__sample_weight=weights)
    return model


def class_probabilities(model, vectors: np.ndarray, classes: list[str]) -> np.ndarray:
    """Probabilities in class order; genera without a class of their own add up to Other."""
    probabilities = pd.DataFrame(model.predict_proba(vectors), columns=model.classes_)
    names = [name if name in classes else OTHER_CLASS for name in probabilities.columns]
    summed = probabilities.T.groupby(names).sum().T
    return summed.reindex(columns=classes, fill_value=0.0).to_numpy()


def choose_regularisation(
    recipe: Recipe,
    embeddings: pd.DataFrame,
    classes: list[str],
    scheme: str,
    training: pd.DataFrame,
) -> float:
    """The strength with the lowest class-balanced log loss on held-out training trees."""
    truth = one_row_per_tree(training)["genus_class"]
    per_strength: dict[float, list[tuple[np.ndarray, np.ndarray]]] = {
        strength: [] for strength in REGULARISATION_STRENGTHS
    }
    for inner_training, inner_validation in held_out_rounds(
        training, scheme, FOLD_SEED, INNER_TREE_FOLDS
    ):
        rows, vectors = training_table(recipe, inner_training, embeddings)
        validation_vectors = embeddings.loc[inner_validation["image_path"]].to_numpy()
        for strength, parts in per_strength.items():
            model = fit_logistic(recipe, strength, rows, vectors)
            parts.append(
                evaluation.aggregate_per_tree(
                    inner_validation["tree_id"],
                    class_probabilities(model, validation_vectors, classes),
                )
            )
    losses = {
        strength: evaluation.class_balanced_log_loss(
            truth[np.concatenate([tree_ids for tree_ids, _ in parts])].to_numpy(),
            np.concatenate([probabilities for _, probabilities in parts]),
            classes,
        )
        for strength, parts in per_strength.items()
    }
    return min(losses, key=losses.get)


def logistic_predictor(
    recipe: Recipe, embeddings: pd.DataFrame, classes: list[str], scheme: str
) -> Predictor:
    """Choose the strength inside the training trees, refit on all of them, then predict."""

    def predict(training: pd.DataFrame, validation: pd.DataFrame) -> np.ndarray:
        strength = choose_regularisation(recipe, embeddings, classes, scheme, training)
        model = fit_logistic(recipe, strength, *training_table(recipe, training, embeddings))
        vectors = embeddings.loc[validation["image_path"]].to_numpy()
        return class_probabilities(model, vectors, classes)

    return predict


def one_hot(chosen_classes: list[str], classes: list[str]) -> np.ndarray:
    return np.array([[float(name == chosen) for name in classes] for chosen in chosen_classes])


def most_common_class(training: pd.DataFrame) -> str:
    """The class with the most register trees."""
    register = training[training["split"] == SPLIT_CROSS_VALIDATION]
    return one_row_per_tree(register)["genus_class"].value_counts().idxmax()


def majority_predictor(classes: list[str]) -> Predictor:
    """B0: always the most common class."""

    def predict(training: pd.DataFrame, validation: pd.DataFrame) -> np.ndarray:
        return one_hot([most_common_class(training)] * len(validation), classes)

    return predict


def nearest_tree_predictor(positions: pd.DataFrame, classes: list[str]) -> Predictor:
    """G0: the class of the nearest training tree by GPS; the photo is never looked at."""

    def predict(training: pd.DataFrame, validation: pd.DataFrame) -> np.ndarray:
        known = one_row_per_tree(training)["genus_class"]
        known_positions = positions.loc[known.index]
        guesses = {}
        for tree_id in validation["tree_id"].unique():
            here = positions.loc[tree_id]
            distances = distance_metres(
                here["latitude"],
                here["longitude"],
                known_positions["latitude"],
                known_positions["longitude"],
            )
            if np.isnan(distances).all():
                guesses[tree_id] = most_common_class(training)
            else:
                guesses[tree_id] = known.iloc[int(np.nanargmin(distances))]
        return one_hot([guesses[tree_id] for tree_id in validation["tree_id"]], classes)

    return predict


def forest_predictor(features: pd.DataFrame, classes: list[str]) -> Predictor:
    """B2: the colour and texture forest, trained on photos with the hand-identified trees."""

    def predict(training: pd.DataFrame, validation: pd.DataFrame) -> np.ndarray:
        return forest_probabilities(evaluation_images(training), validation, features, classes)

    return predict


def class_average_predictor(embeddings: pd.DataFrame, classes: list[str]) -> Predictor:
    """C1: the class whose average tree is nearest. Nothing to tune, so a check on the head."""

    def predict(training: pd.DataFrame, validation: pd.DataFrame) -> np.ndarray:
        photos = evaluation_images(training)
        scaler = StandardScaler().fit(embeddings.loc[photos["image_path"]].to_numpy())
        tree_ids, tree_vectors = evaluation.aggregate_per_tree(
            photos["tree_id"],
            scaler.transform(embeddings.loc[photos["image_path"]].to_numpy()),
        )
        labels = one_row_per_tree(photos)["genus_class"][tree_ids]
        model = NearestCentroid(priors="uniform").fit(tree_vectors, labels.to_numpy(dtype=str))
        vectors = scaler.transform(embeddings.loc[validation["image_path"]].to_numpy())
        return class_probabilities(model, vectors, classes)

    return predict


def shuffled_tree_labels(samples: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Development trees with their genera dealt out at random; test trees stay as they are.

    With such labels nothing can be learned, so a score above chance means a leak.
    """
    labels = ["genus", "genus_class"]
    development = development_samples(samples)
    trees = one_row_per_tree(development)[labels]
    order = np.random.default_rng(seed).permutation(len(trees))
    dealt = pd.DataFrame(trees.to_numpy()[order], index=trees.index, columns=labels)
    shuffled = samples.copy()
    for label in labels:
        shuffled.loc[development.index, label] = development["tree_id"].map(dealt[label])
    return shuffled


def apply_switch_rule(
    predictions: dict[str, pd.DataFrame], classes: list[str]
) -> tuple[str, dict[str, dict]]:
    """The recipe that stays, going through the candidates in their fixed order.

    Returns its name and, per later candidate, the comparison with the best one so far.
    """
    chosen, *candidates = predictions
    comparisons = {}
    for candidate in candidates:
        result = evaluation.paired_place_bootstrap(
            predictions[candidate], predictions[chosen], classes
        )
        switches = result["difference"] > 0 and result["win_share"] >= REQUIRED_WIN_SHARE
        comparisons[candidate] = result | {"against": chosen, "switches": switches}
        if switches:
            chosen = candidate
    return chosen, comparisons

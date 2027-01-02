"""Run the fixed list of recipes under the fair scoring rules, and summarise the scores.

The list, the order of the candidates and the switch rule were fixed before any score was
seen. A job is one recipe, one way of holding trees out and one repeat, so that the jobs can
run side by side.
"""

import json
import os
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from treewatch import evaluation
from treewatch.fair_scores import (
    SCHEME_PLACE,
    SCHEME_TREE,
    Predictor,
    Recipe,
    class_average_predictor,
    forest_predictor,
    held_out_predictions,
    logistic_predictor,
    majority_predictor,
    nearest_tree_predictor,
    shuffled_tree_labels,
)

RECIPE_TITLES = {
    "G0": "nearest training tree by GPS, no photo",
    "B0": "always the most common class",
    "B2": "colour + texture forest",
    "R0": "ResNet-50 + logistic regression",
    "C1": "DINOv2-small + nearest class average",
    "M2": "DINOv2-small + linear head, fixed epochs",
    "S1": "DINOv2-small + MLP with frames, fixed epochs",
    "P1": "DINOv2-small + logistic regression, photos only",
    "P2": "P1 + one averaged vector per video",
    "P3": "P1 trained on real genera, then added up",
    "P4": "P1 with DINOv2-base",
    "P5": "P1 with PlantCLEF 2024",
    "P6": "P1 with BioCLIP 2",
    "P7": "P4 with sharper photos (448 instead of 224 pixels)",
}
LOGISTIC_RECIPES = {
    recipe.name: recipe
    for recipe in (
        Recipe("R0", "resnet50"),
        Recipe("P1", "dinov2_small"),
        Recipe("P2", "dinov2_small", video_vectors=True),
        Recipe("P3", "dinov2_small", real_genera=True),
        Recipe("P4", "dinov2_base"),
        Recipe("P5", "plantclef_base"),
        Recipe("P6", "bioclip2"),
        # The one follow-up of the plan: the model that the rule kept, with sharper photos.
        Recipe("P7", "dinov2_base_448"),
    )
}
HEAD_EXPERIMENTS = {"M2": "m2_dinov2_linear", "S1": "s1_best"}
HEAD_BACKBONE = "dinov2_small"
STARTING_RECIPE = "P1"
# The recipes that compete, in the order of the switch rule; the others are references.
CANDIDATE_RECIPES = ("P1", "P2", "P3", "P4", "P5", "P6", "P7")
# These name one class and give no probabilities, so a ranking or a loss says nothing.
GUESSES_WITHOUT_PROBABILITIES = ("G0", "B0")

# A head depends on its random start, so its score by place is a mean over this many seeds.
HEAD_SEEDS = 5
TREE_REPEATS = 20
SHUFFLES = 20
CHANCE_PERMUTATIONS = 200
# The shuffle check passes if the score with shuffled labels is at most this far above chance.
SHUFFLE_TOLERANCE = 0.05

Job = tuple[str, str, int]


@dataclass(frozen=True)
class FairScoreInputs:
    """Everything a job needs; embeddings are read from the feature directory."""

    samples: pd.DataFrame
    positions: pd.DataFrame
    places: pd.Series
    classes: list[str]
    feature_directory: Path
    handcrafted_features: pd.DataFrame | None = None
    head_epochs: dict[str, int] | None = None


def fair_score_jobs(recipes: list[str], tree_repeats: int = TREE_REPEATS) -> list[Job]:
    """All jobs of the given recipes, the slow trained heads first."""
    ordered = sorted(recipes, key=lambda name: name not in HEAD_EXPERIMENTS)
    return [
        (name, scheme, repeat)
        for name in ordered
        for scheme, repeats in (
            (SCHEME_TREE, tree_repeats),
            (SCHEME_PLACE, HEAD_SEEDS if name in HEAD_EXPERIMENTS else 1),
        )
        for repeat in range(repeats)
    ]


def recipe_predictor(name: str, scheme: str, seed: int, inputs: FairScoreInputs) -> Predictor:
    """The predict function of one recipe; torch is only loaded for recipes that need it."""
    if name == "B0":
        return majority_predictor(inputs.classes)
    if name == "G0":
        return nearest_tree_predictor(inputs.positions, inputs.classes)
    if name == "B2":
        return forest_predictor(inputs.handcrafted_features, inputs.classes)

    from treewatch.features import cache_path, read_embeddings

    backbone = LOGISTIC_RECIPES[name].backbone if name in LOGISTIC_RECIPES else HEAD_BACKBONE
    embeddings = read_embeddings(cache_path(backbone, inputs.feature_directory))
    if name == "C1":
        return class_average_predictor(embeddings, inputs.classes)
    if name in HEAD_EXPERIMENTS:
        from treewatch.training.fixed_epoch_heads import fixed_epoch_predictor

        return fixed_epoch_predictor(
            HEAD_EXPERIMENTS[name], embeddings, seed, inputs.classes, inputs.head_epochs[name]
        )
    return logistic_predictor(LOGISTIC_RECIPES[name], embeddings, inputs.classes, scheme)


def run_job(inputs: FairScoreInputs, job: Job) -> pd.DataFrame:
    """Held-out predictions of one job, labelled with its recipe and scheme."""
    name, scheme, repeat = job
    predict = recipe_predictor(name, scheme, repeat, inputs)
    table = held_out_predictions(inputs.samples, inputs.places, scheme, predict, [repeat])
    table.insert(0, "scheme", scheme)
    table.insert(0, "recipe", name)
    return table


def chance_macro_f1(predictions: pd.DataFrame, classes: list[str]) -> float:
    """Mean macro-F1 of the same guesses when the true classes are dealt out at random."""
    generator = np.random.default_rng(evaluation.BOOTSTRAP_SEED)
    truth = predictions["true_class"].to_numpy()
    scores = [
        evaluation.macro_f1_per_repeat(
            predictions.assign(true_class=generator.permutation(truth)), classes
        ).mean()
        for _ in range(CHANCE_PERMUTATIONS)
    ]
    return float(np.mean(scores))


def run_shuffle(inputs: FairScoreInputs, seed: int) -> dict[str, float]:
    """The starting recipe by place, learning from randomly dealt labels."""
    shuffled = replace(inputs, samples=shuffled_tree_labels(inputs.samples, seed))
    table = run_job(shuffled, (STARTING_RECIPE, SCHEME_PLACE, 0))
    return {
        "shuffle": seed,
        "macro_f1": float(evaluation.macro_f1_per_repeat(table, inputs.classes)[0]),
        "chance": chance_macro_f1(table, inputs.classes),
    }


@contextmanager
def one_thread_per_worker() -> Iterator[None]:
    """Limits that new worker processes inherit.

    The matrices are small: one training of S1 takes 3 s with one thread and 29 s when several
    processes each start a thread per core. The results are the same.
    """
    limits = {
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "LOKY_MAX_CPU_COUNT": "2",
    }
    before = {name: os.environ.get(name) for name in limits}
    os.environ.update(limits)
    try:
        yield
    finally:
        for name, value in before.items():
            if value is None:
                del os.environ[name]
            else:
                os.environ[name] = value


def quiet_training_logs() -> None:
    """Hundreds of short trainings would otherwise print the same hints each time."""
    import logging
    import warnings

    warnings.filterwarnings("ignore", module="lightning")
    for name in ("lightning.pytorch", "lightning.fabric"):
        logging.getLogger(name).setLevel(logging.ERROR)


def run_side_by_side(
    function: Callable, inputs: FairScoreInputs, items: list, workers: int
) -> list:
    """function(inputs, item) for every item, in order; in this process if workers is 1."""
    if workers == 1 or len(items) < 2:
        return [function(inputs, item) for item in items]
    results = {}
    with (
        one_thread_per_worker(),
        ProcessPoolExecutor(workers, initializer=quiet_training_logs) as pool,
    ):
        futures = {
            pool.submit(function, inputs, item): position for position, item in enumerate(items)
        }
        for done, future in enumerate(as_completed(futures), start=1):
            results[futures[future]] = future.result()
            if done % 20 == 0 or done == len(items):
                print(f"  {done} of {len(items)} jobs done", flush=True)
    return [results[position] for position in range(len(items))]


def model_costs(recipes: list[str], feature_directory: Path) -> pd.DataFrame:
    """Size, licence and speed of each model, as written by `embed`, one row per recipe.

    Only recipes that differ in nothing but the model are listed, so that the rows compare.
    """
    rows = []
    for name in recipes:
        recipe = LOGISTIC_RECIPES.get(name)
        if recipe is None or recipe != Recipe(name, recipe.backbone):
            continue
        from treewatch.features import description_path  # loads torch, so only when needed

        path = description_path(recipe.backbone, feature_directory)
        if not path.exists():
            print(f"{path} is missing, so {name} is not in the model table; run treewatch embed")
            continue
        rows.append({"recipe": name, **json.loads(path.read_text(encoding="utf-8"))})
    return pd.DataFrame(rows)


def score_summary(predictions: pd.DataFrame, classes: list[str]) -> pd.DataFrame:
    """One row per recipe: the main score by place with its interval, and the score by tree."""
    rows = []
    for name, table in predictions.groupby("recipe", sort=False):
        by_place = table[table["scheme"] == SCHEME_PLACE]
        by_tree = evaluation.macro_f1_per_repeat(table[table["scheme"] == SCHEME_TREE], classes)
        ci_low, ci_high = evaluation.place_bootstrap_interval(by_place, classes)
        row = {
            "recipe": name,
            "macro_f1": evaluation.macro_f1_per_repeat(by_place, classes).mean(),
            "ci_low": ci_low,
            "ci_high": ci_high,
            "by_tree_mean": by_tree.mean(),
            "by_tree_spread": by_tree.std(),
        }
        probabilities = evaluation.probability_matrix(by_place, classes)
        true_classes = by_place["true_class"].to_numpy()
        predicted = np.array(classes)[probabilities.argmax(axis=1)]
        row["accuracy"] = evaluation.accuracy(true_classes, predicted)
        if name in GUESSES_WITHOUT_PROBABILITIES:
            row["top3_accuracy"] = row["log_loss"] = np.nan
        else:
            row["top3_accuracy"] = evaluation.top_k_accuracy(true_classes, probabilities, classes)
            row["log_loss"] = evaluation.class_balanced_log_loss(
                true_classes, probabilities, classes
            )
        rows.append(row)
    return pd.DataFrame(rows)

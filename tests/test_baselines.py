import cv2
import numpy as np
import pandas as pd
import pytest

from treewatch.baselines import (
    B0_CITY,
    B0_MAJORITY,
    B1_ORACLE_GENUS,
    B2_FOREST,
    B2_FOREST_WITH_OWNER,
    POOLED,
    development_samples,
    evaluation_images,
    handcrafted_features,
    load_features,
    run_baselines,
)

CLASSES = ["Acer", "Tilia", "Other"]
COLOURS = {"Acer": (0, 160, 0), "Tilia": (0, 0, 200), "Other": (200, 0, 0)}


def make_samples(tmp_path, genera_by_tree, folds_by_tree, split_by_tree=None):
    """One photo per tree, a plain image in its class colour plus noise; one frame each."""
    split_by_tree = split_by_tree or {}
    generator = np.random.default_rng(0)
    rows = []
    for tree, genus in genera_by_tree.items():
        split = split_by_tree.get(tree, "cv")
        image = np.full((160, 400, 3), COLOURS[genus], dtype=np.uint8)
        image = cv2.add(image, generator.integers(0, 40, image.shape, dtype=np.uint8))
        path = tmp_path / f"{tree}.jpg"
        if split != "test":  # test images do not exist: reading one would fail the test
            cv2.imwrite(str(path), image)
        for kind in ["photo", "frame"]:
            rows.append(
                {
                    "tree_id": tree,
                    "image_kind": kind,
                    "image_path": str(path),
                    "label_source": "owner" if split == "extra" else "register",
                    "genus": genus,
                    "genus_class": genus,
                    "trunk_circumference_cm": 100.0 if genus == "Acer" else 300.0,
                    "height_class": 2.0 if genus == "Acer" else 5.0,
                    "split": split,
                    "fold": folds_by_tree.get(tree, -1),
                }
            )
    return pd.DataFrame(rows)


def make_register():
    return pd.DataFrame(
        {
            "genus": ["Acer"] * 6 + ["Tilia"] * 3 + ["Pinus"],
            "trunk_circumference_cm": [90.0] * 6 + [310.0] * 3 + [50.0],
            "height_class": [2.0] * 6 + [5.0] * 3 + [1.0],
        }
    )


def two_class_setup(tmp_path):
    genera = {f"a{index}": "Acer" for index in range(6)} | {
        f"t{index}": "Tilia" for index in range(6)
    }
    folds = {tree: index % 3 for index, tree in enumerate(sorted(genera))}
    genera |= {"test_tree": "Acer", "owner_tree": "Tilia"}
    splits = {"test_tree": "test", "owner_tree": "extra"}
    return make_samples(tmp_path, genera, folds, splits)


def pooled_value(metrics, baseline, task, metric):
    row = metrics[
        (metrics["baseline"] == baseline)
        & (metrics["task"] == task)
        & (metrics["fold"] == POOLED)
        & (metrics["metric"] == metric)
    ]
    return float(row["value"].iloc[0])


def test_features_are_normalised_histograms():
    image = np.full((100, 200, 3), 128, dtype=np.uint8)
    features = handcrafted_features(image)
    assert features.shape == (16 + 8 + 8 + 10 + 18,)
    assert features[:16].sum() == pytest.approx(1)


def test_development_samples_exclude_the_test_split(tmp_path):
    samples = two_class_setup(tmp_path)
    assert "test_tree" not in set(development_samples(samples)["tree_id"])


def test_trees_are_evaluated_from_photos(tmp_path):
    samples = two_class_setup(tmp_path)
    assert set(evaluation_images(samples)["image_kind"]) == {"photo"}


def test_baselines_run_end_to_end_without_reading_test_images(tmp_path):
    samples = two_class_setup(tmp_path)
    images = evaluation_images(development_samples(samples))
    features = load_features(images["image_path"].tolist(), tmp_path / "features.parquet")
    metrics = run_baselines(samples, make_register(), CLASSES, features)

    # Colour separates the classes perfectly, so the forest is right on every tree.
    assert pooled_value(metrics, B2_FOREST, "genus", "macro_f1") == 1.0
    assert pooled_value(metrics, B2_FOREST_WITH_OWNER, "genus", "accuracy") == 1.0
    # Each training fold has 4 trees of each class; the majority is the first in order.
    assert pooled_value(metrics, B0_MAJORITY, "genus", "accuracy") == 0.5
    # The per-genus median knows the true genus; the city median does not.
    assert pooled_value(metrics, B1_ORACLE_GENUS, "trunk_circumference_cm", "mae_cm") == 10
    assert pooled_value(metrics, B0_CITY, "trunk_circumference_cm", "mae_cm") == pytest.approx(
        (6 * 10 + 6 * 210) / 12
    )
    assert set(metrics["trees"]) == {4, 12}


def test_feature_cache_is_reused(tmp_path):
    samples = two_class_setup(tmp_path)
    paths = evaluation_images(development_samples(samples))["image_path"].tolist()
    cache = tmp_path / "features.parquet"
    first = load_features(paths, cache)
    for path in paths:
        (tmp_path / path).unlink(missing_ok=True)
    assert load_features(paths, cache).equals(first)

import json

import numpy as np
import pandas as pd
import pytest

from treewatch.cli import main
from treewatch.dataset import SAMPLE_COLUMNS
from treewatch.fair_score_runs import (
    CANDIDATE_RECIPES,
    LOGISTIC_RECIPES,
    RECIPE_TITLES,
    chance_macro_f1,
    fair_score_jobs,
    score_summary,
)

CLASSES = ["Acer", "Platanus", "Other"]


def test_heads_get_five_seeds_by_place_and_every_recipe_twenty_shuffles_by_tree():
    jobs = fair_score_jobs(list(RECIPE_TITLES))
    per_recipe = pd.DataFrame(jobs, columns=["recipe", "scheme", "repeat"]).value_counts(
        ["recipe", "scheme"]
    )
    assert per_recipe["M2", "place"] == per_recipe["S1", "place"] == 5
    assert per_recipe["P1", "place"] == per_recipe["G0", "place"] == 1
    assert (per_recipe.xs("tree", level="scheme") == 20).all()
    assert len(jobs) == len(set(jobs))


def predictions_table(guesses: list[str], truth: list[str]) -> pd.DataFrame:
    probabilities = [[0.8 if name == guess else 0.1 for name in CLASSES] for guess in guesses]
    table = pd.DataFrame(probabilities, columns=[f"p_{name}" for name in CLASSES])
    table.insert(0, "true_class", truth)
    table.insert(0, "place", [number // 3 for number in range(len(truth))])
    table.insert(0, "tree_id", [f"t{number}" for number in range(len(truth))])
    table.insert(0, "repeat", 0)
    return table


def test_chance_level_keeps_the_guesses_and_deals_out_the_truth():
    truth = CLASSES * 40
    assert chance_macro_f1(predictions_table(truth, truth), CLASSES) == pytest.approx(
        1 / 3, abs=0.02
    )
    always_acer = predictions_table(["Acer"] * 120, truth)
    # Always Acer scores 0.5 for Acer and 0 twice, however the truth is dealt.
    assert chance_macro_f1(always_acer, CLASSES) == pytest.approx(0.5 / 3)


def test_summary_has_both_scores_and_no_loss_for_guesses_without_probabilities():
    truth = CLASSES * 4
    by_place = predictions_table(["Acer"] * 3 + truth[3:], truth)
    by_tree = pd.concat(
        [predictions_table(truth, truth), predictions_table(["Acer"] * 12, truth).assign(repeat=1)]
    )
    tables = [
        table.assign(recipe=recipe, scheme=scheme)
        for recipe in ("B0", "P1")
        for table, scheme in ((by_place, "place"), (by_tree, "tree"))
    ]
    summary = score_summary(pd.concat(tables), CLASSES).set_index("recipe")
    assert list(summary.index) == ["B0", "P1"]
    assert summary.loc["P1", "accuracy"] == pytest.approx(10 / 12)
    assert summary.loc["P1", "by_tree_mean"] == pytest.approx((1 + 0.5 / 3) / 2)
    assert summary.loc["P1", "by_tree_spread"] == pytest.approx((1 - 0.5 / 3) / 2)
    assert summary.loc["P1", "log_loss"] > 0
    assert np.isnan(summary.loc["B0", ["log_loss", "top3_accuracy"]].astype(float)).all()


@pytest.fixture
def project_files(tmp_path):
    """Five places, 300 m apart, with one tree per class; separable embeddings."""
    generator = np.random.default_rng(0)
    samples, media, vectors = [], [], {}
    genera = [("Acer", "Acer"), ("Platanus", "Platanus"), ("Tilia", "Other")]
    for place in range(5):
        trees = [(f"{genus}_{place}", genus, name, "cv") for genus, name in genera]
        trees.append((f"hand_{place}", "Acer", "Acer", "extra"))
        if place == 0:
            trees.append(("test_tree", "Acer", "Acer", "test"))
        for tree_id, genus, genus_class, split in trees:
            for kind, media_id in [("photo", f"{tree_id}.jpg"), ("frame", f"{tree_id}.mp4")]:
                image_path = f"images/{media_id}.jpg"
                samples.append(
                    {
                        "sample_id": media_id,
                        "image_kind": kind,
                        "media_id": media_id,
                        "image_path": image_path,
                        "tree_id": tree_id,
                        "label_source": "owner" if split == "extra" else "register",
                        "genus": genus,
                        "genus_class": genus_class,
                        "split": split,
                        "fold": place if split == "cv" else -1,
                    }
                )
                media.append(
                    {"media_id": media_id, "latitude": 48.2 + place * 0.0027, "longitude": 16.37}
                )
                centre = 2 * np.eye(3)[[name for _, name in genera].index(genus_class)]
                vectors[image_path] = centre + generator.normal(0, 0.2, 3)
    pd.DataFrame(samples).reindex(columns=SAMPLE_COLUMNS).to_csv(
        tmp_path / "samples.csv", index=False
    )
    pd.DataFrame(media).to_csv(tmp_path / "media.csv", index=False)
    embeddings = pd.DataFrame.from_dict(vectors, orient="index", columns=["a", "b", "c"])
    (tmp_path / "features" / "dinov2_small").mkdir(parents=True)
    embeddings.to_parquet(tmp_path / "features" / "dinov2_small" / "embeddings.parquet")
    return tmp_path


def test_fair_scores_command_writes_predictions_and_report(project_files, capsys):
    recipes = [flag for name in ("G0", "B0", "P1", "P2") for flag in ("--recipe", name)]
    main(
        [
            "fair-scores", *recipes, "--workers", "1", "--tree-repeats", "2", "--shuffles", "2",
            "--samples-csv", str(project_files / "samples.csv"),
            "--media-csv", str(project_files / "media.csv"),
            "--feature-directory", str(project_files / "features"),
            "--predictions", str(project_files / "runs" / "predictions.csv"),
            "--output", str(project_files / "fair_scores.md"),
        ]
    )  # fmt: skip
    predictions = pd.read_csv(project_files / "runs" / "predictions.csv")
    assert set(predictions["recipe"]) == {"G0", "B0", "P1", "P2"}
    assert predictions.groupby(["recipe", "scheme", "repeat"]).size().eq(15).all()
    assert not predictions["tree_id"].str.contains("test|hand").any()
    report = (project_files / "fair_scores.md").read_text(encoding="utf-8")
    assert "15 trees in 5 places" in report
    assert "| P1 |" in report and "| P2 |" in report
    assert "Recipe that stays: **P1**" in report
    assert "Shuffle check" in report
    assert "recipe that stays: P1" in capsys.readouterr().out


def test_larger_models_differ_from_the_starting_recipe_only_in_the_backbone():
    from dataclasses import replace

    start = LOGISTIC_RECIPES["P1"]
    backbones = {"P4": "dinov2_base", "P5": "plantclef_base", "P6": "bioclip2"}
    for name, backbone in backbones.items():
        assert LOGISTIC_RECIPES[name] == replace(start, name=name, backbone=backbone)
    # The one follow-up: the model that the rule kept, with sharper photos.
    assert LOGISTIC_RECIPES["P7"] == replace(start, name="P7", backbone="dinov2_base_448")
    # The fixed order of the switch rule.
    assert CANDIDATE_RECIPES == ("P1", "P2", "P3", "P4", "P5", "P6", "P7")


def test_report_lists_what_each_model_costs(project_files):
    """A second, more separable backbone: its cost is shown next to its score."""
    features = project_files / "features"
    better = pd.read_parquet(features / "dinov2_small" / "embeddings.parquet")
    for name, seconds in [("dinov2_small", 0.1), ("dinov2_base", 0.5)]:
        (features / name).mkdir(exist_ok=True)
        better.to_parquet(features / name / "embeddings.parquet")
        description = {
            "backbone": name, "weights": f"{name}.weights", "licence": "Apache-2.0",
            "image_size": 224, "dimensions": 3, "megabytes": 343, "seconds_per_photo": seconds,
        }  # fmt: skip
        (features / name / "model.json").write_text(json.dumps(description), encoding="utf-8")
    main(
        [
            "fair-scores", "--recipe", "P1", "--recipe", "P4",
            "--workers", "1", "--tree-repeats", "1", "--shuffles", "0",
            "--samples-csv", str(project_files / "samples.csv"),
            "--media-csv", str(project_files / "media.csv"),
            "--feature-directory", str(features),
            "--predictions", str(project_files / "predictions.csv"),
            "--output", str(project_files / "fair_scores.md"),
        ]
    )  # fmt: skip
    report = (project_files / "fair_scores.md").read_text(encoding="utf-8")
    assert "## Models behind the recipes" in report
    assert "| P4 | dinov2_base.weights | Apache-2.0 | 224 | 343 | 0.5 |" in report

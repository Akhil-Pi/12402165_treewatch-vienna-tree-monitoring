"""Training layer on tiny synthetic embeddings: data module, module and a fast_dev_run.

Structured after lightning-hydra-template/tests/test_train.py; runs on CPU in CI.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.errors import ConfigCompositionException
from lightning import Trainer

from treewatch.dataset import SAMPLE_COLUMNS
from treewatch.training.datamodules import EmbeddingDataModule, ImageDataModule, split_for_fold
from treewatch.training.final_test import (
    latest_cross_validation_run,
    metrics_on_test_split,
    previous_final_tests,
    refit_settings,
)
from treewatch.training.fixed_epoch_heads import fixed_epoch_predictor, recorded_epochs
from treewatch.training.modules import TreeClassifierModule, per_tree_macro_f1
from treewatch.training.train import train

CONFIG_DIRECTORY = str(Path(__file__).resolve().parents[1] / "configs")
CLASSES = ["Acer", "Tilia", "Other"]
DIMENSIONS = 6


def make_samples() -> pd.DataFrame:
    """Per class: 5 cross-validation trees (one per fold), one owner tree and one test tree.

    Each tree has two photos and one frame.
    """
    rows = []
    for genus in CLASSES:
        trees = [(f"{genus}_{fold}", "register", "cv", fold) for fold in range(5)]
        trees += [
            (f"{genus}_owner", "owner", "extra", -1),
            (f"{genus}_test", "register", "test", -1),
        ]
        for tree_id, source, split, fold in trees:
            for kind, image in [("photo", 1), ("photo", 2), ("frame", 3)]:
                rows.append(
                    {
                        "sample_id": f"{tree_id}_{image}",
                        "image_kind": kind,
                        "image_path": f"images/{tree_id}_{image}.jpg",
                        "tree_id": tree_id,
                        "label_source": source,
                        "genus": genus,
                        "genus_class": genus,
                        "split": split,
                        "fold": fold,
                    }
                )
    return pd.DataFrame(rows).reindex(columns=SAMPLE_COLUMNS)


def make_embeddings(samples: pd.DataFrame) -> pd.DataFrame:
    """Separable by class: a one-hot direction per genus plus noise. Test images are absent."""
    generator = np.random.default_rng(0)
    rows = samples[samples["split"] != "test"]
    centres = {genus: np.eye(DIMENSIONS)[index] * 3 for index, genus in enumerate(CLASSES)}
    values = np.stack([centres[genus] for genus in rows["genus_class"]])
    values = values + generator.normal(0, 0.3, values.shape)
    return pd.DataFrame(values, index=pd.Index(rows["image_path"], name="image_path"))


def data_module(fold=0, **options) -> EmbeddingDataModule:
    samples = make_samples()
    module = EmbeddingDataModule(
        "unused.csv",
        "unused.parquet",
        fold,
        samples=samples,
        embeddings=make_embeddings(samples),
        **options,
    )
    module.setup("fit")
    return module


def test_validation_is_the_fold_photos_and_test_trees_never_appear():
    module = data_module(fold=2)
    validation = module.validation_samples
    assert set(validation["tree_id"]) == {"Acer_2", "Tilia_2", "Other_2"}
    assert set(validation["image_kind"]) == {"photo"}
    everything = pd.concat([module.training_samples, validation])
    assert "test" not in set(everything["split"])


def test_frames_and_owner_trees_are_switchable_training_data():
    default = data_module().training_samples
    assert set(default["image_kind"]) == {"photo"}
    assert "Acer_owner" in set(default["tree_id"])
    with_frames = data_module(include_frames=True, include_owner_trees=False).training_samples
    assert "frame" in set(with_frames["image_kind"])
    assert "Acer_owner" not in set(with_frames["tree_id"])


def test_balanced_class_weights_and_standardised_features():
    module = data_module()
    assert module.classes == ["Acer", "Tilia", "Other"]
    np.testing.assert_allclose(module.class_weights, [1, 1, 1])
    training_features = module.training_dataset.tensors[0]
    np.testing.assert_allclose(training_features.mean(dim=0), 0, atol=1e-5)


def test_per_tree_macro_f1_averages_images_before_deciding():
    # Tree t1 (class 0): one image wrong but the mean is right; tree t2 (class 1): right.
    tree_ids = pd.Series(["t1", "t1", "t2"])
    labels = np.array([0, 0, 1])
    probabilities = np.array([[0.9, 0.1], [0.4, 0.6], [0.2, 0.8]])
    assert per_tree_macro_f1(tree_ids, labels, probabilities, [0, 1]) == 1.0


def test_head_overfits_a_small_separable_set():
    module = data_module()
    model = TreeClassifierModule(
        module.input_dimension,
        len(module.classes),
        optimizer=lambda params: torch.optim.SGD(params, lr=0.1, momentum=0.9),
    )
    trainer = Trainer(
        max_epochs=30,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(model, datamodule=module)
    assert trainer.callback_metrics["train/accuracy"] == 1.0
    assert trainer.callback_metrics["val/tree_macro_f1"] == 1.0


@pytest.fixture
def synthetic_files(tmp_path):
    samples = make_samples()
    samples.to_csv(tmp_path / "samples.csv", index=False)
    make_embeddings(samples).to_parquet(tmp_path / "embeddings.parquet")
    return tmp_path


def compose_train(tmp_path, *overrides):
    with initialize_config_dir(config_dir=CONFIG_DIRECTORY, version_base="1.3"):
        return compose(
            config_name="train",
            overrides=[
                f"data.samples_csv={tmp_path / 'samples.csv'}",
                f"data.embeddings_path={tmp_path / 'embeddings.parquet'}",
                f"paths.output_dir={tmp_path / 'run'}",
                *overrides,
            ],
        )


def test_train_fast_dev_run_on_cpu_over_all_folds(synthetic_files):
    cfg = compose_train(
        synthetic_files, "+trainer.fast_dev_run=true", "experiment=m1_resnet_linear"
    )
    mean_macro_f1, metrics, predictions = train(cfg)
    assert 0.0 <= mean_macro_f1 <= 1.0
    assert set(predictions["fold"]) == {0, 1, 2, 3, 4}
    assert set(metrics["task"]) == {"genus", "genus (image level)"}
    assert (synthetic_files / "run" / "metrics.csv").exists()


EMBEDDING_EXPERIMENTS = [
    "m0_overfit",
    "m1_resnet_linear",
    "m2_dinov2_linear",
    "m4_frames",
    "m5_mlp_adamw",
    "m5_mlp_sgd",
    "m7_circumference",
    "s1_best",
]


@pytest.mark.parametrize("experiment", EMBEDDING_EXPERIMENTS)
def test_every_experiment_composes(synthetic_files, experiment):
    cfg = compose_train(synthetic_files, f"experiment={experiment}")
    assert cfg.experiment_name == experiment


def test_unknown_config_keys_fail_loudly(synthetic_files):
    with pytest.raises(ConfigCompositionException):
        compose_train(synthetic_files, "model.learning_rate=0.1")


def test_final_split_trains_on_all_development_trees_and_scores_the_test_trees():
    samples = make_samples()
    training, validation = split_for_fold(samples, -1, False, True, final=True)
    assert set(validation["split"]) == {"test"}
    assert set(validation["image_kind"]) == {"photo"}
    assert "test" not in set(training["split"])
    assert {"Acer_0", "Acer_4", "Acer_owner"} <= set(training["tree_id"])


def test_cross_validation_folds_never_contain_test_trees():
    for fold in range(5):
        training, validation = split_for_fold(make_samples(), fold, True, True)
        assert "test" not in set(training["split"]) | set(validation["split"])


def with_circumference(samples: pd.DataFrame) -> pd.DataFrame:
    """Register trees get a circumference (10 cm per class index plus 5 per fold); owners none."""
    samples = samples.copy()
    is_register = samples["label_source"] == "register"
    class_index = samples["genus_class"].map({genus: i for i, genus in enumerate(CLASSES)})
    samples["trunk_circumference_cm"] = (100 + 10 * class_index + 5 * samples["fold"]).where(
        is_register
    )
    return samples


def test_size_target_uses_register_trees_with_a_value_only():
    samples = with_circumference(make_samples())
    module = EmbeddingDataModule(
        "unused.csv",
        "unused.parquet",
        0,
        target="trunk_circumference_cm",
        samples=samples,
        embeddings=make_embeddings(samples),
    )
    module.setup("fit")
    assert "Acer_owner" not in set(module.training_samples["tree_id"])
    arguments = module.model_arguments()
    assert set(arguments) == {"input_dimension", "target_mean", "target_std"}
    assert module.training_dataset.tensors[1].dtype == torch.float32


def test_unknown_target_fails_loudly():
    with pytest.raises(ValueError, match="unknown target"):
        EmbeddingDataModule("unused.csv", "unused.parquet", 0, target="crown")


def test_circumference_regression_fast_dev_run(tmp_path):
    samples = with_circumference(make_samples())
    samples.to_csv(tmp_path / "samples.csv", index=False)
    make_embeddings(samples).to_parquet(tmp_path / "embeddings.parquet")
    cfg = compose_train(tmp_path, "+trainer.fast_dev_run=true", "experiment=m7_circumference")
    negative_free_mae, metrics, predictions = train(cfg)
    assert negative_free_mae >= 0
    assert set(metrics["metric"]) == {"mae_cm"}
    assert set(metrics["task"]) == {"trunk_circumference_cm"}
    assert {"true_value", "predicted_value"} <= set(predictions.columns)


@pytest.fixture
def synthetic_images(tmp_path):
    """make_samples() with real 64x48 JPEG files, so images load from disk."""
    from PIL import Image

    samples = make_samples()
    generator = np.random.default_rng(0)
    for path in samples["image_path"]:
        file = tmp_path / path
        file.parent.mkdir(parents=True, exist_ok=True)
        pixels = generator.integers(0, 255, (48, 64, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(file)
    samples["image_path"] = [str(tmp_path / path) for path in samples["image_path"]]
    samples.to_csv(tmp_path / "samples.csv", index=False)
    return tmp_path


def test_image_data_module_gives_224_pixel_tensors_and_no_test_images(synthetic_images):
    module = ImageDataModule(str(synthetic_images / "samples.csv"), "dinov2_small", 0)
    module.setup("fit")
    image, label = module.training_dataset[0]
    assert tuple(image.shape) == (3, 224, 224)
    assert label in range(len(CLASSES))
    everything = pd.concat([module.training_samples, module.validation_samples])
    assert "test" not in set(everything["split"])


def test_fine_tuning_fast_dev_run_with_random_weights(synthetic_images):
    with initialize_config_dir(config_dir=CONFIG_DIRECTORY, version_base="1.3"):
        cfg = compose(
            config_name="train",
            overrides=[
                "experiment=m6_finetune",
                f"data.samples_csv={synthetic_images / 'samples.csv'}",
                f"paths.output_dir={synthetic_images / 'run'}",
                "model.pretrained=false",
                "folds=[0]",
                "+trainer.fast_dev_run=true",
            ],
        )
    mean_macro_f1, metrics, _ = train(cfg)
    assert 0.0 <= mean_macro_f1 <= 1.0
    assert set(metrics["task"]) == {"genus", "genus (image level)"}


def test_refit_uses_the_median_best_epoch_and_the_recorded_learning_rate():
    best_epochs = pd.DataFrame(
        {"fold": range(5), "best_epoch": [3, 9, 5, 7, 1], "learning_rate": 2e-4}
    )
    assert refit_settings(best_epochs) == (6, 2e-4)
    without_rate = pd.DataFrame({"fold": [0, 1], "best_epoch": [2, 4], "learning_rate": None})
    assert refit_settings(without_rate) == (4, None)


def test_final_test_guard_and_source_run_lookup(tmp_path):
    assert previous_final_tests(tmp_path / "final_test") == []
    (tmp_path / "final_test" / "2026-12-15_09-00-00").mkdir(parents=True)
    (tmp_path / "final_test" / "2026-12-15_09-00-00" / "metrics.csv").write_text("x\n")
    assert len(previous_final_tests(tmp_path / "final_test")) == 1

    experiment = tmp_path / "m2"
    for name in ["2026-12-14_10-00-00", "2026-12-14_11-00-00", "multirun_2026-12-14_12-00-00"]:
        (experiment / name).mkdir(parents=True)
        (experiment / name / "best_epochs.csv").write_text("fold,best_epoch\n0,1\n")
    assert latest_cross_validation_run(experiment).name == "2026-12-14_11-00-00"


def test_test_metrics_score_per_tree_with_intervals():
    tree_ids = pd.Series(["a", "a", "b", "c"])
    labels = np.array(["Acer", "Acer", "Tilia", "Other"])
    probabilities = np.array([[0.9, 0.05, 0.05], [0.4, 0.5, 0.1], [0.1, 0.8, 0.1], [0.2, 0.2, 0.6]])
    metrics, predictions = metrics_on_test_split("M test", tree_ids, labels, probabilities, CLASSES)
    tree_f1 = metrics[(metrics["task"] == "genus") & (metrics["metric"] == "macro_f1")].iloc[0]
    assert tree_f1["fold"] == "test"
    assert tree_f1["value"] == 1.0
    assert tree_f1["trees"] == 3
    assert not np.isnan(tree_f1["ci_low"])
    assert list(predictions["tree_id"]) == ["a", "b", "c"]


def held_out_fold(samples: pd.DataFrame, fold: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    development = samples[samples["split"] != "test"]
    in_fold = development["fold"] == fold
    return development[~in_fold], development[in_fold & (development["image_kind"] == "photo")]


@pytest.mark.parametrize("experiment", ["m2_dinov2_linear", "s1_best"])
def test_fixed_epochs_ignore_validation_scores(experiment):
    """Whatever the held-out trees are labelled, the head trained for them is the same."""
    samples = make_samples()
    training, validation = held_out_fold(samples, 0)
    predict = fixed_epoch_predictor(experiment, make_embeddings(samples), 0, CLASSES, epochs=3)
    right = predict(training, validation)
    wrong_labels = validation.assign(genus_class="Other", genus="Other")
    np.testing.assert_array_equal(predict(training, wrong_labels), right)
    without_labels = validation.drop(columns=["genus", "genus_class"])
    np.testing.assert_array_equal(predict(training, without_labels), right)
    assert right.shape == (len(validation), len(CLASSES))
    np.testing.assert_allclose(right.sum(axis=1), 1, atol=1e-5)


def test_fixed_epoch_head_learns_and_gives_an_absent_class_zero():
    samples = make_samples()
    training, validation = held_out_fold(samples, 0)
    training = training[training["genus_class"] != "Tilia"]
    predict = fixed_epoch_predictor("s1_best", make_embeddings(samples), 0, CLASSES, epochs=15)
    probabilities = predict(training, validation)
    assert (probabilities[:, CLASSES.index("Tilia")] == 0).all()
    is_acer = (validation["genus_class"] == "Acer").to_numpy()
    assert (probabilities[is_acer].argmax(axis=1) == CLASSES.index("Acer")).all()


def test_recorded_epochs_are_the_median_of_the_saved_checkpoints(tmp_path):
    run = tmp_path / "m2_dinov2_linear" / "2026-12-14_10-00-00"
    for fold, epoch in enumerate([0, 45, 29, 27, 7]):
        checkpoints = run / f"fold_{fold}" / "checkpoints"
        checkpoints.mkdir(parents=True)
        torch.save({"epoch": epoch, "state_dict": {}}, checkpoints / "best.ckpt")
    assert recorded_epochs("m2_dinov2_linear", tmp_path) == 28
    with pytest.raises(FileNotFoundError, match="s1_best"):
        recorded_epochs("s1_best", tmp_path)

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
from treewatch.training.datamodules import EmbeddingDataModule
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


@pytest.mark.parametrize(
    "experiment", ["m0_overfit", "m1_resnet_linear", "m2_dinov2_linear", "m4_frames"]
)
def test_every_experiment_composes(synthetic_files, experiment):
    cfg = compose_train(synthetic_files, f"experiment={experiment}")
    assert cfg.experiment_name == experiment


def test_unknown_config_keys_fail_loudly(synthetic_files):
    with pytest.raises(ConfigCompositionException):
        compose_train(synthetic_files, "model.learning_rate=0.1")

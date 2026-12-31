import numpy as np
import pandas as pd
import pytest
from PIL import Image

from treewatch.features import evaluation_transform
from treewatch.inference import (
    Preprocessing,
    development_photo_paths,
    logit_agreement,
    preprocess,
    read_model_card,
    softmax,
    tree_prediction,
)

DINOV2_PREPROCESSING = Preprocessing(224, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


@pytest.mark.parametrize("size", [(300, 200), (200, 333)])
def test_preprocess_matches_the_timm_evaluation_transform(size):
    pixels = np.random.default_rng(0).integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    image = Image.fromarray(pixels)
    expected = evaluation_transform("dinov2_small")(image).numpy()
    actual = preprocess(image, DINOV2_PREPROCESSING)
    assert actual.shape == expected.shape == (3, 224, 224)
    assert np.abs(actual - expected).max() < 1e-3


def test_softmax_rows_sum_to_one():
    probabilities = softmax(np.array([[1.0, 2.0, 3.0], [1000.0, 0.0, 0.0]]))
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert probabilities[1, 0] == pytest.approx(1.0)


def test_tree_prediction_averages_the_photo_probabilities():
    per_image = np.array([[0.9, 0.1, 0.0], [0.2, 0.7, 0.1]])
    prediction = tree_prediction(per_image, ["Acer", "Tilia", "Other"], ["a.jpg", "b.jpg"])
    assert prediction["tree"][0] == ("Acer", pytest.approx(0.55))
    assert prediction["tree"][1] == ("Tilia", pytest.approx(0.4))
    assert [image["top"][0] for image in prediction["images"]] == ["Acer", "Tilia"]


def test_model_card_without_classes_is_refused(tmp_path):
    (tmp_path / "model_card.json").write_text('{"backbone": "x", "preprocessing": {}}')
    with pytest.raises(KeyError, match="classes"):
        read_model_card(tmp_path)


def test_check_photos_are_development_photos_only():
    samples = pd.DataFrame(
        {
            "image_path": ["cv.jpg", "test.jpg", "frame.jpg", "owner.jpg"],
            "image_kind": ["photo", "photo", "frame", "photo"],
            "split": ["cv", "test", "cv", "extra_training"],
        }
    )
    assert [path.name for path in development_photo_paths(samples)] == ["cv.jpg", "owner.jpg"]


def test_logit_agreement():
    reference = np.array([[2.0, 1.0], [0.0, 1.0]])
    agreement = logit_agreement(reference, np.array([[2.5, 1.0], [1.0, 0.5]]))
    assert agreement["max_abs_logit_difference"] == pytest.approx(1.0)
    assert agreement["top1_agreement"] == pytest.approx(0.5)

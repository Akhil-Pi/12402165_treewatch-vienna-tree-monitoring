import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

from treewatch.demo import build_app, display_name, prediction_for_display, reliability_text
from treewatch.inference import tree_prediction

CLASSES = ["Acer", "Tilia", "Other"]
CARD = {
    "classes": CLASSES,
    "test_result": {"value": 0.55, "ci_95": [0.244, 0.784], "trees": 16},
}


class FakePredictor:
    """Answers with fixed probabilities, after reading the photos like the real predictor."""

    card = CARD

    def predict_tree(self, image_paths):
        for path in image_paths:
            Image.open(path).close()
        rows = np.array([[0.9, 0.1, 0.0], [0.2, 0.7, 0.1]])[: len(image_paths)]
        return tree_prediction(rows, CLASSES, image_paths)


def write_photo(path):
    Image.new("RGB", (32, 24)).save(path)
    return str(path)


def test_display_name_adds_the_common_name_when_known():
    assert display_name("Tilia") == "Tilia (linden)"
    assert display_name("Sorbus") == "Sorbus"
    assert "does not know" in display_name("Other")


def test_prediction_for_display_keeps_the_tree_average_and_one_row_per_photo():
    per_image = np.array([[0.9, 0.1, 0.0], [0.2, 0.7, 0.1]])
    prediction = tree_prediction(per_image, CLASSES, ["folder/a.jpg", "folder/b.jpg"])
    tree, photos = prediction_for_display(prediction)
    assert tree["Acer (maple)"] == pytest.approx(0.55)
    assert photos == [["a.jpg", "Acer (maple)", "90%"], ["b.jpg", "Tilia (linden)", "70%"]]


def test_reliability_text_reports_the_test_result_and_works_without_one():
    assert "0.55" in reliability_text(CARD) and "16 trees" in reliability_text(CARD)
    assert "Test result" not in reliability_text({"classes": CLASSES})


def test_the_page_identifies_a_tree_and_refuses_bad_input(tmp_path):
    gradio = pytest.importorskip("gradio")
    app = build_app(FakePredictor())
    identify = next(event.fn for event in app.fns.values() if event.api_name == "identify")

    tree, photos = identify([write_photo(tmp_path / "a.png"), write_photo(tmp_path / "b.png")])
    assert next(iter(tree)) == "Acer (maple)" and len(photos) == 2

    with pytest.raises(gradio.Error, match="at least one photo"):
        identify(None)
    not_a_photo = tmp_path / "notes.jpg"
    not_a_photo.write_text("no image", encoding="utf-8")
    with pytest.raises(gradio.Error, match="could not be read"):
        identify([str(not_a_photo)])


def test_the_demo_does_not_need_pytorch():
    code = "import sys, treewatch.cli, treewatch.demo; print('torch' in sys.modules)"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.stdout.strip() == "False", result.stderr

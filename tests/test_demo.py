import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

from treewatch.demo import (
    STYLE_SHEET,
    answer_html,
    build_app,
    display_name,
    display_probability,
    photo_captions,
    reliability_html,
)
from treewatch.inference import tree_prediction

CLASSES = ["Acer", "Tilia", "Other"]
CARD = {
    "classes": CLASSES,
    "test_result": {"value": 0.55, "ci_95": [0.244, 0.784], "trees": 16, "correct_trees": 10},
}
PER_IMAGE = np.array([[0.9, 0.1, 0.0], [0.2, 0.7, 0.1]])


class FakePredictor:
    """Answers with fixed probabilities, after reading the photos like the real predictor."""

    card = CARD

    def predict_tree(self, image_paths):
        for path in image_paths:
            Image.open(path).close()
        return tree_prediction(PER_IMAGE[: len(image_paths)], CLASSES, image_paths)


def write_photo(path):
    Image.new("RGB", (32, 24)).save(path)
    return str(path)


def test_display_name_adds_the_common_name_when_known():
    assert display_name("Tilia") == "Tilia (linden)"
    assert display_name("Sorbus") == "Sorbus"
    assert "does not know" in display_name("Other")


@pytest.mark.parametrize(
    ("probability", "text"),
    [(1.0, "over 99%"), (0.994, "99%"), (0.55, "55%"), (0.006, "1%"), (0.0, "under 1%")],
)
def test_probabilities_never_look_certain(probability, text):
    assert display_probability(probability) == text


def test_every_photo_gets_its_own_guess_and_the_tree_gets_the_average():
    prediction = tree_prediction(PER_IMAGE, CLASSES, ["a.jpg", "b.jpg"])
    assert photo_captions(prediction) == ["Acer, 90%", "Tilia, 70%"]
    answer = answer_html(prediction)
    assert "<h2>Acer</h2>" in answer and "maple" in answer
    assert "55%" in answer and "average of 2 photos" in answer


def test_answer_escapes_class_names():
    prediction = {"tree": [("<b>x</b>", 1.0)], "images": [{"image": "a.jpg", "top": ("x", 1.0)}]}
    assert "<b>" not in answer_html(prediction)


def test_reliability_shows_the_test_result_and_works_without_one():
    assert "Right on 10 of 16 test trees" in reliability_html(CARD)
    assert "0.55" in reliability_html(CARD)
    without_result = reliability_html({"classes": CLASSES})
    assert "test trees" not in without_result and "2 genera" in without_result


def event_function(app, name):
    return next(event.fn for event in app.fns.values() if event.fn.__name__ == name)


def test_the_page_identifies_a_tree_and_explains_bad_input(tmp_path):
    pytest.importorskip("gradio")
    identify = event_function(build_app(FakePredictor()), "identify")

    photos = [(write_photo(tmp_path / name), None) for name in ["a.png", "b.png"]]
    captioned, answer = identify(photos)
    assert [caption for _, caption in captioned] == ["Acer, 90%", "Tilia, 70%"]
    assert "<h2>Acer</h2>" in answer

    assert "Add at least one photo" in identify(None)[1]
    not_a_photo = tmp_path / "notes.jpg"
    not_a_photo.write_text("no image", encoding="utf-8")
    assert "not a readable photo" in identify([(str(not_a_photo), None)])[1]


def test_changing_the_photos_removes_the_old_answer():
    pytest.importorskip("gradio")
    forget_answer = event_function(build_app(FakePredictor()), "forget_answer")
    photos, answer = forget_answer([("a.png", "Acer, 90%"), ("new.png", None)])
    assert photos == [("a.png", None), ("new.png", None)]
    assert "<h2>" not in answer and "Press Identify tree" in answer
    photos, answer = forget_answer(None)
    assert photos == [] and "Add photos" in answer


def test_the_style_sheet_ships_with_the_package_and_loads_nothing_from_outside():
    style = STYLE_SHEET.read_text(encoding="utf-8")
    assert "http" not in style and "@import" not in style


def test_the_demo_does_not_need_pytorch():
    code = "import sys, treewatch.cli, treewatch.demo; print('torch' in sys.modules)"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.stdout.strip() == "False", result.stderr

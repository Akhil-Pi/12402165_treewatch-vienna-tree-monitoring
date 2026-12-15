"""Diagnostics and explanations on small synthetic predictions and networks."""

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from treewatch.explain import (
    activations_to_grid,
    coverage_curve,
    feature_groups,
    forest_shap_importance,
    grad_cam,
    most_confident_correct,
    worst_mistakes,
)


def make_predictions() -> pd.DataFrame:
    """Four trees: two right (0.9, 0.6) and two wrong (0.8, 0.55)."""
    return pd.DataFrame(
        {
            "tree_id": ["a", "b", "c", "d"],
            "fold": [0, 0, 1, 1],
            "true_class": ["Acer", "Tilia", "Acer", "Tilia"],
            "p_Acer": [0.9, 0.8, 0.45, 0.4],
            "p_Tilia": [0.1, 0.2, 0.55, 0.6],
        }
    )


def test_worst_mistakes_put_the_most_confident_wrong_answer_first():
    mistakes = worst_mistakes(make_predictions())
    assert list(mistakes["tree_id"]) == ["b", "c"]
    assert list(mistakes["predicted_class"]) == ["Acer", "Tilia"]
    assert mistakes["confidence"].iloc[0] == pytest.approx(0.8)


def test_most_confident_correct_trees():
    assert list(most_confident_correct(make_predictions())["tree_id"]) == ["a", "d"]


def test_coverage_curve_ends_at_the_overall_accuracy_and_starts_with_the_surest_tree():
    curve = coverage_curve(make_predictions())
    assert curve["share_kept"].iloc[-1] == 1.0
    assert curve["accuracy"].iloc[-1] == pytest.approx(0.5)
    assert curve["accuracy"].iloc[0] == 1.0  # tree a, confidence 0.9, is right
    assert curve["confidence_threshold"].is_monotonic_decreasing


class TinyConvolutionalNetwork(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Conv2d(3, 4, kernel_size=3, padding=1)
        self.head = nn.Linear(4, 2)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.head(torch.relu(self.features(images)).mean(dim=(2, 3)))


def test_grad_cam_heatmap_has_the_image_size_and_lies_in_zero_to_one():
    torch.manual_seed(0)
    network = TinyConvolutionalNetwork()
    image = torch.rand(3, 20, 28)
    heatmap = grad_cam(network, network.features, image, class_index=1)
    assert heatmap.shape == (20, 28)
    assert heatmap.min() >= 0.0
    assert heatmap.max() <= 1.0


def test_transformer_tokens_are_laid_back_onto_their_grid_without_prefix_tokens():
    tokens = torch.arange(2 * 17 * 3, dtype=torch.float32).reshape(2, 17, 3)
    grid = activations_to_grid(tokens, prefix_tokens=1)
    assert tuple(grid.shape) == (2, 3, 4, 4)
    # The first patch token (index 1) is the top-left cell of every channel.
    assert torch.equal(grid[:, :, 0, 0], tokens[:, 1, :])
    with pytest.raises(ValueError, match="square grid"):
        activations_to_grid(tokens, prefix_tokens=2)


def test_shap_importance_has_one_row_per_class_and_one_column_per_feature_group():
    groups = feature_groups()
    feature_count = groups[-1][1].stop
    assert feature_count == 60  # 16 hue + 8 saturation + 8 brightness + 10 + 18 LBP bins
    generator = np.random.default_rng(0)
    features = generator.random((30, feature_count))
    classes = np.array(["Acer", "Tilia", "Other"] * 10)
    features[classes == "Acer", 0] += 1.0  # a hue bin separates Acer
    importance = forest_shap_importance(features, classes)
    assert list(importance.columns) == [name for name, _ in groups]
    assert set(importance.index) == {"Acer", "Tilia", "Other"}
    assert importance.loc["Acer"].idxmax() == "hue"

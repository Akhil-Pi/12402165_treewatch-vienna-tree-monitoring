import numpy as np
import pandas as pd
import pytest
import timm
import torch

from treewatch.training.export_model import (
    DeployedClassifier,
    StandardisedHead,
    export_onnx,
    same_training_curve,
)

TINY_IMAGE_PIXELS = 28  # two DINOv2 patches of 14 px per side


def loss_log(losses):
    return pd.DataFrame({"epoch": range(len(losses)), "train/loss": losses})


def test_identical_training_curves_pass():
    assert same_training_curve(loss_log([0.8, 0.2]), loss_log([0.8, 0.2])) == 0.0


def test_a_different_training_curve_is_not_the_evaluated_model():
    with pytest.raises(ValueError, match="not be the evaluated model"):
        same_training_curve(loss_log([0.8, 0.2]), loss_log([0.8, 0.3]))
    with pytest.raises(ValueError, match="epochs"):
        same_training_curve(loss_log([0.8]), loss_log([0.8, 0.2]))


def test_standardised_head_applies_the_training_statistics():
    head = StandardisedHead(np.array([1.0, 2.0]), np.array([2.0, 4.0]), 3, None).eval()
    embeddings = torch.tensor([[3.0, 6.0]])
    expected = head.head(torch.tensor([[1.0, 1.0]]))
    assert torch.allclose(head(embeddings), expected)


def tiny_classifier() -> DeployedClassifier:
    torch.manual_seed(0)
    backbone = timm.create_model(
        "vit_small_patch14_dinov2.lvd142m",
        pretrained=False,
        num_classes=0,
        img_size=TINY_IMAGE_PIXELS,
        depth=1,
        embed_dim=24,
        num_heads=2,
    ).eval()
    head = StandardisedHead(np.zeros(24), np.ones(24), class_count=3, hidden_dimension=8)
    return DeployedClassifier(backbone, head.eval()).eval()


def test_onnx_export_gives_the_pytorch_logits(tmp_path):
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxruntime")
    from treewatch.inference import OnnxBackend

    model = tiny_classifier()
    export_onnx(model, tmp_path / "model.onnx", TINY_IMAGE_PIXELS)
    images = np.random.default_rng(0).random((3, 3, 28, 28), dtype=np.float32)
    with torch.no_grad():
        expected = model(torch.from_numpy(images)).numpy()
    actual = OnnxBackend(tmp_path / "model.onnx").logits(images)
    assert actual.shape == (3, 3)
    assert np.abs(actual - expected).max() < 1e-4
    # One photo works too: the batch axis is dynamic.
    assert OnnxBackend(tmp_path / "model.onnx").logits(images[:1]).shape == (1, 3)

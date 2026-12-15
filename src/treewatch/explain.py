"""Diagnostics and explanations: worst mistakes, coverage curve, Grad-CAM, SHAP for B2.

Grad-CAM follows the algorithm of Utku Ozbulak's pytorch-cnn-visualizations (gradcam.py,
MIT licence): weight each channel of a layer's activation by the mean of its gradient for
the target class, sum, keep the positive part, normalise and upsample to the image. The code
is ported rather than imported, because that repository targets torch 0.4 and AlexNet/VGG;
here the layer is the last block of a vision transformer, whose patch tokens are laid back
onto their grid first, taken at the input norm of the last block.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional

from treewatch import evaluation
from treewatch.baselines import (
    FOREST_SEED,
    FOREST_TREES,
    HUE_BINS,
    LOCAL_BINARY_PATTERNS,
    SATURATION_BINS,
    VALUE_BINS,
    evaluation_images,
)

MISTAKE_COUNT = 6
GRAD_CAM_COUNT = 6


def probability_columns(predictions: pd.DataFrame) -> list[str]:
    return [column for column in predictions.columns if column.startswith("p_")]


def with_predicted_class(predictions: pd.DataFrame) -> pd.DataFrame:
    """Adds predicted_class and confidence (its probability) to per-tree predictions."""
    columns = probability_columns(predictions)
    probabilities = predictions[columns].to_numpy()
    table = predictions.copy()
    table["predicted_class"] = np.array([column[2:] for column in columns])[
        probabilities.argmax(axis=1)
    ]
    table["confidence"] = probabilities.max(axis=1)
    return table


def worst_mistakes(predictions: pd.DataFrame, count: int = MISTAKE_COUNT) -> pd.DataFrame:
    """Wrongly predicted trees with the most confident wrong answer first."""
    table = with_predicted_class(predictions)
    wrong = table[table["predicted_class"] != table["true_class"]]
    return wrong.sort_values("confidence", ascending=False).head(count).reset_index(drop=True)


def most_confident_correct(predictions: pd.DataFrame, count: int = GRAD_CAM_COUNT) -> pd.DataFrame:
    table = with_predicted_class(predictions)
    right = table[table["predicted_class"] == table["true_class"]]
    return right.sort_values("confidence", ascending=False).head(count).reset_index(drop=True)


def coverage_curve(predictions: pd.DataFrame) -> pd.DataFrame:
    """Accuracy and macro-F1 when only the k most confident trees are answered, for every k.

    Shows what is gained by letting the model say "not sure" (L05: coverage).
    """
    table = with_predicted_class(predictions).sort_values("confidence", ascending=False)
    classes = [column[2:] for column in probability_columns(predictions)]
    rows = []
    for kept in range(1, len(table) + 1):
        answered = table.head(kept)
        rows.append(
            {
                "share_kept": kept / len(table),
                "confidence_threshold": answered["confidence"].iloc[-1],
                "accuracy": evaluation.accuracy(
                    answered["true_class"].to_numpy(), answered["predicted_class"].to_numpy()
                ),
                "macro_f1": evaluation.macro_f1(
                    answered["true_class"].to_numpy(),
                    answered["predicted_class"].to_numpy(),
                    classes,
                ),
            }
        )
    return pd.DataFrame(rows)


def representative_photo(samples: pd.DataFrame, tree_id) -> str:
    """The first evaluation image (a photo when there is one) of a tree."""
    images = evaluation_images(samples[samples["tree_id"] == tree_id])
    return images.sort_values("sample_id")["image_path"].iloc[0]


class EmbeddingHeadNetwork(nn.Module):
    """Backbone, the fold's feature standardisation and the trained head as one network.

    This is the function the embedding models compute from an image, so gradients can flow
    from a class score back to the backbone's layers.
    """

    def __init__(
        self, backbone: nn.Module, feature_mean: np.ndarray, feature_std: np.ndarray, head
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.register_buffer("feature_mean", torch.as_tensor(feature_mean, dtype=torch.float32))
        self.register_buffer("feature_std", torch.as_tensor(feature_std, dtype=torch.float32))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.head((self.backbone(images) - self.feature_mean) / self.feature_std)


def activations_to_grid(activations: torch.Tensor, prefix_tokens: int) -> torch.Tensor:
    """(batch, channels, height, width) from a CNN map or from ViT tokens (prefix dropped)."""
    if activations.dim() == 4:
        return activations
    patch_tokens = activations[:, prefix_tokens:, :]
    side = int(round(patch_tokens.shape[1] ** 0.5))
    if side * side != patch_tokens.shape[1]:
        raise ValueError(f"{patch_tokens.shape[1]} patch tokens do not form a square grid")
    return patch_tokens.transpose(1, 2).reshape(patch_tokens.shape[0], -1, side, side)


def grad_cam(
    network: nn.Module,
    target_layer: nn.Module,
    image: torch.Tensor,
    class_index: int,
    prefix_tokens: int = 0,
) -> np.ndarray:
    """Grad-CAM heatmap in [0, 1] with the image's height and width, for one class."""
    captured: dict[str, torch.Tensor] = {}

    def keep_activation(module, inputs, output):
        captured["activation"] = output
        output.register_hook(lambda gradient: captured.__setitem__("gradient", gradient))

    handle = target_layer.register_forward_hook(keep_activation)
    try:
        network.eval()
        # The input needs a gradient so the graph is built through the frozen backbone.
        batch = image.unsqueeze(0).clone().requires_grad_(True)
        score = network(batch)[0, class_index]
        network.zero_grad()
        score.backward()
    finally:
        handle.remove()
    activation = activations_to_grid(captured["activation"].detach(), prefix_tokens)
    gradient = activations_to_grid(captured["gradient"].detach(), prefix_tokens)
    channel_weights = gradient.mean(dim=(2, 3), keepdim=True)
    cam = functional.relu((channel_weights * activation).sum(dim=1, keepdim=True))
    cam = functional.interpolate(cam, size=image.shape[1:], mode="bilinear", align_corners=False)
    cam = cam[0, 0]
    cam = cam - cam.min()
    if cam.max() > 0:
        cam = cam / cam.max()
    return cam.numpy()


def feature_groups() -> list[tuple[str, slice]]:
    """Name and column range of each part of the B2 feature vector, in its order."""
    sizes = [
        ("hue", HUE_BINS),
        ("saturation", SATURATION_BINS),
        ("brightness", VALUE_BINS),
        *[
            (f"texture (LBP radius {radius})", points + 2)
            for points, radius in LOCAL_BINARY_PATTERNS
        ],
    ]
    groups, start = [], 0
    for name, size in sizes:
        groups.append((name, slice(start, start + size)))
        start += size
    return groups


def forest_shap_importance(features: np.ndarray, genus_classes: np.ndarray) -> pd.DataFrame:
    """Mean |SHAP value| per feature group and genus class for a B2 forest fitted on the data.

    SHAP's TreeExplainer is exact for tree ensembles; summing a group's columns shows whether
    colour or texture drives each genus.
    """
    import shap
    from sklearn.ensemble import RandomForestClassifier

    forest = RandomForestClassifier(
        n_estimators=FOREST_TREES, class_weight="balanced", random_state=FOREST_SEED, n_jobs=-1
    )
    forest.fit(features, genus_classes)
    # (images, features, classes) for multi-class forests in shap >= 0.45.
    values = np.asarray(shap.TreeExplainer(forest).shap_values(features))
    absolute = np.abs(values).mean(axis=0)  # (features, classes)
    groups = feature_groups()
    if sum(group.stop - group.start for _, group in groups) != absolute.shape[0]:
        raise ValueError("B2 feature layout and feature_groups() disagree")
    table = pd.DataFrame(
        {name: absolute[columns].sum(axis=0) for name, columns in groups},
        index=pd.Index(forest.classes_, name="genus_class"),
    )
    return table


def load_run_config(run_directory: Path):
    """The resolved Hydra config a training run saved in .hydra/config.yaml."""
    from omegaconf import OmegaConf

    path = run_directory / ".hydra" / "config.yaml"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; is {run_directory} a training run?")
    return OmegaConf.load(path)


def fold_image_network(run_directory: Path, fold: int) -> tuple[nn.Module, nn.Module, int, list]:
    """(image network, Grad-CAM target layer, prefix tokens, classes) of one fold's best model."""
    import hydra
    from omegaconf import open_dict

    from treewatch.features import create_backbone
    from treewatch.training.modules import FineTuneClassifierModule

    config = load_run_config(run_directory)
    with open_dict(config):
        config.fold = fold
        config.data.fold = fold
    datamodule = hydra.utils.instantiate(config.data)
    datamodule.setup("fit")
    model = hydra.utils.instantiate(config.model, **datamodule.model_arguments())
    checkpoint = run_directory / f"fold_{fold}" / "checkpoints" / "best.ckpt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state["state_dict"])
    if isinstance(model, FineTuneClassifierModule):
        network, backbone = model, model.backbone
    else:
        backbone = create_backbone(config.backbone)
        network = EmbeddingHeadNetwork(
            backbone, datamodule.feature_mean, datamodule.feature_std, model.head
        )
    if hasattr(backbone, "blocks"):
        # The head reads only the CLS token, which the last block's patch outputs never reach,
        # so their gradient is zero. The last block's first norm feeds the attention that forms
        # the CLS token, so its patch tokens carry the gradient (as in pytorch-grad-cam for ViT).
        target_layer = backbone.blocks[-1].norm1
        prefix_tokens = int(backbone.num_prefix_tokens)
    else:
        target_layer, prefix_tokens = backbone.layer4, 0
    return network.eval(), target_layer, prefix_tokens, datamodule.classes

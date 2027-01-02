"""Save the evaluated model for prediction: refit it exactly, check it, export it to ONNX.

`uv run python -m treewatch.training.export_model experiment=s1_best` repeats the refit of the
single test evaluation (same data, epochs and seed, deterministic) and stops unless its
per-epoch training loss equals the logged refit, so the saved model is the evaluated one. The
test split is never predicted here. Writes runs/deploy/<experiment>/: head.pt, model.onnx and
model_card.json.
"""

import hashlib
import json
import logging
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig
from torch import nn

from treewatch.features import BACKBONES, backbone_data_config, create_backbone
from treewatch.inference import HEAD_FILE, MODEL_CARD_FILE, ONNX_FILE
from treewatch.training.final_test import (
    FINAL_TEST_DIRECTORY,
    REFIT_LOG_NAME,
    previous_final_tests,
    refit_final_model,
)
from treewatch.training.modules import build_head

TRAINING_LOSS_COLUMN = "train/loss"
SAME_LOSS_TOLERANCE = 1e-6
ONNX_INPUT_NAME = "image"
ONNX_OUTPUT_NAME = "logits"


class StandardisedHead(nn.Module):
    """Standardise embeddings with the training statistics, then the genus head."""

    def __init__(
        self,
        feature_mean: np.ndarray,
        feature_std: np.ndarray,
        class_count: int,
        hidden_dimension: int | None,
    ) -> None:
        super().__init__()
        self.register_buffer("feature_mean", torch.as_tensor(feature_mean, dtype=torch.float32))
        self.register_buffer("feature_std", torch.as_tensor(feature_std, dtype=torch.float32))
        # Dropout is inactive at inference, so its rate does not matter for the saved head.
        self.head = build_head(len(feature_mean), class_count, hidden_dimension, dropout=0.0)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        return self.head((embeddings - self.feature_mean) / self.feature_std)


class DeployedClassifier(nn.Module):
    """Image in, genus logits out: frozen backbone, then the standardised head."""

    def __init__(self, backbone: nn.Module, head: StandardisedHead) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(images))


def same_training_curve(new: pd.DataFrame, logged: pd.DataFrame) -> float:
    """Largest per-epoch difference in training loss; raises if the curves differ."""
    new_loss = new.dropna(subset=[TRAINING_LOSS_COLUMN]).set_index("epoch")[TRAINING_LOSS_COLUMN]
    logged_loss = logged.dropna(subset=[TRAINING_LOSS_COLUMN]).set_index("epoch")[
        TRAINING_LOSS_COLUMN
    ]
    if list(new_loss.index) != list(logged_loss.index):
        raise ValueError(
            f"refit ran epochs {list(new_loss.index)}, "
            f"the evaluated refit {list(logged_loss.index)}"
        )
    difference = float(np.abs(new_loss.to_numpy() - logged_loss.to_numpy()).max())
    if difference > SAME_LOSS_TOLERANCE:
        raise ValueError(
            f"training loss differs from the evaluated refit by {difference:.2e}: "
            "this would not be the evaluated model"
        )
    return difference


def standardised_head_of(refit_model, datamodule) -> StandardisedHead:
    """Copy the trained head and the training feature statistics into one module."""
    head = StandardisedHead(
        datamodule.feature_mean,
        datamodule.feature_std,
        len(datamodule.classes),
        refit_model.hparams.hidden_dimension,
    )
    head.head.load_state_dict(refit_model.head.state_dict())
    return head.eval()


def export_onnx(module: nn.Module, path: Path, image_size: int) -> None:
    """Export with a dynamic batch axis, so one photo or many can be predicted at once."""
    module.eval()
    # The ONNX graph optimisers log every merged weight and rewrite at INFO level.
    for logger_name in ["onnx_ir", "onnxscript"]:
        logging.getLogger(logger_name).setLevel(logging.WARNING)
    example = torch.zeros(2, 3, image_size, image_size)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        module,
        (example,),
        str(path),
        input_names=[ONNX_INPUT_NAME],
        output_names=[ONNX_OUTPUT_NAME],
        dynamic_shapes={"images": {0: torch.export.Dim("batch")}},
        dynamo=True,
        # One self-contained file (about 90 MB, far below ONNX's 2 GB limit) for the release.
        external_data=False,
        # The exporter's progress messages contain emoji that a Windows console cannot print.
        verbose=False,
    )


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def preprocessing_settings(backbone: str) -> dict:
    config = backbone_data_config(backbone)
    if config["crop_pct"] != 1.0 or config["interpolation"] != "bicubic":
        raise ValueError(f"inference.preprocess assumes crop_pct 1.0 and bicubic, got {config}")
    return {
        "image_size": config["input_size"][-1],
        "mean": list(config["mean"]),
        "std": list(config["std"]),
        "interpolation": config["interpolation"],
        "resize": "shorter side to image_size, then centre crop",
    }


def load_deployed_module(model_directory: Path, card: dict) -> DeployedClassifier:
    """The PyTorch model from head.pt and the pretrained backbone named in the card."""
    saved = torch.load(model_directory / HEAD_FILE, map_location="cpu", weights_only=True)
    head = StandardisedHead(
        saved["feature_mean"].numpy(),
        saved["feature_std"].numpy(),
        len(card["classes"]),
        card["hidden_dimension"],
    )
    head.load_state_dict(saved)
    return DeployedClassifier(create_backbone(card["backbone"]), head.eval()).eval()


def test_result_of(final_test_run: Path) -> dict:
    """The evaluated model's per-tree test result, for the model card."""
    metrics = pd.read_csv(final_test_run / "metrics.csv")
    per_tree = metrics[metrics["task"] == "genus"].set_index("metric")
    row = per_tree.loc["macro_f1"]
    correct_trees = round(float(per_tree.loc["accuracy", "value"]) * int(row["trees"]))
    return {
        "metric": "genus macro-F1 per tree, test split, evaluated once",
        "value": round(float(row["value"]), 3),
        "ci_95": [round(float(row["ci_low"]), 3), round(float(row["ci_high"]), 3)],
        "trees": int(row["trees"]),
        "correct_trees": correct_trees,
        "run": final_test_run.as_posix(),
    }


def export_model(cfg: DictConfig) -> dict:
    final_tests = previous_final_tests()
    if not final_tests:
        raise SystemExit(f"no evaluated refit under {FINAL_TEST_DIRECTORY}: nothing to reproduce")
    evaluated_run = final_tests[-1].parent
    output_directory = Path(cfg.paths.output_dir)
    refit = refit_final_model(cfg, output_directory)
    difference = same_training_curve(
        pd.read_csv(output_directory / REFIT_LOG_NAME / "metrics.csv"),
        pd.read_csv(evaluated_run / REFIT_LOG_NAME / "metrics.csv"),
    )
    print(f"training loss matches the evaluated refit (largest difference {difference:.1e})")

    backbone = cfg.backbone
    head = standardised_head_of(refit.model, refit.datamodule)
    torch.save(head.state_dict(), output_directory / HEAD_FILE)
    deployed = DeployedClassifier(create_backbone(backbone), head).eval()
    preprocessing = preprocessing_settings(backbone)
    export_onnx(deployed, output_directory / ONNX_FILE, preprocessing["image_size"])

    card = {
        "name": cfg.display_name,
        "experiment": cfg.experiment_name,
        "backbone": backbone,
        "timm_model": BACKBONES[backbone].timm_model,
        "hidden_dimension": refit.model.hparams.hidden_dimension,
        "classes": list(refit.datamodule.classes),
        "preprocessing": preprocessing,
        "output": "logits; softmax per photo, then the mean over a tree's photos",
        "trained_on": "every development tree (cross-validation and owner-genus trees)",
        "source_run": refit.source_run.as_posix(),
        "epochs": refit.epochs,
        "seed": cfg.seed,
        "training_loss_difference_to_evaluated_refit": difference,
        "test_result": test_result_of(evaluated_run),
        "files": {name: sha256_of(output_directory / name) for name in [HEAD_FILE, ONNX_FILE]},
    }
    (output_directory / MODEL_CARD_FILE).write_text(
        json.dumps(card, indent=2) + "\n", encoding="utf-8"
    )
    return card


@hydra.main(version_base="1.3", config_path="../../../configs", config_name="export_model")
def main(cfg: DictConfig) -> None:
    """Refit the evaluated configuration, check it is the same model, export it."""
    card = export_model(cfg)
    print(f"wrote {cfg.paths.output_dir}: {', '.join(card['files'])}, {MODEL_CARD_FILE}")


if __name__ == "__main__":
    main()

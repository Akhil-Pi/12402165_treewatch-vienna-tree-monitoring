"""Embeddings from frozen pretrained backbones, cached per backbone.

The backbones are never trained here: each image is embedded once, and the small heads in
treewatch.training learn on the cached vectors, which keeps training fast on a CPU.
"""

import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from timm.data.constants import (
    IMAGENET_DEFAULT_MEAN,
    IMAGENET_DEFAULT_STD,
    OPENAI_CLIP_MEAN,
    OPENAI_CLIP_STD,
)
from timm.models.vision_transformer import checkpoint_filter_fn

from treewatch.baselines import evaluation_images

# One decoding rule for training and serving; the serving side must not need torch.
from treewatch.inference import load_image
from treewatch.splits import SPLIT_TEST


@dataclass(frozen=True)
class Backbone:
    """A published vision model, pinned so that everyone embeds with the same weights.

    `timm_model` names the architecture and, without a repository, also the weights. With a
    repository the weights come from that Hugging Face file at that exact revision.
    output_dimension 0 means the pooled features, without any output layer.
    """

    timm_model: str
    image_size: int = 224
    mean: tuple[float, float, float] = IMAGENET_DEFAULT_MEAN
    std: tuple[float, float, float] = IMAGENET_DEFAULT_STD
    licence: str = "Apache-2.0"
    repository: str | None = None
    revision: str | None = None
    weights_file: str | None = None
    output_dimension: int = 0


DINOV2_BASE = Backbone("vit_base_patch14_reg4_dinov2.lvd142m")
# The same network as DINOV2_BASE, trained further on photos of 7,806 plant species.
PLANTCLEF_BASE = replace(
    DINOV2_BASE,
    repository="PlantNet/vit_base_patch14_reg4_dinov2_lvd142m.pc24_all",
    revision="b737c40be018b286389b36ce8e270d0a9432a1d9",
    weights_file="model.safetensors",
)
# DINOv2 is a ViT with patches of 14 px, so 224 and 448 px are both whole numbers of patches;
# 224 keeps it fast on a CPU.
BACKBONES = {
    "resnet50": Backbone("resnet50.a1_in1k"),
    "dinov2_small": Backbone("vit_small_patch14_dinov2.lvd142m"),
    "dinov2_base": DINOV2_BASE,
    "plantclef_base": PLANTCLEF_BASE,
    "bioclip2": Backbone(
        "vit_large_patch14_clip_224",
        mean=OPENAI_CLIP_MEAN,
        std=OPENAI_CLIP_STD,
        licence="MIT",
        repository="imageomics/bioclip-2",
        revision="2957b322090f9cb17ae72c71981c7218a28d81e0",
        weights_file="open_clip_model.safetensors",
        # Its output layer maps into the space shared by pictures and species names.
        output_dimension=768,
    ),
    "dinov2_base_448": replace(DINOV2_BASE, image_size=448),
    "plantclef_base_448": replace(PLANTCLEF_BASE, image_size=448),
}
# What `treewatch embed` does without --backbone; the others are large downloads.
DEFAULT_BACKBONES = ("resnet50", "dinov2_small")
EMBEDDING_BATCH_SIZE = 16
SPEED_REPEATS = 5
BYTES_PER_WEIGHT = 4
FEATURE_DIRECTORY = Path("data/interim/features")


def cache_path(backbone: str, feature_directory: Path = FEATURE_DIRECTORY) -> Path:
    return feature_directory / backbone / "embeddings.parquet"


def backbone_settings(backbone: str) -> Backbone:
    if backbone not in BACKBONES:
        raise ValueError(f"unknown backbone '{backbone}'; use one of {sorted(BACKBONES)}")
    return BACKBONES[backbone]


def create_backbone(backbone: str, pretrained: bool = True) -> torch.nn.Module:
    """A frozen feature extractor without a classification layer, in eval mode."""
    settings = backbone_settings(backbone)
    # Only DINOv2 was published at another size (518 px) than the one it runs at here.
    keyword_arguments = {"img_size": settings.image_size} if "dinov2" in settings.timm_model else {}
    model = timm.create_model(
        settings.timm_model,
        pretrained=pretrained and settings.repository is None,
        num_classes=settings.output_dimension,
        **keyword_arguments,
    )
    if pretrained and settings.repository is not None:
        path = hf_hub_download(
            settings.repository, settings.weights_file, revision=settings.revision
        )
        # strict: a weight that is missing or left over means the wrong architecture.
        model.load_state_dict(convert_published_weights(model, load_file(path)), strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    return model


def convert_published_weights(
    model: torch.nn.Module, weights: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """Rename a published file's weights to timm's names and fit them to the model's image size.

    Keeps the picture side of an OpenCLIP file and drops the species classifier of a timm file,
    so the result loads with strict=True or fails.
    """
    if any(name.startswith("visual.") for name in weights):
        weights = {name: value for name, value in weights.items() if name.startswith("visual.")}
    else:
        weights = {name: value for name, value in weights.items() if not name.startswith("head.")}
    return checkpoint_filter_fn(weights, model)


def backbone_data_config(backbone: str) -> dict:
    """Preprocessing of a backbone: resize, centre crop and normalise, at the size it runs at.

    The size is set explicitly: DINOv2's pretrained config says 518 px.
    """
    settings = backbone_settings(backbone)
    pretrained_config = timm.models.get_pretrained_cfg(settings.timm_model).to_dict()
    config = timm.data.resolve_data_config(pretrained_cfg=pretrained_config)
    config["input_size"] = (3, settings.image_size, settings.image_size)
    config["mean"] = settings.mean
    config["std"] = settings.std
    return config


def evaluation_transform(backbone: str):
    """Deterministic preprocessing, for embedding, validation and prediction."""
    return timm.data.create_transform(**backbone_data_config(backbone), is_training=False)


# Fine-tuning augmentation (L08). Scale 0.6 keeps most of the tree in every crop; colour
# jitter is mild because bark and leaf colour carry genus information.
CROP_SCALE = (0.6, 1.0)
HORIZONTAL_FLIP_PROBABILITY = 0.5
COLOUR_JITTER = 0.2


def training_transform(backbone: str):
    """Random resized crop, horizontal flip and colour jitter; no vertical flip."""
    config = backbone_data_config(backbone)
    return timm.data.create_transform(
        input_size=config["input_size"],
        is_training=True,
        scale=CROP_SCALE,
        hflip=HORIZONTAL_FLIP_PROBABILITY,
        vflip=0.0,
        color_jitter=COLOUR_JITTER,
        auto_augment=None,
        re_prob=0.0,
        interpolation=config["interpolation"],
        mean=config["mean"],
        std=config["std"],
    )


def embed_images(
    model: torch.nn.Module,
    image_paths: list[str],
    backbone: str,
    batch_size: int = EMBEDDING_BATCH_SIZE,
) -> np.ndarray:
    """One embedding row per image path."""
    transform = evaluation_transform(backbone)
    rows = []
    with torch.no_grad():
        for start in range(0, len(image_paths), batch_size):
            batch = torch.stack(
                [
                    transform(load_image(Path(path)))
                    for path in image_paths[start : start + batch_size]
                ]
            )
            rows.append(model(batch).numpy())
    return np.concatenate(rows) if rows else np.empty((0, 0), dtype=np.float32)


def images_to_embed(
    samples: pd.DataFrame, include_test: bool, photos_only: bool = False
) -> list[str]:
    """Image paths of the samples; test images only when asked (final evaluation)."""
    if not include_test:
        samples = samples[samples["split"] != SPLIT_TEST]
    if photos_only:
        samples = evaluation_images(samples)
    return list(dict.fromkeys(samples["image_path"]))


def update_embedding_cache(
    model: torch.nn.Module, image_paths: list[str], path: Path, backbone: str
) -> tuple[pd.DataFrame, int]:
    """Embed the paths missing from the cache and save it; returns (cache, newly embedded)."""
    cache = pd.read_parquet(path) if path.exists() else pd.DataFrame()
    missing = [image for image in image_paths if image not in cache.index]
    if missing:
        embeddings = embed_images(model, missing, backbone)
        new_rows = pd.DataFrame(
            embeddings,
            index=pd.Index(missing, name="image_path"),
            columns=[f"dimension_{index}" for index in range(embeddings.shape[1])],
        )
        cache = pd.concat([cache, new_rows])
        path.parent.mkdir(parents=True, exist_ok=True)
        cache.to_parquet(path)
    return cache, len(missing)


def describe_backbone(model: torch.nn.Module, backbone: str) -> dict:
    """What a model costs: its size and the time for one photo on this computer."""
    settings = backbone_settings(backbone)
    photo = torch.zeros(1, 3, settings.image_size, settings.image_size)
    seconds = []
    with torch.no_grad():
        dimensions = model(photo).shape[1]  # also a warm-up, which is slower
        for _ in range(SPEED_REPEATS):
            start = time.perf_counter()
            model(photo)
            seconds.append(time.perf_counter() - start)
    weights = sum(parameter.numel() for parameter in model.parameters())
    return {
        "backbone": backbone,
        "timm_model": settings.timm_model,
        "weights": settings.repository or settings.timm_model,
        "licence": settings.licence,
        "image_size": settings.image_size,
        "dimensions": dimensions,
        "megabytes": round(weights * BYTES_PER_WEIGHT / 1e6),
        "seconds_per_photo": round(float(np.median(seconds)), 3),
    }


def description_path(backbone: str, feature_directory: Path = FEATURE_DIRECTORY) -> Path:
    return feature_directory / backbone / "model.json"


def read_embeddings(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run treewatch embed first")
    return pd.read_parquet(path)

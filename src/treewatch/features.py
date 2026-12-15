"""Embeddings from frozen pretrained backbones, cached per backbone.

The backbones are never trained here: each image is embedded once, and the small heads in
treewatch.training learn on the cached vectors, which keeps training fast on a CPU.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image, ImageOps

from treewatch.splits import SPLIT_TEST

# Name -> (timm model, image size in pixels). DINOv2 is a ViT (patch 14); 224 px keeps it
# fast on a CPU while staying a multiple of the patch size.
BACKBONES = {
    "resnet50": ("resnet50.a1_in1k", 224),
    "dinov2_small": ("vit_small_patch14_dinov2.lvd142m", 224),
}
EMBEDDING_BATCH_SIZE = 16
FEATURE_DIRECTORY = Path("data/interim/features")


def cache_path(backbone: str, feature_directory: Path = FEATURE_DIRECTORY) -> Path:
    return feature_directory / backbone / "embeddings.parquet"


def create_backbone(backbone: str, pretrained: bool = True) -> torch.nn.Module:
    """A frozen feature extractor without its classification layer, in eval mode."""
    if backbone not in BACKBONES:
        raise ValueError(f"unknown backbone '{backbone}'; use one of {sorted(BACKBONES)}")
    model_name, image_size = BACKBONES[backbone]
    keyword_arguments = {"img_size": image_size} if "dinov2" in model_name else {}
    model = timm.create_model(model_name, pretrained=pretrained, num_classes=0, **keyword_arguments)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    return model


def image_transform(model: torch.nn.Module, image_size: int):
    """The model's own evaluation preprocessing (resize, centre crop, normalise) at image_size.

    The size is set explicitly: DINOv2's pretrained config says 518 px even when the model
    was created for 224 px.
    """
    config = timm.data.resolve_data_config({}, model=model)
    config["input_size"] = (3, image_size, image_size)
    return timm.data.create_transform(**config, is_training=False)


def backbone_data_config(backbone: str) -> dict:
    """Preprocessing settings from the backbone's pretrained config, at the size it runs at."""
    if backbone not in BACKBONES:
        raise ValueError(f"unknown backbone '{backbone}'; use one of {sorted(BACKBONES)}")
    model_name, image_size = BACKBONES[backbone]
    pretrained_config = timm.models.get_pretrained_cfg(model_name).to_dict()
    config = timm.data.resolve_data_config(pretrained_cfg=pretrained_config)
    config["input_size"] = (3, image_size, image_size)
    return config


def evaluation_transform(backbone: str):
    """Deterministic preprocessing, the same as `image_transform` gives for the created model."""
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


def load_image(path: Path) -> Image.Image:
    """RGB image turned upright by its EXIF orientation, as the phone showed it."""
    with Image.open(path) as image:
        # Decode at reduced size first: the 4000 px photos are cut to 224 px anyway.
        image.draft("RGB", (1024, 1024))
        return ImageOps.exif_transpose(image).convert("RGB")


def embed_images(
    model: torch.nn.Module,
    image_paths: list[str],
    image_size: int,
    batch_size: int = EMBEDDING_BATCH_SIZE,
) -> np.ndarray:
    """One embedding row per image path."""
    transform = image_transform(model, image_size)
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


def images_to_embed(samples: pd.DataFrame, include_test: bool) -> list[str]:
    """Image paths of the samples; test images only when asked (final evaluation)."""
    if not include_test:
        samples = samples[samples["split"] != SPLIT_TEST]
    return list(dict.fromkeys(samples["image_path"]))


def update_embedding_cache(
    model: torch.nn.Module, image_paths: list[str], path: Path, image_size: int
) -> tuple[pd.DataFrame, int]:
    """Embed the paths missing from the cache and save it; returns (cache, newly embedded)."""
    cache = pd.read_parquet(path) if path.exists() else pd.DataFrame()
    missing = [image for image in image_paths if image not in cache.index]
    if missing:
        embeddings = embed_images(model, missing, image_size)
        new_rows = pd.DataFrame(
            embeddings,
            index=pd.Index(missing, name="image_path"),
            columns=[f"dimension_{index}" for index in range(embeddings.shape[1])],
        )
        cache = pd.concat([cache, new_rows])
        path.parent.mkdir(parents=True, exist_ok=True)
        cache.to_parquet(path)
    return cache, len(missing)


def read_embeddings(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run treewatch embed first")
    return pd.read_parquet(path)

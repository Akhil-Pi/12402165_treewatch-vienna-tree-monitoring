import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from timm.models.vision_transformer import VisionTransformer

from treewatch.features import (
    BACKBONES,
    convert_published_weights,
    create_backbone,
    describe_backbone,
    evaluation_transform,
    images_to_embed,
    load_image,
    update_embedding_cache,
)


@pytest.fixture(scope="module")
def untrained_resnet():
    # Random weights: the test checks the plumbing, not the pretrained download.
    return create_backbone("resnet50", pretrained=False)


def write_images(directory, count):
    paths = []
    for index in range(count):
        path = directory / f"image_{index}.jpg"
        Image.fromarray(np.full((120, 80, 3), index * 40, dtype=np.uint8)).save(path)
        paths.append(str(path))
    return paths


def test_unknown_backbone_fails_loudly():
    with pytest.raises(ValueError, match="unknown backbone"):
        create_backbone("vgg_huge", pretrained=False)


def test_backbone_is_frozen(untrained_resnet):
    assert not any(parameter.requires_grad for parameter in untrained_resnet.parameters())


def test_embeddings_are_cached_and_reused(tmp_path, untrained_resnet):
    paths = write_images(tmp_path, 3)
    cache_file = tmp_path / "features" / "embeddings.parquet"
    cache, embedded = update_embedding_cache(untrained_resnet, paths[:2], cache_file, "resnet50")
    assert embedded == 2
    assert cache.shape == (2, 2048)
    cache, embedded = update_embedding_cache(untrained_resnet, paths, cache_file, "resnet50")
    assert embedded == 1
    assert list(cache.index) == paths


def test_exif_orientation_is_applied(tmp_path):
    path = tmp_path / "rotated.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6  # "rotate 90 degrees clockwise to display"
    Image.new("RGB", (40, 20)).save(path, exif=exif)
    assert load_image(path).size == (20, 40)


def test_test_images_are_skipped_unless_asked():
    samples = pd.DataFrame(
        {"image_path": ["a.jpg", "b.jpg", "a.jpg"], "split": ["cv", "test", "cv"]}
    )
    assert images_to_embed(samples, include_test=False) == ["a.jpg"]
    assert images_to_embed(samples, include_test=True) == ["a.jpg", "b.jpg"]


def test_dinov2_runs_at_the_configured_size(tmp_path):
    model = create_backbone("dinov2_small", pretrained=False)
    cache, _ = update_embedding_cache(
        model, write_images(tmp_path, 1), tmp_path / "embeddings.parquet", "dinov2_small"
    )
    assert cache.shape == (1, 384)


IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
CLIP = ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))


@pytest.mark.parametrize(
    ("backbone", "timm_model"),
    [("resnet50", "resnet50.a1_in1k"), ("dinov2_small", "vit_small_patch14_dinov2.lvd142m")],
)
def test_existing_backbones_keep_name_size_and_preprocessing(backbone, timm_model):
    """The cached embeddings and the exported demo model depend on these."""
    assert BACKBONES[backbone].timm_model == timm_model
    white = evaluation_transform(backbone)(Image.new("RGB", (300, 400), "white"))
    assert white.shape == (3, 224, 224)
    expected = [(1 - mean) / std for mean, std in zip(*IMAGENET, strict=True)]
    np.testing.assert_allclose(white[:, 100, 100], expected, rtol=1e-5)


@pytest.mark.parametrize(
    ("backbone", "size", "normalisation"),
    [
        ("dinov2_base", 224, IMAGENET),
        ("plantclef_base", 224, IMAGENET),
        ("bioclip2", 224, CLIP),
        ("dinov2_base_448", 448, IMAGENET),
        ("plantclef_base_448", 448, IMAGENET),
    ],
)
def test_each_backbone_uses_its_own_normalisation(backbone, size, normalisation):
    white = evaluation_transform(backbone)(Image.new("RGB", (600, 500), "white"))
    assert white.shape == (3, size, size)
    expected = [(1 - mean) / std for mean, std in zip(*normalisation, strict=True)]
    np.testing.assert_allclose(white[:, 100, 100], expected, rtol=1e-5)


WIDTH, OUTPUT_DIMENSION = 16, 6


def tiny_vision_transformer(**options) -> VisionTransformer:
    return VisionTransformer(
        img_size=28, patch_size=14, embed_dim=WIDTH, depth=1, num_heads=2, **options
    )


def tiny_open_clip_weights() -> dict[str, torch.Tensor]:
    """The names and shapes of an OpenCLIP file, picture side and text side, in miniature."""
    block = "visual.transformer.resblocks.0."
    shapes = {
        "visual.class_embedding": (WIDTH,),
        "visual.positional_embedding": (5, WIDTH),
        "visual.proj": (WIDTH, OUTPUT_DIMENSION),
        "visual.conv1.weight": (WIDTH, 3, 14, 14),
        block + "attn.in_proj_weight": (3 * WIDTH, WIDTH),
        block + "attn.in_proj_bias": (3 * WIDTH,),
        block + "attn.out_proj.weight": (WIDTH, WIDTH),
        block + "attn.out_proj.bias": (WIDTH,),
        block + "mlp.c_fc.weight": (4 * WIDTH, WIDTH),
        block + "mlp.c_fc.bias": (4 * WIDTH,),
        block + "mlp.c_proj.weight": (WIDTH, 4 * WIDTH),
        block + "mlp.c_proj.bias": (WIDTH,),
        "token_embedding.weight": (100, 8),
        "text_projection": (8, OUTPUT_DIMENSION),
        "logit_scale": (),
    }
    for norm in ("visual.ln_pre", "visual.ln_post", block + "ln_1", block + "ln_2"):
        shapes |= {f"{norm}.weight": (WIDTH,), f"{norm}.bias": (WIDTH,)}
    generator = torch.Generator().manual_seed(0)
    return {name: torch.randn(shape, generator=generator) for name, shape in shapes.items()}


def test_open_clip_weights_convert_without_missing_keys():
    model = tiny_vision_transformer(
        pre_norm=True, num_classes=OUTPUT_DIMENSION, norm_layer=torch.nn.LayerNorm
    )
    weights = tiny_open_clip_weights()
    model.load_state_dict(convert_published_weights(model, weights), strict=True)
    # The projection to the shared picture and text space is the output layer.
    torch.testing.assert_close(model.head.weight, weights["visual.proj"].T)
    assert not model.head.bias.any()
    assert model(torch.zeros(1, 3, 28, 28)).shape == (1, OUTPUT_DIMENSION)


def test_incomplete_open_clip_weights_fail_loudly():
    model = tiny_vision_transformer(
        pre_norm=True, num_classes=OUTPUT_DIMENSION, norm_layer=torch.nn.LayerNorm
    )
    weights = tiny_open_clip_weights()
    del weights["visual.ln_post.weight"]
    with pytest.raises(RuntimeError, match="norm.weight"):
        model.load_state_dict(convert_published_weights(model, weights), strict=True)


def test_species_classifier_of_a_plant_model_is_dropped():
    trained = tiny_vision_transformer(num_classes=50)
    model = tiny_vision_transformer(num_classes=0)
    model.load_state_dict(convert_published_weights(model, trained.state_dict()), strict=True)
    image = torch.randn(1, 3, 28, 28)
    expected = trained.forward_head(trained.forward_features(image), pre_logits=True)
    torch.testing.assert_close(model(image), expected)


def test_backbone_description_has_size_and_speed(untrained_resnet):
    description = describe_backbone(untrained_resnet, "resnet50")
    assert description["timm_model"] == "resnet50.a1_in1k"
    assert description["image_size"] == 224 and description["dimensions"] == 2048
    # ResNet-50 without its classifier has 23.5 million weights of 4 bytes.
    assert description["megabytes"] == pytest.approx(94, abs=1)
    assert description["seconds_per_photo"] > 0

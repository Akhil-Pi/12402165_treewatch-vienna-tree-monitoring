import numpy as np
import pandas as pd
import pytest
from PIL import Image

from treewatch.features import (
    create_backbone,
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
    cache, embedded = update_embedding_cache(untrained_resnet, paths[:2], cache_file, 224)
    assert embedded == 2
    assert cache.shape == (2, 2048)
    cache, embedded = update_embedding_cache(untrained_resnet, paths, cache_file, 224)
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
        model, write_images(tmp_path, 1), tmp_path / "embeddings.parquet", 224
    )
    assert cache.shape == (1, 384)

"""Genus prediction for one tree from its photos, with the exported model.

Plain numpy and PIL with onnxruntime, so a demo can run without PyTorch. The PyTorch backend
gives the same numbers from `head.pt` and is used to check the ONNX export.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

MODEL_CARD_FILE = "model_card.json"
ONNX_FILE = "model.onnx"
QUANTIZED_ONNX_FILE = "model_int8.onnx"
HEAD_FILE = "head.pt"
TOP_COUNT = 3
# Decode large photos at reduced size first: the 4000 px photos are cut to 224 px anyway.
DRAFT_SIZE_PIXELS = (1024, 1024)


def load_image(path: Path) -> Image.Image:
    """RGB image turned upright by its EXIF orientation, as the phone showed it."""
    with Image.open(path) as image:
        image.draft("RGB", DRAFT_SIZE_PIXELS)
        return ImageOps.exif_transpose(image).convert("RGB")


@dataclass(frozen=True)
class Preprocessing:
    """Resize the shorter side, centre crop, scale to [0, 1], normalise per channel."""

    image_size: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]


def preprocess(image: Image.Image, preprocessing: Preprocessing) -> np.ndarray:
    """(3, size, size) float32, matching timm's evaluation transform at crop_pct 1.0."""
    size = preprocessing.image_size
    width, height = image.size
    # Same rounding as torchvision's Resize(int): the longer side is truncated.
    if width <= height:
        new_size = (size, int(size * height / width))
    else:
        new_size = (int(size * width / height), size)
    resized = image.resize(new_size, Image.Resampling.BICUBIC)
    left = int(round((new_size[0] - size) / 2.0))
    top = int(round((new_size[1] - size) / 2.0))
    cropped = resized.crop((left, top, left + size, top + size))
    pixels = np.asarray(cropped, dtype=np.float32) / 255.0
    normalised = (pixels - np.array(preprocessing.mean, np.float32)) / np.array(
        preprocessing.std, np.float32
    )
    return normalised.transpose(2, 0, 1).astype(np.float32)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def read_model_card(model_directory: Path) -> dict:
    card = json.loads((model_directory / MODEL_CARD_FILE).read_text(encoding="utf-8"))
    for key in ["classes", "preprocessing", "backbone"]:
        if key not in card:
            raise KeyError(f"{MODEL_CARD_FILE} has no '{key}'")
    return card


def preprocessing_of(card: dict) -> Preprocessing:
    settings = card["preprocessing"]
    return Preprocessing(settings["image_size"], tuple(settings["mean"]), tuple(settings["std"]))


class OnnxBackend:
    """Logits from an ONNX file with onnxruntime on the CPU."""

    def __init__(self, onnx_path: Path) -> None:
        import onnxruntime

        self.session = onnxruntime.InferenceSession(
            str(onnx_path), providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name

    def logits(self, images: np.ndarray) -> np.ndarray:
        return self.session.run(None, {self.input_name: images})[0]


class TorchBackend:
    """Logits from the PyTorch backbone and the saved head (needs the training extras)."""

    def __init__(self, model_directory: Path, card: dict) -> None:
        from treewatch.training.export_model import load_deployed_module

        self.module = load_deployed_module(model_directory, card)

    def logits(self, images: np.ndarray) -> np.ndarray:
        import torch

        with torch.no_grad():
            return self.module(torch.from_numpy(images)).numpy()


def top_classes(probabilities: np.ndarray, classes: list[str], count: int = TOP_COUNT):
    order = np.argsort(probabilities)[::-1][:count]
    return [(classes[index], float(probabilities[index])) for index in order]


class TreePredictor:
    """Genus of one tree: the mean of the class probabilities over its photos."""

    def __init__(self, model_directory: Path, backend: str = "onnx", onnx_file: str = ONNX_FILE):
        self.card = read_model_card(model_directory)
        self.classes = list(self.card["classes"])
        self.preprocessing = preprocessing_of(self.card)
        if backend == "onnx":
            self.backend = OnnxBackend(model_directory / onnx_file)
        elif backend == "torch":
            self.backend = TorchBackend(model_directory, self.card)
        else:
            raise ValueError(f"unknown backend '{backend}'; use onnx or torch")

    def image_batch(self, image_paths: list[Path]) -> np.ndarray:
        return np.stack([preprocess(load_image(path), self.preprocessing) for path in image_paths])

    def probabilities(self, image_paths: list[Path]) -> np.ndarray:
        """(images, classes) probabilities."""
        if not image_paths:
            raise ValueError("no photos given")
        return softmax(self.backend.logits(self.image_batch(image_paths)))

    def predict_tree(self, image_paths: list[Path]) -> dict:
        per_image = self.probabilities(image_paths)
        return tree_prediction(per_image, self.classes, image_paths)


def tree_prediction(per_image: np.ndarray, classes: list[str], image_paths: list[Path]) -> dict:
    """Top classes for the tree (mean probabilities) and the top class of each photo."""
    tree = per_image.mean(axis=0)
    return {
        "tree": top_classes(tree, classes),
        "images": [
            {"image": Path(path).as_posix(), "top": top_classes(row, classes, 1)[0]}
            for path, row in zip(image_paths, per_image, strict=True)
        ],
    }


CHECK_PHOTO_COUNT = 50
CHECK_SEED = 0
LATENCY_REPEATS = 20


def development_photo_paths(samples, count: int = CHECK_PHOTO_COUNT) -> list[Path]:
    """A fixed random set of photos of development trees, never of test trees."""
    photos = samples[(samples["image_kind"] == "photo") & (samples["split"] != "test")]
    chosen = photos.sample(n=min(count, len(photos)), random_state=CHECK_SEED)
    return [Path(path) for path in sorted(chosen["image_path"])]


def logit_agreement(reference: np.ndarray, candidate: np.ndarray) -> dict:
    """Largest absolute logit difference and the share of images with the same top class."""
    return {
        "max_abs_logit_difference": float(np.abs(reference - candidate).max()),
        "top1_agreement": float((reference.argmax(axis=1) == candidate.argmax(axis=1)).mean()),
    }


def quantize_int8(onnx_path: Path, quantized_path: Path) -> None:
    """Dynamic int8 quantization of the weights (activations stay float), onnxruntime's default."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(str(onnx_path), str(quantized_path), weight_type=QuantType.QInt8)


def median_latency_milliseconds(
    model_directory: Path, backend: str, onnx_file: str, repeats: int = LATENCY_REPEATS
) -> float:
    """Median time of single-photo runs, after one warm-up run (preprocessing excluded)."""
    import time

    predictor = TreePredictor(model_directory, backend, onnx_file)
    size = predictor.preprocessing.image_size
    image = np.random.default_rng(CHECK_SEED).random((1, 3, size, size), dtype=np.float32)
    predictor.backend.logits(image)  # the first run allocates memory and plans the graph
    durations = []
    for _ in range(repeats):
        start = time.perf_counter()
        predictor.backend.logits(image)
        durations.append(time.perf_counter() - start)
    return float(np.median(durations) * 1000)


def latency_in_fresh_process(model_directory: Path, backend: str, onnx_file: str) -> float:
    """Latency measured in its own Python process.

    PyTorch's and onnxruntime's idle worker threads keep spinning after a run and slow down
    whichever library runs next in the same process (here up to 40 times), so each variant is
    timed alone, as it would run when served.
    """
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "treewatch.inference",
            str(model_directory),
            backend,
            onnx_file,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(result.stdout.strip().splitlines()[-1])


if __name__ == "__main__":
    import sys

    directory, backend_name, onnx_file_name = sys.argv[1:4]
    print(median_latency_milliseconds(Path(directory), backend_name, onnx_file_name))

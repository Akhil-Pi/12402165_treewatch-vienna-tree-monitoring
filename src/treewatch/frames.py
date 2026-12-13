"""Extract the sharpest frames of each video as extra training images.

Frames are only training data: a tree is evaluated from its photos, so adding frames later
never changes the evaluation set.
"""

from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
import pandas as pd

SAMPLE_INTERVAL_SECONDS = 1.0
MAX_FRAMES_PER_VIDEO = 8
# No absolute threshold: on the real videos (1,133 frames, sharpness 2,100 to 13,400) the
# lowest values were sharp frames with much smooth sky, not blur. Ranking within each video
# (keep the 8 sharpest of about 11) drops the blurriest frames without favouring scenes.
MIN_SHARPNESS = 0.0
# Sharpness is measured on a copy scaled to this width, so the value does not depend on the
# video resolution.
SHARPNESS_WIDTH_PIXELS = 360
JPEG_QUALITY = 92

FRAME_COLUMNS = [
    "frame_id",
    "media_id",
    "frame_index",
    "time_s",
    "sharpness",
    "width",
    "height",
    "relative_path",
]


@dataclass(frozen=True)
class FrameSelectionRules:
    """Which sampled frames are kept."""

    sample_interval_seconds: float = SAMPLE_INTERVAL_SECONDS
    max_frames_per_video: int = MAX_FRAMES_PER_VIDEO
    min_sharpness: float = 0.0


def sharpness(image: np.ndarray) -> float:
    """Variance of the Laplacian of a grey, width-normalised copy (higher is sharper)."""
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    scale = SHARPNESS_WIDTH_PIXELS / grey.shape[1]
    small = cv2.resize(grey, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(small, cv2.CV_64F).var())


def sample_video(path: Path, interval_seconds: float) -> list[tuple[int, float, np.ndarray]]:
    """One (frame_index, time_s, image) per interval; OpenCV applies the rotation metadata."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"cannot open video {path}")
    frames_per_second = capture.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(frames_per_second * interval_seconds))
    samples = []
    frame_index = 0
    # grab() skips decoding, so only the sampled frames are decoded in full.
    while capture.grab():
        if frame_index % step == 0:
            ok, image = capture.retrieve()
            if ok:
                samples.append((frame_index, frame_index / frames_per_second, image))
        frame_index += 1
    capture.release()
    return samples


def select_sharpest(scores: pd.DataFrame, rules: FrameSelectionRules) -> pd.DataFrame:
    """Keep the sharpest frames above the threshold, at most max_frames_per_video, in time order."""
    kept = scores[scores["sharpness"] >= rules.min_sharpness]
    kept = kept.nlargest(rules.max_frames_per_video, "sharpness")
    return kept.sort_values("frame_index")


def extract_frames(
    videos: pd.DataFrame,
    repository_root: Path,
    frame_directory: Path,
    rules: FrameSelectionRules | None = None,
) -> pd.DataFrame:
    """Write the kept frames as JPEG files and return one row per kept frame.

    videos needs media_id and relative_path (relative to the repository root, as in
    media.csv); frame paths are stored as given by frame_directory, with forward slashes.
    """
    rules = rules or FrameSelectionRules()
    rows = []
    for video in videos.itertuples(index=False):
        samples = sample_video(repository_root / video.relative_path, rules.sample_interval_seconds)
        if not samples:
            raise ValueError(f"no frames could be read from {video.relative_path}")
        scores = pd.DataFrame(
            {
                "frame_index": [index for index, _, _ in samples],
                "time_s": [time for _, time, _ in samples],
                "sharpness": [sharpness(image) for _, _, image in samples],
            }
        )
        images = {index: image for index, _, image in samples}
        stem = PurePosixPath(video.media_id).stem
        for frame in select_sharpest(scores, rules).itertuples(index=False):
            image = images[frame.frame_index]
            path = frame_directory / stem / f"{frame.frame_index:05d}.jpg"
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            rows.append(
                {
                    "frame_id": f"{video.media_id}#{frame.frame_index:05d}",
                    "media_id": video.media_id,
                    "frame_index": frame.frame_index,
                    "time_s": round(frame.time_s, 3),
                    "sharpness": round(frame.sharpness, 1),
                    "width": image.shape[1],
                    "height": image.shape[0],
                    "relative_path": path.as_posix(),
                }
            )
    return pd.DataFrame(rows, columns=FRAME_COLUMNS)


def all_frame_sharpness(
    videos: pd.DataFrame, repository_root: Path, interval_seconds: float
) -> pd.DataFrame:
    """Sharpness of every sampled frame, to choose min_sharpness from the real distribution."""
    rows = []
    for video in videos.itertuples(index=False):
        path = repository_root / video.relative_path
        for frame_index, _, image in sample_video(path, interval_seconds):
            rows.append(
                {
                    "media_id": video.media_id,
                    "frame_index": frame_index,
                    "sharpness": sharpness(image),
                }
            )
    return pd.DataFrame(rows)

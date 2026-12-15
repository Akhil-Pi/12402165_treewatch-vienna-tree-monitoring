import cv2
import numpy as np
import pandas as pd
import pytest

from treewatch.reconstruction import (
    go_decision,
    probe_frames,
    scale_free_shape,
    video_motion,
    videos_of_development_trees,
)

FRAMES_PER_SECOND = 10
WIDTH, HEIGHT = 360, 240


def texture(seed: int = 0) -> np.ndarray:
    """Blurred random noise: plenty of corners for optical flow to track."""
    noise = np.random.default_rng(seed).integers(0, 256, (HEIGHT, WIDTH), dtype=np.uint8)
    return cv2.cvtColor(cv2.GaussianBlur(noise, (5, 5), 1.5), cv2.COLOR_GRAY2BGR)


def write_moving_video(path, top_pixels_per_frame: int, bottom_pixels_per_frame: int) -> None:
    """Shift the top and bottom halves sideways at their own speeds, like near and far layers."""
    base = texture()
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), FRAMES_PER_SECOND, (WIDTH, HEIGHT)
    )
    for frame in range(3 * FRAMES_PER_SECOND):
        image = base.copy()
        half = HEIGHT // 2
        image[:half] = np.roll(base[:half], frame * top_pixels_per_frame, axis=1)
        image[half:] = np.roll(base[half:], frame * bottom_pixels_per_frame, axis=1)
        writer.write(image)
    writer.release()


def test_a_pan_has_no_parallax_but_two_layers_do(tmp_path):
    write_moving_video(tmp_path / "pan.avi", 2, 2)
    write_moving_video(tmp_path / "layers.avi", 0, 2)
    pan, layers = video_motion(tmp_path / "pan.avi"), video_motion(tmp_path / "layers.avi")
    assert pan["pairs"] > 0 and layers["pairs"] > 0
    assert pan["parallax"] < 0.005
    assert pan["sideways_motion"] > 0.02  # the whole image moves 10 px per sampled pair
    assert layers["parallax"] > 0.02


def test_probe_frames_keeps_the_sharpest_in_time_order(tmp_path):
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), FRAMES_PER_SECOND, (WIDTH, HEIGHT)
    )
    sharp = texture()
    for frame in range(4 * FRAMES_PER_SECOND):
        # Every other second blurred, so the sharp seconds win.
        blurred = (frame // FRAMES_PER_SECOND) % 2 == 1
        writer.write(cv2.GaussianBlur(sharp, (21, 21), 8) if blurred else sharp)
    writer.release()
    frames = probe_frames(path, frame_count=4)
    indices = [index for index, _ in frames]
    assert len(frames) == 4
    assert indices == sorted(indices)
    assert all((index // FRAMES_PER_SECOND) % 2 == 0 for index in indices)


def test_scale_free_shape_of_a_cylinder_is_its_height_over_width():
    rng = np.random.default_rng(0)
    angle = rng.uniform(0, 2 * np.pi, 2000)
    # Tree: a cylinder 1 wide and 4 high at the origin, with world z pointing up.
    points = np.column_stack(
        [0.5 * np.cos(angle), 0.5 * np.sin(angle), rng.uniform(0, 4, angle.size)]
    )
    # Cameras walk sideways 20 units in front of it, looking along +y with image up = +z.
    rotation = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])
    centres = np.column_stack([np.linspace(-2, 2, 5), np.full(5, -20.0), np.full(5, 2.0)])
    shape = scale_free_shape(points, np.repeat(rotation[None], 5, axis=0), centres)
    assert shape["tree_points"] == len(points)
    assert shape["height_to_width"] == pytest.approx(4.0, rel=0.1)


def test_go_needs_two_clips_with_most_frames_registered():
    assert go_decision([1.0, 0.6, 0.05])
    assert not go_decision([1.0, 0.59, 0.05])


def test_test_tree_videos_are_never_probed():
    media = pd.DataFrame(
        {
            "media_id": ["cv.mp4", "test.mp4", "photo.jpg"],
            "relative_path": ["videos/cv.mp4", "videos/test.mp4", "photos/photo.jpg"],
            "media_kind": ["video", "video", "photo"],
        }
    )
    samples = pd.DataFrame(
        {
            "media_id": ["cv.mp4", "cv.mp4", "test.mp4", "photo.jpg"],
            "tree_id": ["baum_1", "baum_1", "baum_2", "baum_1"],
            "image_kind": ["frame", "frame", "frame", "photo"],
            "split": ["cv", "cv", "test", "cv"],
        }
    )
    videos = videos_of_development_trees(media, samples)
    assert videos["media_id"].tolist() == ["cv.mp4"]
    assert videos["tree_id"].tolist() == ["baum_1"]


def test_pycolmap_reconstruction_module_imports():
    pycolmap = pytest.importorskip("pycolmap")
    assert hasattr(pycolmap, "incremental_mapping")

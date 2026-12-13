import cv2
import numpy as np
import pandas as pd

from treewatch.frames import FrameSelectionRules, extract_frames, select_sharpest, sharpness

FRAMES_PER_SECOND = 10
WIDTH, HEIGHT = 120, 200  # portrait, like the phone videos after rotation


def checkerboard(square_pixels: int) -> np.ndarray:
    rows, columns = np.indices((HEIGHT, WIDTH)) // square_pixels
    grey = ((rows + columns) % 2 * 255).astype(np.uint8)
    return cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)


def write_video(path, seconds: int, blurred_seconds: set[int]) -> None:
    """One sharp checkerboard per second, blurred in the given seconds."""
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), FRAMES_PER_SECOND, (WIDTH, HEIGHT)
    )
    for second in range(seconds):
        image = checkerboard(8)
        if second in blurred_seconds:
            image = cv2.GaussianBlur(image, (31, 31), 10)
        for _ in range(FRAMES_PER_SECOND):
            writer.write(image)
    writer.release()


def test_sharpness_is_higher_for_sharp_images():
    sharp = checkerboard(8)
    assert sharpness(sharp) > sharpness(cv2.GaussianBlur(sharp, (31, 31), 10))


def test_select_keeps_the_sharpest_above_threshold_in_time_order():
    scores = pd.DataFrame(
        {"frame_index": [0, 30, 60, 90], "time_s": [0, 1, 2, 3], "sharpness": [5, 50, 20, 40]}
    )
    kept = select_sharpest(scores, FrameSelectionRules(max_frames_per_video=2, min_sharpness=10))
    assert kept["frame_index"].tolist() == [30, 90]


def test_extract_frames_writes_the_sharpest_portrait_frames(tmp_path):
    write_video(tmp_path / "clip.avi", seconds=5, blurred_seconds={1, 3})
    videos = pd.DataFrame({"media_id": ["clip.avi"], "relative_path": ["clip.avi"]})
    frame_table = extract_frames(
        videos, tmp_path, tmp_path / "frames", FrameSelectionRules(max_frames_per_video=3)
    )
    assert frame_table["frame_index"].tolist() == [0, 20, 40]
    assert frame_table["frame_id"].iloc[1] == "clip.avi#00020"
    assert (frame_table["height"] > frame_table["width"]).all()
    for relative_path in frame_table["relative_path"]:
        assert cv2.imread(relative_path).shape[:2] == (HEIGHT, WIDTH)

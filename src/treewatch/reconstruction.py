"""3D feasibility probe: rank videos by parallax, reconstruct a few with COLMAP, measure shape.

The existing videos have no object of known size, so a reconstruction is only defined up to
one scale factor: shape ratios are measurable, metres are not. The probe decides whether the
marker-based geometric baseline (G1) is worth a field walk. COLMAP (offline structure from
motion, via pycolmap) replaces the PTAM / ORB-SLAM idea: same principle, all frames at once,
and installable on Windows. pycolmap is an optional dependency group (`reconstruction`) and is
imported only inside `reconstruct`.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from treewatch.frames import sample_video, sharpness

MOTION_SAMPLE_INTERVAL_SECONDS = 0.5
MOTION_WIDTH_PIXELS = 360
MOTION_MAX_CORNERS = 300
MOTION_MIN_TRACKED_POINTS = 20
PROBE_SAMPLE_INTERVAL_SECONDS = 0.25
PROBE_FRAME_COUNT = 50
SEQUENTIAL_MATCHING_OVERLAP = 10
# Points within this angle of the mean viewing direction count as the filmed tree.
TREE_CONE_HALF_ANGLE_DEGREES = 15.0
ROBUST_EXTENT_PERCENTILES = (2.0, 98.0)
# Go/no-go for G1, fixed before any clip is reconstructed.
GO_MIN_REGISTERED_SHARE = 0.6
GO_MIN_CLIPS = 2

MOTION_COLUMNS = ["media_id", "relative_path", "tree_id", "parallax", "sideways_motion", "pairs"]


def grey_small(image: np.ndarray) -> np.ndarray:
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    scale = MOTION_WIDTH_PIXELS / grey.shape[1]
    return cv2.resize(grey, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def frame_pair_motion(previous: np.ndarray, current: np.ndarray) -> tuple[float, float] | None:
    """(sideways motion, parallax) between two grey frames, as shares of the image width.

    Sideways motion is the median horizontal displacement of tracked corners. Parallax is the
    interquartile range of those displacements: turning on the spot moves every point by the
    same amount (no parallax, no depth), walking sideways moves near points more than far
    ones, which is what structure from motion needs.
    """
    corners = cv2.goodFeaturesToTrack(
        previous, maxCorners=MOTION_MAX_CORNERS, qualityLevel=0.01, minDistance=7
    )
    if corners is None or len(corners) < MOTION_MIN_TRACKED_POINTS:
        return None
    tracked, status, _ = cv2.calcOpticalFlowPyrLK(previous, current, corners, None)
    found = status.ravel() == 1
    if found.sum() < MOTION_MIN_TRACKED_POINTS:
        return None
    horizontal = (tracked[found] - corners[found])[:, 0, 0]
    width = previous.shape[1]
    lower, upper = np.percentile(horizontal, [25, 75])
    return abs(float(np.median(horizontal))) / width, float(upper - lower) / width


def video_motion(path: Path) -> dict:
    """Median sideways motion and parallax over consecutive frame pairs of one video."""
    frames = [
        grey_small(image) for _, _, image in sample_video(path, MOTION_SAMPLE_INTERVAL_SECONDS)
    ]
    measured = [
        motion
        for previous, current in zip(frames, frames[1:], strict=False)
        if (motion := frame_pair_motion(previous, current)) is not None
    ]
    if not measured:
        return {"parallax": 0.0, "sideways_motion": 0.0, "pairs": 0}
    sideways, parallax = np.array(measured).T
    return {
        "parallax": float(np.median(parallax)),
        "sideways_motion": float(np.median(sideways)),
        "pairs": len(measured),
    }


def videos_of_development_trees(media: pd.DataFrame, samples: pd.DataFrame) -> pd.DataFrame:
    """Videos whose frames belong to a cross-validation or owner tree; test trees are skipped."""
    frames = samples[(samples["image_kind"] == "frame") & (samples["split"] != "test")]
    tree_of_video = frames.drop_duplicates("media_id").set_index("media_id")["tree_id"]
    test_videos = set(samples.loc[samples["split"] == "test", "media_id"])
    videos = media[(media["media_kind"] == "video") & media["media_id"].isin(tree_of_video.index)]
    videos = videos[~videos["media_id"].isin(test_videos)]
    return videos.assign(tree_id=videos["media_id"].map(tree_of_video))


def rank_videos(videos: pd.DataFrame, repository_root: Path) -> pd.DataFrame:
    """Parallax and sideways motion per video, highest parallax first."""
    rows = [
        {
            "media_id": video.media_id,
            "relative_path": video.relative_path,
            "tree_id": video.tree_id,
            **video_motion(repository_root / video.relative_path),
        }
        for video in videos.itertuples(index=False)
    ]
    table = pd.DataFrame(rows, columns=MOTION_COLUMNS)
    return table.sort_values("parallax", ascending=False).reset_index(drop=True)


def probe_frames(path: Path, frame_count: int = PROBE_FRAME_COUNT) -> list[tuple[int, np.ndarray]]:
    """The frame_count sharpest frames sampled every 0.25 s, in time order."""
    samples = sample_video(path, PROBE_SAMPLE_INTERVAL_SECONDS)
    scored = sorted(samples, key=lambda sample: sharpness(sample[2]), reverse=True)[:frame_count]
    return [(index, image) for index, _, image in sorted(scored, key=lambda sample: sample[0])]


def write_probe_frames(frames: list[tuple[int, np.ndarray]], image_directory: Path) -> None:
    image_directory.mkdir(parents=True, exist_ok=True)
    for index, image in frames:
        cv2.imwrite(
            str(image_directory / f"{index:05d}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 95]
        )


@dataclass
class Reconstruction:
    """The largest COLMAP model of a clip: points and camera poses in its own (unscaled) frame."""

    frames_registered: int
    frames_total: int
    points: np.ndarray  # (n, 3)
    camera_rotations: np.ndarray  # (m, 3, 3), world to camera
    camera_centres: np.ndarray  # (m, 3)
    mean_reprojection_error_pixels: float


def reconstruct(image_directory: Path, work_directory: Path) -> Reconstruction:
    """SIFT features, sequential matching (video order) and incremental mapping with pycolmap."""
    import pycolmap

    work_directory.mkdir(parents=True, exist_ok=True)
    database = work_directory / "database.db"
    database.unlink(missing_ok=True)
    frames_total = len(list(image_directory.glob("*.jpg")))
    # One camera for the whole clip: the phone's lens and focus do not change while filming.
    pycolmap.extract_features(database, image_directory, camera_mode=pycolmap.CameraMode.SINGLE)
    pycolmap.match_sequential(
        database,
        matching_options=pycolmap.SequentialMatchingOptions(overlap=SEQUENTIAL_MATCHING_OVERLAP),
    )
    models = pycolmap.incremental_mapping(database, image_directory, work_directory / "sparse")
    if not models:
        return Reconstruction(
            0, frames_total, np.empty((0, 3)), np.empty((0, 3, 3)), np.empty((0, 3)), float("nan")
        )
    model = max(models.values(), key=lambda candidate: candidate.num_reg_images())
    images = [image for image in model.images.values() if image.has_pose]
    return Reconstruction(
        frames_registered=model.num_reg_images(),
        frames_total=frames_total,
        points=np.array([point.xyz for point in model.points3D.values()]).reshape(-1, 3),
        camera_rotations=np.array([image.cam_from_world.rotation.matrix() for image in images]),
        camera_centres=np.array([image.projection_center() for image in images]),
        mean_reprojection_error_pixels=float(model.compute_mean_reprojection_error()),
    )


def unit(vector: np.ndarray) -> np.ndarray:
    return vector / np.linalg.norm(vector)


def scene_axes(camera_rotations: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(up, viewing direction, sideways) in world coordinates from the camera orientations.

    The phone is held upright, so each camera's image "up" (its -y axis) points roughly up in
    the world; the mean over the clip is a gravity estimate without an IMU.
    """
    # Rotation columns are unit vectors, so each camera's axes need no normalising.
    up = (camera_rotations.transpose(0, 2, 1) @ np.array([0.0, -1.0, 0.0])).mean(axis=0)
    viewing = (camera_rotations.transpose(0, 2, 1) @ np.array([0.0, 0.0, 1.0])).mean(axis=0)
    up = unit(up)
    viewing = unit(viewing - viewing.dot(up) * up)  # horizontal component
    return up, viewing, np.cross(up, viewing)


def scale_free_shape(
    points: np.ndarray, camera_rotations: np.ndarray, camera_centres: np.ndarray
) -> dict:
    """Height-to-width ratio of the points in the central viewing cone (indicative only).

    Background points inside the cone and the missing metric scale make this a feasibility
    number, not a measurement.
    """
    up, viewing, sideways = scene_axes(camera_rotations)
    offsets = points - camera_centres.mean(axis=0)
    distances = np.linalg.norm(offsets, axis=1)
    horizontal_offsets = offsets - np.outer(offsets @ up, up)
    # Cone around the viewing direction measured in the horizontal plane, so a tall tree is
    # not cut off at the top.
    horizontal_angle = np.degrees(
        np.arccos(
            np.clip(
                (horizontal_offsets @ viewing)
                / (np.linalg.norm(horizontal_offsets, axis=1) + 1e-12),
                -1,
                1,
            )
        )
    )
    in_cone = (horizontal_angle <= TREE_CONE_HALF_ANGLE_DEGREES) & (distances > 0)
    tree = points[in_cone]
    if len(tree) < 10:
        return {"tree_points": int(len(tree)), "height_to_width": float("nan")}
    low, high = ROBUST_EXTENT_PERCENTILES
    height = np.subtract(*np.percentile(tree @ up, [high, low]))
    width = np.subtract(*np.percentile(tree @ sideways, [high, low]))
    return {
        "tree_points": int(len(tree)),
        "height_to_width": float(height / width) if width > 0 else float("nan"),
    }


def go_decision(registered_shares: list[float]) -> bool:
    """G1 needs at least GO_MIN_CLIPS clips with GO_MIN_REGISTERED_SHARE of frames registered.

    The second criterion, a trunk visible in the point cloud, is judged by eye on the figures.
    """
    return sum(share >= GO_MIN_REGISTERED_SHARE for share in registered_shares) >= GO_MIN_CLIPS

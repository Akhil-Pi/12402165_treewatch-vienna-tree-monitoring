"""Media inventory: one row per photo and video with UTC capture time, GPS, size and lens.

Ported from notebooks/02_media_files.ipynb; the output matches that notebook's media.csv.
"""

import io
import subprocess
from pathlib import Path, PurePosixPath

import pandas as pd

from treewatch.register import check_required_columns

EXIF_TIME_FORMAT = "%Y:%m:%d %H:%M:%S"
MEDIA_TIME_FORMAT = "%Y-%m-%dT%H:%M:%S%z"
LOCAL_TIME_ZONE = "Europe/Vienna"

# Samsung Galaxy F54: the main camera reports 23 mm (35 mm equivalent); the ultra-wide less.
MAIN_LENS_FOCAL_LENGTH_MM = 23

VIDEO_SUFFIXES = {".mp4"}

EXIFTOOL_TAGS = [
    "-FileSize",
    "-DateTimeOriginal",
    "-CreateDate",
    "-Duration",
    "-FocalLengthIn35mmFormat",
    "-Composite:GPSLatitude",
    "-Composite:GPSLongitude",
    "-ImageWidth",
    "-ImageHeight",
]

REQUIRED_EXIF_COLUMNS = [
    "SourceFile",
    "FileSize",
    "DateTimeOriginal",
    "CreateDate",
    "Duration",
    "FocalLengthIn35mmFormat",
    "GPSLatitude",
    "GPSLongitude",
    "ImageWidth",
    "ImageHeight",
]

MEDIA_COLUMNS = [
    "media_id",
    "relative_path",
    "media_kind",
    "walk_date",
    "captured_at_utc",
    "captured_at_local",
    "duration_s",
    "latitude",
    "longitude",
    "has_gps",
    "width",
    "height",
    "file_size_bytes",
    "focal_length_35mm",
    "lens",
]


def run_exiftool(raw_directory: Path) -> pd.DataFrame:
    """Run exiftool over the raw media folder and return its CSV export as a table."""
    # Reading exiftool's stdout as bytes avoids PowerShell's UTF-16 redirection.
    command = [
        "exiftool",
        "-r",
        "-n",
        "-csv",
        "-ext",
        "jpg",
        "-ext",
        "mp4",
        *EXIFTOOL_TAGS,
        raw_directory.as_posix(),
    ]
    result = subprocess.run(command, capture_output=True, check=True)
    return read_exif_csv(io.BytesIO(result.stdout))


def read_exif_csv(source) -> pd.DataFrame:
    """Read an exiftool CSV export (the BOM PowerShell adds is handled by utf-8-sig)."""
    exif = pd.read_csv(source, encoding="utf-8-sig")
    check_required_columns(exif, REQUIRED_EXIF_COLUMNS, "exiftool export")
    return exif


def photo_time_to_utc(date_time_original: pd.Series) -> pd.Series:
    """Photos store DateTimeOriginal in Vienna local time without a zone; convert it to UTC."""
    local_time = pd.to_datetime(date_time_original, format=EXIF_TIME_FORMAT)
    return local_time.dt.tz_localize(LOCAL_TIME_ZONE).dt.tz_convert("UTC")


def video_start_utc(create_date: pd.Series, duration_seconds: pd.Series) -> pd.Series:
    """Videos store CreateDate in UTC at the end of the recording, so start = end - duration."""
    end_time = pd.to_datetime(create_date, format=EXIF_TIME_FORMAT).dt.tz_localize("UTC")
    return end_time - pd.to_timedelta(duration_seconds, unit="s")


def lens_from_focal_length(focal_length_35mm: pd.Series) -> pd.Series:
    """Name the lens from the 35 mm equivalent focal length."""
    lens = pd.Series("unknown", index=focal_length_35mm.index)
    lens[focal_length_35mm == MAIN_LENS_FOCAL_LENGTH_MM] = "main"
    lens[focal_length_35mm < MAIN_LENS_FOCAL_LENGTH_MM] = "ultrawide"
    lens[focal_length_35mm > MAIN_LENS_FOCAL_LENGTH_MM] = "tele"
    return lens


def build_media_table(exif: pd.DataFrame) -> pd.DataFrame:
    """Turn an exiftool export into the media table, sorted by capture time."""
    check_required_columns(exif, REQUIRED_EXIF_COLUMNS, "exiftool export")
    # A batch of only photos has an all-empty Duration column, which pandas reads as text.
    duration_seconds = pd.to_numeric(exif["Duration"], errors="raise").astype(float)
    # Stored paths use forward slashes so manifests are the same on every OS.
    paths = exif["SourceFile"].str.replace("\\", "/", regex=False).map(PurePosixPath)
    is_video = paths.map(lambda path: path.suffix.lower() in VIDEO_SUFFIXES)

    media = pd.DataFrame(
        {
            "media_id": paths.map(lambda path: path.name),
            "relative_path": paths.map(str),
            "media_kind": is_video.map({True: "video", False: "photo"}),
            # The folder name is the date of the walk.
            "walk_date": paths.map(lambda path: path.parent.name),
        }
    )
    if not media["media_id"].is_unique:
        duplicated = media.loc[media["media_id"].duplicated(), "media_id"].tolist()
        raise ValueError(f"file names must be unique, duplicated: {duplicated}")

    photo_time = photo_time_to_utc(exif["DateTimeOriginal"].where(~is_video))
    video_time = video_start_utc(exif["CreateDate"].where(is_video), duration_seconds)
    media["captured_at_utc"] = photo_time.where(~is_video, video_time)
    if media["captured_at_utc"].isna().any():
        undated = media.loc[media["captured_at_utc"].isna(), "media_id"].tolist()
        raise ValueError(f"files without a capture time: {undated}")
    media["captured_at_local"] = media["captured_at_utc"].dt.tz_convert(LOCAL_TIME_ZONE)
    media["duration_s"] = duration_seconds.round(2)

    # A coordinate of 0 means the phone removed the location.
    media["latitude"] = exif["GPSLatitude"].mask(exif["GPSLatitude"] == 0)
    media["longitude"] = exif["GPSLongitude"].mask(exif["GPSLongitude"] == 0)
    media["has_gps"] = media["latitude"].notna() & media["longitude"].notna()

    media["width"] = exif["ImageWidth"]
    media["height"] = exif["ImageHeight"]
    media["file_size_bytes"] = exif["FileSize"]
    media["focal_length_35mm"] = exif["FocalLengthIn35mmFormat"].astype("Int64")
    media["lens"] = lens_from_focal_length(exif["FocalLengthIn35mmFormat"])

    media = media.sort_values("captured_at_utc", kind="stable").reset_index(drop=True)
    return media[MEDIA_COLUMNS]


def write_media_table(media: pd.DataFrame, path: Path) -> None:
    """Write the media table with ISO times including the UTC offset."""
    media.to_csv(path, index=False, date_format=MEDIA_TIME_FORMAT, lineterminator="\n")


def read_media_table(path: Path) -> pd.DataFrame:
    """Read media.csv back with parsed times."""
    media = pd.read_csv(path)
    check_required_columns(media, MEDIA_COLUMNS, str(path))
    media["captured_at_utc"] = pd.to_datetime(media["captured_at_utc"], utc=True)
    media["captured_at_local"] = media["captured_at_utc"].dt.tz_convert(LOCAL_TIME_ZONE)
    return media

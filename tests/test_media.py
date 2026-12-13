import pandas as pd
import pytest

from treewatch.media import (
    build_media_table,
    lens_from_focal_length,
    photo_time_to_utc,
    video_start_utc,
)


def exif_row(source_file, **overrides):
    row = {
        "SourceFile": source_file,
        "FileSize": 1000,
        "DateTimeOriginal": "2026:11:05 09:32:14",
        "CreateDate": "2026:11:05 09:32:14",
        "Duration": None,
        "FocalLengthIn35mmFormat": 23,
        "GPSLatitude": 48.24,
        "GPSLongitude": 16.38,
        "ImageWidth": 4000,
        "ImageHeight": 2252,
    }
    row.update(overrides)
    return row


def test_winter_photo_time_is_one_hour_ahead_of_utc():
    utc = photo_time_to_utc(pd.Series(["2026:11:05 09:32:14"]))
    assert utc[0] == pd.Timestamp("2026-11-05 08:32:14", tz="UTC")


def test_summer_photo_time_is_two_hours_ahead_of_utc():
    utc = photo_time_to_utc(pd.Series(["2026:07:01 12:00:00"]))
    assert utc[0] == pd.Timestamp("2026-07-01 10:00:00", tz="UTC")


def test_video_start_is_create_date_minus_duration():
    start = video_start_utc(pd.Series(["2026:11:05 08:33:00"]), pd.Series([14.5]))
    assert start[0] == pd.Timestamp("2026-11-05 08:32:45.5", tz="UTC")


def test_lens_from_focal_length():
    lens = lens_from_focal_length(pd.Series([23, 16, 70, None]))
    assert lens.tolist() == ["main", "ultrawide", "tele", "unknown"]


def test_media_table_combines_photos_and_videos_sorted_by_time():
    exif = pd.DataFrame(
        [
            exif_row(
                "data/raw/videos/2026-11-05/20261105_093300.mp4",
                DateTimeOriginal=None,
                CreateDate="2026:11:05 08:33:15",
                Duration=15.0,
                FocalLengthIn35mmFormat=None,
                ImageWidth=1280,
                ImageHeight=720,
            ),
            exif_row("data/raw/photos/2026-11-05/20261105_093214.jpg"),
        ]
    )
    media = build_media_table(exif)
    assert media["media_id"].tolist() == ["20261105_093214.jpg", "20261105_093300.mp4"]
    assert media["media_kind"].tolist() == ["photo", "video"]
    assert media["walk_date"].tolist() == ["2026-11-05", "2026-11-05"]
    assert media.loc[1, "captured_at_utc"] == pd.Timestamp("2026-11-05 08:33:00", tz="UTC")
    assert media.loc[1, "lens"] == "unknown"


def test_gps_zero_means_missing():
    exif = pd.DataFrame([exif_row("photos/2026-11-05/a.jpg", GPSLatitude=0, GPSLongitude=0)])
    media = build_media_table(exif)
    assert pd.isna(media.loc[0, "latitude"])
    assert not media.loc[0, "has_gps"]


def test_windows_paths_are_stored_with_forward_slashes():
    exif = pd.DataFrame([exif_row("data\\raw\\photos\\2026-11-05\\a.jpg")])
    media = build_media_table(exif)
    assert media.loc[0, "relative_path"] == "data/raw/photos/2026-11-05/a.jpg"
    assert media.loc[0, "walk_date"] == "2026-11-05"


def test_duplicate_file_names_fail_loudly():
    exif = pd.DataFrame([exif_row("photos/day1/a.jpg"), exif_row("photos/day2/a.jpg")])
    with pytest.raises(ValueError, match="unique"):
        build_media_table(exif)


def test_missing_column_fails_loudly():
    exif = pd.DataFrame([exif_row("photos/2026-11-05/a.jpg")]).drop(columns="Duration")
    with pytest.raises(ValueError, match="Duration"):
        build_media_table(exif)

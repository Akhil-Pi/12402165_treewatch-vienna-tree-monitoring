import pandas as pd
import pytest

from treewatch.visits import (
    VisitFlagRules,
    VisitGroupingRules,
    group_visits,
    load_overrides,
    summarise_visits,
)

WALK = "2026-11-05"
START = pd.Timestamp("2026-11-05 09:00:00", tz="UTC")
# 0.0001 degrees of latitude is about 11 m.
BASE_LATITUDE = 48.2
BASE_LONGITUDE = 16.37


def make_media(*files):
    """Files as (kind, seconds after START, metres north of BASE, optional walk)."""
    rows = []
    for index, file in enumerate(files):
        kind, seconds, metres_north, *walk = file
        rows.append(
            {
                "media_id": f"f{index:02d}.{'mp4' if kind == 'video' else 'jpg'}",
                "walk_date": walk[0] if walk else WALK,
                "media_kind": kind,
                "lens": "main",
                "captured_at_utc": START + pd.Timedelta(seconds=seconds),
                "duration_s": 15.0 if kind == "video" else None,
                "latitude": BASE_LATITUDE + metres_north / 110_540,
                "longitude": BASE_LONGITUDE,
            }
        )
    media = pd.DataFrame(rows)
    media["captured_at_local"] = media["captured_at_utc"].dt.tz_convert("Europe/Vienna")
    return media


def overrides(*rows):
    return pd.DataFrame(rows, columns=["media_id", "action", "note"])


def visit_ids(visits):
    return visits["visit_id"].tolist()


def test_files_close_in_time_form_one_visit():
    visits = group_visits(make_media(("photo", 0, 0), ("photo", 20, 0), ("video", 40, 0)))
    assert visit_ids(visits) == ["v_f00"] * 3
    assert visits["new_visit_reason"].tolist() == ["first file of walk", "", ""]
    assert visits["position_in_visit"].tolist() == [1, 2, 3]


def test_long_gap_starts_a_new_visit():
    visits = group_visits(make_media(("photo", 0, 0), ("photo", 121, 0)))
    assert visit_ids(visits) == ["v_f00", "v_f01"]
    assert visits.loc[1, "new_visit_reason"] == "long gap"


def test_gap_is_measured_from_the_end_of_a_video():
    # The video ends at 15 s, so a file at 130 s is 115 s later: same visit.
    rules = VisitGroupingRules(photo_after_video_starts_visit=False)
    visits = group_visits(make_media(("video", 0, 0), ("photo", 130, 0)), rules=rules)
    assert visit_ids(visits) == ["v_f00", "v_f00"]


def test_photo_after_video_starts_a_new_visit():
    visits = group_visits(make_media(("photo", 0, 0), ("video", 10, 0), ("photo", 30, 0)))
    assert visit_ids(visits) == ["v_f00", "v_f00", "v_f02"]
    assert visits.loc[2, "new_visit_reason"] == "photo after video"


def test_photo_after_video_rule_can_be_switched_off():
    rules = VisitGroupingRules(photo_after_video_starts_visit=False)
    visits = group_visits(make_media(("video", 0, 0), ("photo", 30, 0)), rules=rules)
    assert visit_ids(visits) == ["v_f00", "v_f00"]


def test_large_photo_to_photo_jump_starts_a_new_visit():
    visits = group_visits(make_media(("photo", 0, 0), ("photo", 10, 61)))
    assert visit_ids(visits) == ["v_f00", "v_f01"]
    assert visits.loc[1, "new_visit_reason"] == "photo GPS jump"


def test_small_photo_moves_never_split_a_visit():
    visits = group_visits(make_media(("photo", 0, 0), ("photo", 10, 40), ("photo", 20, 0)))
    assert visit_ids(visits) == ["v_f00"] * 3


def test_video_gps_jump_does_not_split_a_visit():
    # Video GPS is rounded, so a photo-to-video jump keeps the video with its photos.
    visits = group_visits(make_media(("photo", 0, 0), ("video", 10, 70)))
    assert visit_ids(visits) == ["v_f00", "v_f00"]


def test_each_walk_starts_a_new_visit():
    media = make_media(("photo", 0, 0, "2026-11-05"), ("photo", 10, 0, "2026-11-08"))
    visits = group_visits(media)
    assert visits["new_visit_reason"].tolist() == ["first file of walk"] * 2


def test_override_new_visit_splits():
    media = make_media(("photo", 0, 0), ("photo", 10, 0))
    visits = group_visits(media, overrides(("f01.jpg", "new_visit", "two trees")))
    assert visit_ids(visits) == ["v_f00", "v_f01"]
    assert visits.loc[1, "new_visit_reason"] == "override"


def test_override_same_visit_merges():
    media = make_media(("photo", 0, 0), ("photo", 200, 0))
    visits = group_visits(media, overrides(("f01.jpg", "same_visit", "")))
    assert visit_ids(visits) == ["v_f00", "v_f00"]


def test_override_same_visit_on_first_file_of_walk_fails_loudly():
    media = make_media(("photo", 0, 0))
    with pytest.raises(ValueError, match="first file"):
        group_visits(media, overrides(("f00.jpg", "same_visit", "")))


def test_excluded_first_file_passes_its_visit_to_the_next_file():
    media = make_media(("photo", 0, 0), ("video", 10, 0), ("photo", 200, 0), ("photo", 210, 0))
    visits = group_visits(media, overrides(("f02.jpg", "exclude", "blurred")))
    assert visits["media_id"].tolist() == ["f00.jpg", "f01.mp4", "f03.jpg"]
    assert visit_ids(visits) == ["v_f00", "v_f00", "v_f03"]
    assert visits.loc[2, "new_visit_reason"] == "long gap"


def test_unknown_override_action_fails_loudly():
    with pytest.raises(ValueError, match="unknown override actions"):
        group_visits(make_media(("photo", 0, 0)), overrides(("f00.jpg", "delete", "")))


def test_override_for_unknown_file_fails_loudly():
    with pytest.raises(ValueError, match="not in media.csv"):
        group_visits(make_media(("photo", 0, 0)), overrides(("nope.jpg", "exclude", "")))


def join_overrides(*rows):
    return pd.DataFrame(rows, columns=["media_id", "action", "note", "join_media_id"])


def test_join_groups_interleaved_files_of_two_trees():
    # Tree A: f00, f02, f03 (video); tree B: f01 photographed in between.
    media = make_media(("photo", 0, 0), ("photo", 10, 0), ("photo", 20, 0), ("video", 30, 0))
    visits = group_visits(
        media,
        join_overrides(
            ("f01.jpg", "new_visit", "tree B", ""),
            ("f02.jpg", "join", "tree A", "f00.jpg"),
            ("f03.mp4", "join", "tree A", "f00.jpg"),
        ),
    )
    assert visit_ids(visits) == ["v_f00", "v_f01", "v_f00", "v_f00"]
    assert visits["position_in_visit"].tolist() == [1, 1, 2, 3]
    assert visits["new_visit_reason"].tolist() == ["first file of walk", "override", "", ""]


def test_files_after_a_join_continue_the_running_visit():
    media = make_media(("photo", 0, 0), ("photo", 10, 0), ("photo", 20, 0), ("photo", 30, 0))
    visits = group_visits(
        media,
        join_overrides(
            ("f01.jpg", "new_visit", "", ""),
            ("f02.jpg", "join", "", "f00.jpg"),
        ),
    )
    assert visit_ids(visits) == ["v_f00", "v_f01", "v_f00", "v_f01"]


def test_load_overrides_accepts_files_without_join_column(tmp_path):
    path = tmp_path / "visit_overrides.csv"
    path.write_text("media_id,action,note\nf00.jpg,exclude,blurred\n", encoding="utf-8")
    assert load_overrides(path)["join_media_id"].tolist() == [""]


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([("f01.jpg", "join", "", "")], "join needs a join_media_id"),
        ([("f01.jpg", "join", "", "nope.jpg")], "join targets that are not in media.csv"),
        ([("f01.jpg", "exclude", "", "f00.jpg")], "only for action join"),
        (
            [("f00.jpg", "exclude", "", ""), ("f01.jpg", "join", "", "f00.jpg")],
            "must not be joined or excluded",
        ),
        ([("f00.jpg", "join", "", "f01.jpg")], "first file of a walk"),
    ],
)
def test_invalid_joins_fail_loudly(rows, message):
    media = make_media(("photo", 0, 0), ("photo", 10, 0))
    with pytest.raises(ValueError, match=message):
        group_visits(media, join_overrides(*rows))


def test_join_across_walks_fails_loudly():
    media = make_media(
        ("photo", 0, 0), ("photo", 10, 0, "2026-11-08"), ("photo", 20, 0, "2026-11-08")
    )
    with pytest.raises(ValueError, match="same walk"):
        group_visits(media, join_overrides(("f02.jpg", "join", "", "f00.jpg")))


def test_flags():
    media = make_media(
        # Visit 1: five photos spread 30 m and no video.
        ("photo", 0, 0),
        ("photo", 10, 30),
        ("photo", 20, 0),
        ("photo", 30, 0),
        ("photo", 40, 0),
        # Visit 2: only a video.
        ("video", 300, 0),
        # Visit 3: photo and video, longer than five minutes in total.
        ("photo", 600, 0),
        ("photo", 700, 0),
        ("photo", 800, 0),
        ("video", 900, 0),
    )
    visits = group_visits(media)
    summary = summarise_visits(visits, media, VisitFlagRules()).set_index("visit_id")
    assert summary.loc["v_f00", "flags"] == "GPS spread, many photos, no video"
    assert summary.loc["v_f05", "flags"] == "no photo"
    assert summary.loc["v_f06", "flags"] == "long"
    assert summary.loc["v_f06", "photos"] == 3
    assert summary.loc["v_f06", "videos"] == 1

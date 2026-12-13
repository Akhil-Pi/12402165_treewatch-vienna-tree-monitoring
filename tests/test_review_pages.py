import pandas as pd
from PIL import Image

from treewatch.review_pages import ensure_thumbnails, render_match_review, render_visit_review
from treewatch.visits import group_visits, summarise_visits

START = pd.Timestamp("2026-11-05 09:00:00", tz="UTC")


def make_media():
    media = pd.DataFrame(
        {
            "media_id": ["a.jpg", "b.mp4", "c<script>.jpg"],
            "relative_path": ["photos/a.jpg", "videos/b.mp4", "photos/c.jpg"],
            "walk_date": "2026-11-05",
            "media_kind": ["photo", "video", "photo"],
            "lens": ["main", "unknown", "ultrawide"],
            "captured_at_utc": [START + pd.Timedelta(seconds=s) for s in (0, 10, 400)],
            "duration_s": [None, 12.0, None],
            "latitude": [48.2, 48.2, 48.21],
            "longitude": [16.37, 16.37, 16.37],
        }
    )
    media["captured_at_local"] = media["captured_at_utc"].dt.tz_convert("Europe/Vienna")
    return media


def test_visit_review_has_one_section_per_visit_and_escapes_names():
    media = make_media()
    visits = group_visits(media)
    summary = summarise_visits(visits, media)
    page = render_visit_review(summary, visits, media, available_thumbnails={"a.jpg"})
    assert page.count("<section") == 2
    assert "<script>" not in page
    assert "no thumbnail" in page


def test_match_review_shows_candidates_and_handles_visits_without_any():
    media = make_media()
    visits = group_visits(media)
    summary = summarise_visits(visits, media)
    positions = pd.DataFrame(
        {"visit_id": ["v_a", "v_c<script>"], "latitude": [48.2, 48.21], "longitude": [16.37] * 2}
    )
    candidates = pd.DataFrame(
        {
            "visit_id": ["v_a"],
            "rank": [1],
            "distance_m": [12.3],
            "baum_id": [147580],
            "species": ["Pinus wallichiana (Tränenkiefer)"],
            "genus": ["Pinus"],
            "trunk_circumference_cm": [260],
            "height_class": [5],
            "crown_class": [pd.NA],
            "planting_year": [1927],
            "latitude": [48.2001],
            "longitude": [16.37],
        }
    )
    page = render_match_review(summary, visits, media, positions, candidates, 50)
    assert page.count("<section") == 2
    assert "147580" in page
    assert "21-25 m" in page
    assert "No register tree within the search radius" in page
    assert page.count("<iframe") == 2


def test_thumbnails_are_created_once_and_unreadable_files_are_reported(tmp_path):
    (tmp_path / "photos").mkdir()
    Image.new("RGB", (800, 450), "green").save(tmp_path / "photos" / "a.jpg")
    (tmp_path / "photos" / "c.jpg").write_bytes(b"not an image")
    media = make_media()
    media = media[media["media_kind"] == "photo"]
    thumbnails = tmp_path / "thumbnails"

    problems = ensure_thumbnails(media, tmp_path, thumbnails)

    assert [media_id for media_id, _ in problems] == ["c<script>.jpg"]
    with Image.open(thumbnails / "a.jpg") as thumbnail:
        assert thumbnail.height == 220

import html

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


def match_page(existing_matches=None, genus_choices=None):
    media = make_media()
    visits = group_visits(media)
    summary = summarise_visits(visits, media)
    positions = pd.DataFrame(
        {"visit_id": ["v_a", "v_c<script>"], "latitude": [48.2, 48.21], "longitude": [16.37] * 2}
    )
    candidates = pd.DataFrame(
        {
            "visit_id": ["v_a", "v_a"],
            "rank": [1, 2],
            "distance_m": [12.3, 20.0],
            "baum_id": [147580, 147581],
            "species": ["Pinus wallichiana (Tränenkiefer)", "Acer campestre (Feldahorn)"],
            "genus": ["Pinus", "Acer"],
            "trunk_circumference_cm": pd.array([260, pd.NA], dtype="Int64"),
            "height_class": [5, 2],
            "crown_class": [pd.NA, 2],
            "planting_year": [1927, 2001],
            "latitude": [48.2001, 48.2002],
            "longitude": [16.37, 16.37],
        }
    )
    return render_match_review(
        summary,
        visits,
        media,
        positions,
        candidates,
        50,
        existing_matches=existing_matches,
        original_link_prefix="../..",
        genus_choices=genus_choices,
    )


def test_match_review_has_a_card_per_visit_with_candidates_or_a_notice():
    page = match_page()
    assert page.count("<section") == 2
    assert "147580" in page
    assert "21-25 m" in page
    assert "No register tree within the search radius" in page
    assert page.count("<iframe") == 2


def test_match_review_is_a_form_with_one_radio_per_candidate():
    page = match_page()
    assert page.count('type="radio"') == 2
    assert page.count('class="other-baum-id"') == 2
    for confidence in ["sure", "genus_only", "unsure", "no_tree"]:
        assert f'<option value="{confidence}">' in page
    assert 'id="download"' in page
    assert "treewatch:tree_matches:v2" in page


def test_owner_genus_field_offers_the_register_genera():
    page = match_page(genus_choices=["Tilia", "Acer"])
    assert page.count('class="owner-genus" list="register-genera"') == 2
    assert '<datalist id="register-genera"><option value="Acer"><option value="Tilia">' in page


def test_match_review_shows_a_genus_summary():
    assert "Acer 1 (trunk unknown), Pinus 1 (trunk 260 cm)" in match_page()


def test_existing_matches_are_embedded_without_breaking_the_script():
    existing = pd.DataFrame(
        {
            "visit_id": ["v_a"],
            "baum_id": ["147580"],
            "confidence": ["sure"],
            "notes": ["</script><b>bark</b>"],
            "owner_genus": [""],
        }
    )
    page = match_page(existing)
    assert '"baum_id": "147580"' in page
    assert '"owner_genus": ""' in page
    assert "</script><b>" not in page
    assert "\\u003c/script>\\u003cb>bark" in page


def test_thumbnails_link_to_the_original_files():
    page = match_page()
    assert '<a href="../../photos/a.jpg" target="_blank">' in page
    assert '<a href="../../videos/b.mp4" target="_blank">' in page


def test_map_offers_street_and_satellite_layers_with_attribution():
    # The map document sits HTML-escaped inside the iframe's srcdoc attribute.
    page = html.unescape(match_page())
    assert "basemaps.cartocdn.com/light_all" in page
    assert "World_Imagery" in page
    assert "CARTO" in page
    assert "Esri" in page
    assert "L.control.layers" in page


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

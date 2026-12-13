import pandas as pd
import pytest

from treewatch.matching import (
    TREE_MATCHES_COLUMNS,
    find_candidate_trees,
    tree_matches_template,
    visit_positions,
)

BASE_LATITUDE = 48.2
BASE_LONGITUDE = 16.37
METRES_PER_DEGREE_LATITUDE = 110_540


def north(metres):
    return BASE_LATITUDE + metres / METRES_PER_DEGREE_LATITUDE


def make_register(*metres_north):
    return pd.DataFrame(
        {
            "baum_id": range(100, 100 + len(metres_north)),
            "species": "Acer platanoides (Spitzahorn)",
            "genus": "Acer",
            "trunk_circumference_cm": 100,
            "height_class": 2,
            "crown_class": 2,
            "planting_year": 2000,
            "latitude": [north(metres) for metres in metres_north],
            "longitude": BASE_LONGITUDE,
        }
    )


def make_visit_tables(files):
    """files: (visit_id, media_kind, metres_north)."""
    visits = pd.DataFrame(
        {
            "visit_id": [visit_id for visit_id, _, _ in files],
            "media_id": [f"f{index}" for index in range(len(files))],
            "media_kind": [kind for _, kind, _ in files],
        }
    )
    media = pd.DataFrame(
        {
            "media_id": visits["media_id"],
            "latitude": [north(metres) for _, _, metres in files],
            "longitude": BASE_LONGITUDE,
        }
    )
    return visits, media


def test_visit_position_is_the_median_of_its_photos_and_ignores_the_video():
    visits, media = make_visit_tables(
        [("v_a", "photo", 0), ("v_a", "photo", 10), ("v_a", "photo", 100), ("v_a", "video", 500)]
    )
    position = visit_positions(visits, media).iloc[0]
    assert position["latitude"] == pytest.approx(north(10))
    assert position["position_source"] == "photos"


def test_video_only_visit_falls_back_to_the_video_position():
    visits, media = make_visit_tables([("v_a", "photo", 0), ("v_b", "video", 200)])
    positions = visit_positions(visits, media).set_index("visit_id")
    assert positions.loc["v_b", "latitude"] == pytest.approx(north(200))
    assert positions.loc["v_b", "position_source"] == "video"
    assert positions.index.tolist() == ["v_a", "v_b"]


def test_candidates_are_within_the_radius_nearest_first():
    positions = pd.DataFrame({"visit_id": ["v_a"], "latitude": [north(0)], "longitude": [16.37]})
    candidates = find_candidate_trees(positions, make_register(30, 5, 49, 51), radius_metres=50)
    assert candidates["baum_id"].tolist() == [101, 100, 102]
    assert candidates["rank"].tolist() == [1, 2, 3]
    assert candidates["distance_m"].tolist() == pytest.approx([5, 30, 49], abs=0.1)


def test_visit_without_nearby_trees_has_no_candidates():
    positions = pd.DataFrame({"visit_id": ["v_a"], "latitude": [north(0)], "longitude": [16.37]})
    assert find_candidate_trees(positions, make_register(80)).empty


def test_template_has_one_empty_row_per_visit():
    visits = pd.DataFrame({"visit_id": ["v_a", "v_a", "v_b"]})
    template = tree_matches_template(visits)
    assert template.columns.tolist() == TREE_MATCHES_COLUMNS
    assert template["visit_id"].tolist() == ["v_a", "v_b"]
    assert (template[["baum_id", "confidence", "notes"]] == "").all().all()

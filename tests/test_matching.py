import pandas as pd
import pytest

from treewatch.matching import (
    TREE_MATCHES_COLUMNS,
    find_candidate_trees,
    genus_summary,
    is_match_complete,
    match_statistics,
    read_tree_matches,
    tree_matches_template,
    validate_tree_matches,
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


def match_tables():
    """Two visits, a register with three trees; tree 100 is a candidate of v_a only."""
    visits = pd.DataFrame({"visit_id": ["v_a", "v_b"]})
    register = make_register(5, 30, 400)
    candidates = pd.DataFrame({"visit_id": ["v_a", "v_a"], "baum_id": [100, 101]})
    return visits, register, candidates


def matches(*rows):
    """Rows of 4 values (no owner genus) or 5 values."""
    return pd.DataFrame([(*row, "")[:5] for row in rows], columns=TREE_MATCHES_COLUMNS)


def check(*rows):
    visits, register, candidates = match_tables()
    return validate_tree_matches(matches(*rows), visits, register, candidates)


def test_valid_matches_have_no_errors_or_warnings():
    errors, warnings = check(("v_a", "100", "sure", ""), ("v_b", "", "no_tree", "fence"))
    assert errors == []
    assert warnings == []


def test_genus_only_is_accepted_with_a_tree_and_counts_as_done():
    errors, _ = check(("v_a", "101", "genus_only", ""), ("v_b", "", "", ""))
    assert errors == []
    assert is_match_complete(matches(("v_a", "101", "genus_only", ""))).tolist() == [True]


def test_rows_not_matched_yet_are_fine_but_not_done():
    errors, _ = check(("v_a", "", "", ""), ("v_b", "", "", ""))
    assert errors == []
    assert not is_match_complete(matches(("v_a", "", "", ""))).any()


@pytest.mark.parametrize(
    ("row", "message"),
    [
        (("v_x", "100", "sure", ""), "not in visits.csv"),
        (("v_a", "100", "certain", ""), "is not one of"),
        (("v_a", "", "sure", ""), "needs a baum_id"),
        (("v_a", "100", "no_tree", ""), "must not have a baum_id"),
        (("v_a", "100", "", ""), "has no confidence"),
        (("v_a", "1.0e2", "sure", ""), "not a whole number"),
        (("v_a", "999", "sure", ""), "not in the cleaned register"),
        (("v_a", "100", "sure", "", "Acer"), "only for no_tree rows"),
        (("v_a", "", "no_tree", "", "Quercus"), "not a genus in the register"),
    ],
)
def test_each_invalid_row_is_an_error(row, message):
    errors, _ = check(row, ("v_b", "", "", ""))
    assert len(errors) == 1
    assert message in errors[0]


def test_owner_genus_is_accepted_on_no_tree_rows():
    errors, _ = check(("v_a", "", "no_tree", "not in register", "Acer"), ("v_b", "", "", ""))
    assert errors == []


def test_old_tree_matches_files_load_with_an_empty_owner_genus(tmp_path):
    path = tmp_path / "tree_matches.csv"
    path.write_text("visit_id,baum_id,confidence,notes\nv_a, 100 ,sure,\n", encoding="utf-8")
    loaded = read_tree_matches(path)
    assert loaded.columns.tolist() == TREE_MATCHES_COLUMNS
    assert loaded.loc[0, "baum_id"] == "100"
    assert loaded.loc[0, "owner_genus"] == ""


def test_duplicate_visit_rows_are_an_error():
    errors, _ = check(("v_a", "100", "sure", ""), ("v_a", "", "", ""), ("v_b", "", "", ""))
    assert errors == ["v_a: more than one row"]


def test_warnings_for_far_tree_missing_visit_and_shared_tree():
    visits, register, candidates = match_tables()
    visits = pd.concat([visits, pd.DataFrame({"visit_id": ["v_c"]})])
    _, warnings = validate_tree_matches(
        matches(("v_a", "102", "sure", ""), ("v_b", "102", "unsure", "")),
        visits,
        register,
        candidates,
    )
    assert any("v_a: baum_id 102 is outside" in warning for warning in warnings)
    assert any("1 visits have no row: ['v_c']" in warning for warning in warnings)
    assert any("102 is used by several visits" in warning for warning in warnings)


def test_genus_summary_counts_and_trunk_ranges_most_common_first():
    candidates = pd.DataFrame(
        {
            "genus": ["Acer", "Platanus", "Platanus", "Robinia"],
            "trunk_circumference_cm": pd.array([45, 80, 210, pd.NA], dtype="Int64"),
        }
    )
    assert genus_summary(candidates) == (
        "Platanus 2 (trunk 80-210 cm), Acer 1 (trunk 45 cm), Robinia 1 (trunk unknown)"
    )


def test_match_statistics_give_distance_and_rank_among_all_register_trees():
    register = make_register(5, 30, 400)  # trees 100, 101, 102
    positions = pd.DataFrame(
        {"visit_id": ["v_a"], "latitude": [north(0)], "longitude": [BASE_LONGITUDE]}
    )
    statistics = match_statistics(
        matches(("v_a", "101", "sure", ""), ("v_b", "", "no_tree", "")), positions, register
    )
    assert statistics["baum_id"].tolist() == [101]
    assert statistics["distance_rank"].tolist() == [2]
    assert statistics["distance_m"].iloc[0] == pytest.approx(30, abs=0.1)

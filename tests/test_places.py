import numpy as np
import pandas as pd
import pytest

from treewatch.places import assign_places, tree_positions

# 0.001 degrees of latitude are 110.5 m, so 0.000724 degrees are 80 m.
EIGHTY_METRES_NORTH = 0.000724


def make_positions(latitudes: dict[str, float]) -> pd.DataFrame:
    return pd.DataFrame(
        {"latitude": latitudes, "longitude": dict.fromkeys(latitudes, 16.37)}
    ).rename_axis("tree_id")


def test_trees_linked_by_short_steps_share_a_place():
    row = {f"t{step}": 48.2 + step * EIGHTY_METRES_NORTH for step in range(3)}
    # t0 and t2 are 160 m apart but linked through t1; t_far is 300 m beyond t2.
    positions = make_positions(row | {"t_far": row["t2"] + 0.002714})
    places = assign_places(positions)
    assert places["t0"] == places["t1"] == places["t2"]
    assert places["t_far"] != places["t0"]
    assert places.nunique() == 2


def test_tree_without_gps_gets_its_own_place():
    positions = make_positions({"a": 48.2, "b": 48.2, "no_gps_1": np.nan, "no_gps_2": np.nan})
    places = assign_places(positions)
    assert places["a"] == places["b"]
    assert places.nunique() == 3


def test_position_is_the_median_over_the_photos_of_a_tree():
    samples = pd.DataFrame(
        {
            "tree_id": ["t1", "t1", "t1", "t2"],
            "image_kind": ["photo", "photo", "photo", "photo"],
            "media_id": ["p1", "p2", "glitch", "p3"],
        }
    )
    media = pd.DataFrame(
        {
            "media_id": ["p1", "p2", "glitch", "p3"],
            "latitude": [48.2000, 48.2002, 48.9, np.nan],
            "longitude": [16.3700, 16.3702, 16.9, np.nan],
        }
    )
    positions = tree_positions(samples, media)
    assert positions.loc["t1", "latitude"] == pytest.approx(48.2002)
    assert positions.loc["t1", "longitude"] == pytest.approx(16.3702)
    assert positions.loc["t2"].isna().all()


def test_unknown_media_fails_loudly():
    samples = pd.DataFrame({"tree_id": ["t1"], "image_kind": ["photo"], "media_id": ["gone"]})
    media = pd.DataFrame({"media_id": ["p1"], "latitude": [48.2], "longitude": [16.37]})
    with pytest.raises(ValueError, match="gone"):
        tree_positions(samples, media)

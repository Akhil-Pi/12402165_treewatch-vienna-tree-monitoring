"""Candidate register trees for each visit, for the owner's manual matching.

GPS records where the photographer stood, usually 10 to 15 m from the tree, and photo
GPS jumps 25 to 60 m in parks, so the nearest tree is often wrong. GPS only builds a
shortlist; the owner picks the tree and records it in manifests/tree_matches.csv.
"""

import pandas as pd

from treewatch.geo import distance_metres

CANDIDATE_RADIUS_METRES = 50

TREE_MATCHES_COLUMNS = ["visit_id", "baum_id", "confidence", "notes"]
MATCH_CONFIDENCE_VALUES = ["sure", "unsure", "no_tree"]

CANDIDATE_REGISTER_COLUMNS = [
    "baum_id",
    "species",
    "genus",
    "trunk_circumference_cm",
    "height_class",
    "crown_class",
    "planting_year",
    "latitude",
    "longitude",
]


def visit_positions(visits: pd.DataFrame, media: pd.DataFrame) -> pd.DataFrame:
    """Median photo position per visit; video GPS (rounded to ~5 m) only if there is no photo."""
    files = visits[["visit_id", "media_id", "media_kind"]].merge(
        media[["media_id", "latitude", "longitude"]], on="media_id", validate="1:1"
    )
    files = files.dropna(subset=["latitude", "longitude"])
    photo_positions = (
        files[files["media_kind"] == "photo"]
        .groupby("visit_id")[["latitude", "longitude"]]
        .median()
        .assign(position_source="photos")
    )
    any_file_positions = (
        files.groupby("visit_id")[["latitude", "longitude"]]
        .median()
        .assign(position_source="video")
    )
    without_photo = any_file_positions.index.difference(photo_positions.index)
    positions = pd.concat([photo_positions, any_file_positions.loc[without_photo]])
    visit_order = pd.unique(visits["visit_id"])
    return (
        positions.reindex([v for v in visit_order if v in positions.index])
        .rename_axis("visit_id")
        .reset_index()
    )


def find_candidate_trees(
    positions: pd.DataFrame,
    register: pd.DataFrame,
    radius_metres: float = CANDIDATE_RADIUS_METRES,
) -> pd.DataFrame:
    """All register trees within the radius of each visit position, nearest first, ranked from 1."""
    tables = []
    for visit in positions.itertuples(index=False):
        distances = distance_metres(
            visit.latitude, visit.longitude, register["latitude"], register["longitude"]
        )
        nearby = register.loc[distances <= radius_metres, CANDIDATE_REGISTER_COLUMNS].copy()
        nearby.insert(0, "distance_m", distances[distances <= radius_metres].round(1))
        nearby = nearby.sort_values(["distance_m", "baum_id"], kind="stable")
        nearby.insert(0, "rank", range(1, len(nearby) + 1))
        nearby.insert(0, "visit_id", visit.visit_id)
        tables.append(nearby)
    columns = ["visit_id", "rank", "distance_m", *CANDIDATE_REGISTER_COLUMNS]
    if not tables:
        return pd.DataFrame(columns=columns)
    return pd.concat(tables, ignore_index=True)[columns]


def tree_matches_template(visits: pd.DataFrame) -> pd.DataFrame:
    """An empty tree_matches table with one row per visit, for the owner to fill in."""
    template = pd.DataFrame({"visit_id": pd.unique(visits["visit_id"])})
    for column in TREE_MATCHES_COLUMNS[1:]:
        template[column] = ""
    return template

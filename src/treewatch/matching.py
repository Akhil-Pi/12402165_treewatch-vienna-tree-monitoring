"""Candidate register trees for each visit, for the owner's manual matching.

GPS records where the photographer stood, usually 10 to 15 m from the tree, and photo
GPS jumps 25 to 60 m in parks, so the nearest tree is often wrong. GPS only builds a
shortlist; the owner picks the tree and records it in manifests/tree_matches.csv.
"""

from pathlib import Path

import pandas as pd

from treewatch.geo import distance_metres
from treewatch.register import check_required_columns

CANDIDATE_RADIUS_METRES = 50

# owner_genus: the genus the owner identified for a tree that is not in the register
# (no_tree). It may add training data; evaluation labels still come only from the register.
OWNER_GENUS_COLUMN = "owner_genus"
REQUIRED_TREE_MATCHES_COLUMNS = ["visit_id", "baum_id", "confidence", "notes"]
TREE_MATCHES_COLUMNS = [*REQUIRED_TREE_MATCHES_COLUMNS, OWNER_GENUS_COLUMN]
# genus_only: the genus is certain but not which tree; baum_id names a likely tree of that
# genus, so only its genus is used as a label later, never its size.
MATCH_CONFIDENCE_VALUES = ["sure", "genus_only", "unsure", "no_tree"]
CONFIDENCE_NEEDS_BAUM_ID = {"sure", "genus_only", "unsure"}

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


def read_tree_matches(path: Path) -> pd.DataFrame:
    """Read the owner's tree_matches.csv as text; empty cells become "".

    Files from before the owner_genus column still load, with that column empty.
    """
    matches = pd.read_csv(path, dtype=str, keep_default_na=False)
    check_required_columns(matches, REQUIRED_TREE_MATCHES_COLUMNS, str(path))
    if OWNER_GENUS_COLUMN not in matches.columns:
        matches[OWNER_GENUS_COLUMN] = ""
    return matches.apply(lambda column: column.str.strip())


def validate_tree_matches(
    matches: pd.DataFrame,
    visits: pd.DataFrame,
    register: pd.DataFrame,
    candidates: pd.DataFrame,
) -> tuple[list[str], list[str]]:
    """Check tree_matches.csv against visits and the register; returns (errors, warnings).

    A row with neither confidence nor baum_id is a visit not matched yet, which is fine.
    """
    errors: list[str] = []
    warnings: list[str] = []
    known_visits = set(visits["visit_id"])
    known_trees = set(register["baum_id"].astype("int64"))
    known_genera = set(register["genus"].dropna())
    owner_genera = matches.get(OWNER_GENUS_COLUMN, pd.Series("", index=matches.index))
    candidate_pairs = set(zip(candidates["visit_id"], candidates["baum_id"], strict=True))

    for row, owner_genus in zip(matches.itertuples(index=False), owner_genera, strict=True):
        where = f"{row.visit_id or '(no visit_id)'}"
        if owner_genus and row.confidence != "no_tree":
            errors.append(f"{where}: owner_genus is only for no_tree rows")
        if owner_genus and owner_genus not in known_genera:
            errors.append(f"{where}: owner_genus '{owner_genus}' is not a genus in the register")
        if row.visit_id not in known_visits:
            errors.append(f"{where}: visit_id is not in visits.csv")
        if row.confidence and row.confidence not in MATCH_CONFIDENCE_VALUES:
            errors.append(
                f"{where}: confidence '{row.confidence}' is not one of {MATCH_CONFIDENCE_VALUES}"
            )
        if not row.baum_id:
            if row.confidence in CONFIDENCE_NEEDS_BAUM_ID:
                errors.append(f"{where}: confidence '{row.confidence}' needs a baum_id")
            continue
        if row.confidence == "no_tree":
            errors.append(f"{where}: no_tree must not have a baum_id")
        elif not row.confidence:
            errors.append(f"{where}: baum_id {row.baum_id} has no confidence")
        if not row.baum_id.isdigit():
            errors.append(f"{where}: baum_id '{row.baum_id}' is not a whole number")
            continue
        if int(row.baum_id) not in known_trees:
            errors.append(f"{where}: baum_id {row.baum_id} is not in the cleaned register")
        elif (row.visit_id, int(row.baum_id)) not in candidate_pairs:
            warnings.append(
                f"{where}: baum_id {row.baum_id} is outside this visit's candidate list"
            )

    duplicated_visits = matches.loc[matches["visit_id"].duplicated(), "visit_id"].unique()
    errors.extend(f"{visit_id}: more than one row" for visit_id in duplicated_visits)

    missing_visits = sorted(known_visits - set(matches["visit_id"]))
    if missing_visits:
        warnings.append(f"{len(missing_visits)} visits have no row: {missing_visits}")

    with_tree = matches[matches["baum_id"] != ""]
    shared = with_tree.groupby("baum_id")["visit_id"].apply(list)
    for baum_id, visit_ids in shared[shared.map(len) > 1].items():
        warnings.append(f"baum_id {baum_id} is used by several visits: {visit_ids}")
    return errors, warnings


def is_match_complete(matches: pd.DataFrame) -> pd.Series:
    """A visit is done when it is no_tree, or has a confidence and a baum_id."""
    return (matches["confidence"] == "no_tree") | (
        matches["confidence"].isin(CONFIDENCE_NEEDS_BAUM_ID) & (matches["baum_id"] != "")
    )


def genus_summary(candidates: pd.DataFrame) -> str:
    """Genera among one visit's candidates with counts and trunk range, most common first."""
    if candidates.empty:
        return ""
    parts = []
    by_genus = candidates.groupby("genus")["trunk_circumference_cm"].agg(["size", "min", "max"])
    for genus, row in by_genus.sort_values("size", ascending=False, kind="stable").iterrows():
        if pd.isna(row["min"]):
            trunk = "trunk unknown"
        elif row["min"] == row["max"]:
            trunk = f"trunk {int(row['min'])} cm"
        else:
            trunk = f"trunk {int(row['min'])}-{int(row['max'])} cm"
        parts.append(f"{genus} {row['size']} ({trunk})")
    return ", ".join(parts)


def match_statistics(
    matches: pd.DataFrame, positions: pd.DataFrame, register: pd.DataFrame
) -> pd.DataFrame:
    """Distance and distance rank of each matched tree, counted over all register trees.

    Rank 1 means the nearest register tree was the right one; this measures how often
    automatic nearest-tree matching would have worked.
    """
    matched = matches[
        matches["confidence"].isin(CONFIDENCE_NEEDS_BAUM_ID) & (matches["baum_id"] != "")
    ]
    position_by_visit = positions.set_index("visit_id")
    tree_by_id = register.set_index("baum_id")
    rows = []
    for match in matched.itertuples(index=False):
        if match.visit_id not in position_by_visit.index:
            continue
        visit = position_by_visit.loc[match.visit_id]
        tree = tree_by_id.loc[int(match.baum_id)]
        distances = distance_metres(
            visit["latitude"], visit["longitude"], register["latitude"], register["longitude"]
        )
        distance = float(
            distance_metres(
                visit["latitude"], visit["longitude"], tree["latitude"], tree["longitude"]
            )
        )
        rows.append(
            {
                "visit_id": match.visit_id,
                "baum_id": int(match.baum_id),
                "confidence": match.confidence,
                "distance_m": round(distance, 1),
                "distance_rank": int((distances < distance).sum()) + 1,
            }
        )
    return pd.DataFrame(
        rows, columns=["visit_id", "baum_id", "confidence", "distance_m", "distance_rank"]
    )

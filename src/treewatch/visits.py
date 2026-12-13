"""Group the files of each walk into visits: all photos and videos of one tree.

Ported from notebooks/03_tree_visits.ipynb. The notebook split on GPS moves over 15 m,
but photo GPS of one tree jumps 25 to 60 m in parks, so here GPS is only a safety net
and the capture routine (photos first, then one video) does most of the work. The owner's
review showed a closing photo after the video is common too; overrides correct those visits.
"""

from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

from treewatch.geo import distance_metres
from treewatch.register import check_required_columns

OVERRIDE_ACTIONS = {"new_visit", "same_visit", "exclude", "join"}
OVERRIDE_COLUMNS = ["media_id", "action", "note"]
# Optional column: the file whose visit a "join" file belongs to. Needed when the owner
# photographed two trees alternately, so one visit's files are not contiguous in time.
JOIN_TARGET_COLUMN = "join_media_id"

REASON_FIRST_FILE = "first file of walk"
REASON_LONG_GAP = "long gap"
REASON_PHOTO_AFTER_VIDEO = "photo after video"
REASON_PHOTO_GPS_JUMP = "photo GPS jump"
REASON_OVERRIDE = "override"

VISIT_COLUMNS = [
    "media_id",
    "visit_id",
    "position_in_visit",
    "walk_date",
    "media_kind",
    "lens",
    "new_visit_reason",
]


@dataclass(frozen=True)
class VisitGroupingRules:
    """When a file starts a new visit."""

    new_visit_gap_seconds: float = 120
    # Capture routine: photos of a tree first, then one video, then the next tree.
    photo_after_video_starts_visit: bool = True
    # Safety net only: photo GPS of one tree jumps 25 to 60 m in parks, so smaller
    # moves never split a visit. Measured photo to photo because video GPS is rounded.
    large_jump_metres: float = 60


@dataclass(frozen=True)
class VisitFlagRules:
    """When a visit is flagged for a closer look on the review page (never split)."""

    photo_spread_metres: float = 25
    max_photos: int = 4
    max_minutes: float = 5


def file_end_times(media: pd.DataFrame) -> pd.Series:
    """A photo ends when it starts; a video ends duration_s seconds later."""
    return media["captured_at_utc"] + pd.to_timedelta(media["duration_s"].fillna(0), unit="s")


def distance_to_previous_photo(media: pd.DataFrame) -> pd.Series:
    """For each photo, metres from the previous photo of the same walk (NaN for videos)."""
    photos = media[media["media_kind"] == "photo"]
    previous = photos.groupby("walk_date")[["latitude", "longitude"]].shift(1)
    distances = pd.Series(np.nan, index=media.index)
    distances[photos.index] = distance_metres(
        previous["latitude"], previous["longitude"], photos["latitude"], photos["longitude"]
    )
    return distances


def new_visit_reasons(media: pd.DataFrame, rules: VisitGroupingRules) -> pd.Series:
    """Name the rule that starts a new visit at each file, or "" if it continues one.

    `media` must be sorted by walk and capture time.
    """
    previous = media.groupby("walk_date")[["media_kind"]].shift(1)
    previous_end = file_end_times(media).groupby(media["walk_date"]).shift(1)
    gap_seconds = (media["captured_at_utc"] - previous_end).dt.total_seconds()

    first_of_walk = previous["media_kind"].isna()
    long_gap = gap_seconds > rules.new_visit_gap_seconds
    photo_after_video = (
        rules.photo_after_video_starts_visit
        & (previous["media_kind"] == "video")
        & (media["media_kind"] == "photo")
    )
    photo_jump = distance_to_previous_photo(media) > rules.large_jump_metres

    reasons = np.select(
        [first_of_walk, long_gap, photo_after_video, photo_jump],
        [REASON_FIRST_FILE, REASON_LONG_GAP, REASON_PHOTO_AFTER_VIDEO, REASON_PHOTO_GPS_JUMP],
        default="",
    )
    return pd.Series(reasons, index=media.index)


def load_overrides(path: Path) -> pd.DataFrame:
    """Read the owner's visit_overrides.csv; a missing file means no overrides."""
    if not path.exists():
        return pd.DataFrame(columns=[*OVERRIDE_COLUMNS, JOIN_TARGET_COLUMN])
    overrides = pd.read_csv(path, dtype=str).fillna("")
    check_required_columns(overrides, OVERRIDE_COLUMNS, str(path))
    if JOIN_TARGET_COLUMN not in overrides.columns:
        overrides[JOIN_TARGET_COLUMN] = ""
    return overrides


def validate_overrides(overrides: pd.DataFrame, media: pd.DataFrame) -> None:
    """Fail loudly on unknown actions, unknown or duplicated files."""
    unknown_actions = sorted(set(overrides["action"]) - OVERRIDE_ACTIONS)
    if unknown_actions:
        raise ValueError(
            f"unknown override actions {unknown_actions}; use one of {sorted(OVERRIDE_ACTIONS)}"
        )
    unknown_files = sorted(set(overrides["media_id"]) - set(media["media_id"]))
    if unknown_files:
        raise ValueError(f"overrides name files that are not in media.csv: {unknown_files}")
    duplicated = overrides.loc[overrides["media_id"].duplicated(), "media_id"].tolist()
    if duplicated:
        raise ValueError(f"more than one override for: {duplicated}")
    validate_join_targets(overrides, media)


def validate_join_targets(overrides: pd.DataFrame, media: pd.DataFrame) -> None:
    """A join needs a target that is a kept, non-join file; other actions take no target."""
    targets = overrides.get(JOIN_TARGET_COLUMN, pd.Series("", index=overrides.index))
    is_join = overrides["action"] == "join"
    stray_targets = overrides.loc[~is_join & (targets != ""), "media_id"].tolist()
    if stray_targets:
        raise ValueError(f"{JOIN_TARGET_COLUMN} is only for action join: {stray_targets}")
    missing_targets = overrides.loc[is_join & (targets == ""), "media_id"].tolist()
    if missing_targets:
        raise ValueError(f"join needs a {JOIN_TARGET_COLUMN}: {missing_targets}")
    unknown_targets = sorted(set(targets[is_join]) - set(media["media_id"]))
    if unknown_targets:
        raise ValueError(f"join targets that are not in media.csv: {unknown_targets}")
    action_of = overrides.set_index("media_id")["action"]
    bad_targets = sorted(
        target for target in targets[is_join] if action_of.get(target) in {"join", "exclude"}
    )
    if bad_targets:
        raise ValueError(f"join targets must not be joined or excluded themselves: {bad_targets}")


def group_visits(
    media: pd.DataFrame,
    overrides: pd.DataFrame | None = None,
    rules: VisitGroupingRules | None = None,
) -> pd.DataFrame:
    """Assign every kept file to a visit; overrides always win over the rules."""
    rules = rules or VisitGroupingRules()
    overrides = overrides if overrides is not None else pd.DataFrame(columns=OVERRIDE_COLUMNS)
    validate_overrides(overrides, media)

    media = media.sort_values(["walk_date", "captured_at_utc"], kind="stable").reset_index(
        drop=True
    )
    reasons = new_visit_reasons(media, rules)
    actions = media["media_id"].map(overrides.set_index("media_id")["action"])

    joins_first_of_walk = actions.isin({"same_visit", "join"}) & (reasons == REASON_FIRST_FILE)
    if joins_first_of_walk.any():
        raise ValueError(
            "same_visit and join cannot apply to the first file of a walk: "
            f"{media.loc[joins_first_of_walk, 'media_id'].tolist()}"
        )
    is_join = actions == "join"
    reasons = reasons.mask(actions == "new_visit", REASON_OVERRIDE)
    reasons = reasons.mask(actions == "same_visit", "")
    # A joined file neither starts a visit nor counts towards the one running at its
    # time; it takes the visit number of its target instead.
    reasons = reasons.mask(is_join, "")

    # Number visits before dropping excluded files, so that an excluded first file
    # passes its visit (and the reason it started) on to the next file instead of
    # merging that file into the previous visit.
    visit_number = (reasons != "").cumsum()
    if is_join.any():
        join_targets = media["media_id"].map(overrides.set_index("media_id")[JOIN_TARGET_COLUMN])
        number_of_file = pd.Series(visit_number.to_numpy(), index=media["media_id"])
        walk_of_file = pd.Series(media["walk_date"].to_numpy(), index=media["media_id"])
        cross_walk = is_join & (join_targets.map(walk_of_file) != media["walk_date"])
        if cross_walk.any():
            raise ValueError(
                "join targets must be on the same walk: "
                f"{media.loc[cross_walk, 'media_id'].tolist()}"
            )
        visit_number = visit_number.mask(is_join, join_targets.map(number_of_file)).astype(int)
    visit_reason = reasons.groupby(visit_number).transform("first")
    kept = actions != "exclude"
    visits = media.loc[kept, ["media_id", "walk_date", "media_kind", "lens"]].copy()
    kept_visit_number = visit_number[kept]

    first_file = visits.groupby(kept_visit_number)["media_id"].transform("first")
    visits["visit_id"] = "v_" + first_file.map(lambda name: PurePosixPath(name).stem)
    visits["position_in_visit"] = visits.groupby("visit_id").cumcount() + 1
    visits["new_visit_reason"] = visit_reason[kept].where(visits["position_in_visit"] == 1, "")
    return visits.reset_index(drop=True)[VISIT_COLUMNS]


def photo_spread_metres(files: pd.DataFrame) -> float:
    """Largest distance between two photos of one visit (0 with fewer than two photos)."""
    photos = files[files["media_kind"] == "photo"].dropna(subset=["latitude", "longitude"])
    if len(photos) < 2:
        return 0.0
    latitudes = photos["latitude"].to_numpy()
    longitudes = photos["longitude"].to_numpy()
    distances = distance_metres(
        latitudes[:, None], longitudes[:, None], latitudes[None, :], longitudes[None, :]
    )
    return float(distances.max())


def visit_flags(visit: pd.Series, rules: VisitFlagRules) -> str:
    """Comma-separated reasons why a visit needs a closer look."""
    flags = []
    if visit["photo_spread_m"] > rules.photo_spread_metres:
        flags.append("GPS spread")
    if visit["photos"] > rules.max_photos:
        flags.append("many photos")
    if visit["videos"] == 0:
        flags.append("no video")
    if visit["photos"] == 0:
        flags.append("no photo")
    if visit["minutes"] > rules.max_minutes:
        flags.append("long")
    return ", ".join(flags)


def summarise_visits(
    visits: pd.DataFrame, media: pd.DataFrame, rules: VisitFlagRules | None = None
) -> pd.DataFrame:
    """One row per visit: counts, duration, photo GPS spread and review flags."""
    rules = rules or VisitFlagRules()
    files = visits.merge(
        media.drop(columns=["walk_date", "media_kind", "lens"]), on="media_id", validate="1:1"
    )
    files["ended_at_utc"] = file_end_times(files)
    files["is_photo"] = files["media_kind"] == "photo"
    files["is_ultrawide_photo"] = files["is_photo"] & (files["lens"] == "ultrawide")

    summary = files.groupby("visit_id", sort=False).agg(
        walk_date=("walk_date", "first"),
        started_at_local=("captured_at_local", "first"),
        new_visit_reason=("new_visit_reason", "first"),
        files=("media_id", "size"),
        photos=("is_photo", "sum"),
        ultrawide_photos=("is_ultrawide_photo", "sum"),
        started_at_utc=("captured_at_utc", "min"),
        ended_at_utc=("ended_at_utc", "max"),
    )
    summary["videos"] = summary["files"] - summary["photos"]
    duration = summary["ended_at_utc"] - summary["started_at_utc"]
    summary["minutes"] = (duration.dt.total_seconds() / 60).round(1)
    summary["photo_spread_m"] = (
        files.groupby("visit_id", sort=False)[["media_kind", "latitude", "longitude"]]
        .apply(photo_spread_metres)
        .round(1)
    )
    summary["flags"] = summary.apply(visit_flags, axis=1, rules=rules)
    return summary.reset_index()


def read_visit_table(path: Path) -> pd.DataFrame:
    """Read visits.csv back; continuing files have an empty new_visit_reason."""
    visits = pd.read_csv(path, dtype={"new_visit_reason": str})
    check_required_columns(visits, VISIT_COLUMNS, str(path))
    visits["new_visit_reason"] = visits["new_visit_reason"].fillna("")
    return visits

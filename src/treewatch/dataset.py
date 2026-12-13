"""Labelled samples: one row per image (photo or video frame) of a matched tree.

Register trees (sure or genus_only matches) take every label from the register via baum_id;
size labels only from sure matches. Trees outside the register take the owner's genus and
are extra training data only (see splits.py).
"""

import pandas as pd

from treewatch.splits import assign_splits

MIN_REGISTER_TREES_PER_CLASS = 5
OTHER_CLASS = "Other"
GENUS_LABEL_CONFIDENCES = ["sure", "genus_only"]
SIZE_LABEL_CONFIDENCE = "sure"
SIZE_LABEL_COLUMNS = ["trunk_circumference_cm", "height_class", "crown_class"]

LABEL_SOURCE_REGISTER = "register"
LABEL_SOURCE_OWNER = "owner"

SAMPLE_COLUMNS = [
    "sample_id",
    "image_kind",
    "media_id",
    "frame_index",
    "image_path",
    "lens",
    "visit_id",
    "tree_id",
    "baum_id",
    "label_source",
    "match_confidence",
    "species",
    "genus",
    "genus_class",
    "trunk_circumference_cm",
    "height_class",
    "crown_class",
    "split",
    "fold",
]


def labelled_visits(matches: pd.DataFrame) -> pd.DataFrame:
    """Visits that give a label: register matches, and no_tree rows with an owner genus."""
    is_register = matches["confidence"].isin(GENUS_LABEL_CONFIDENCES) & (matches["baum_id"] != "")
    is_owner = (matches["confidence"] == "no_tree") & (matches["owner_genus"] != "")
    register_rows = matches[is_register].assign(
        label_source=LABEL_SOURCE_REGISTER,
        baum_id=lambda rows: rows["baum_id"].astype("int64"),
        tree_id=lambda rows: "baum_" + rows["baum_id"].astype(str),
    )
    owner_rows = matches[is_owner].assign(
        label_source=LABEL_SOURCE_OWNER,
        baum_id=pd.NA,
        tree_id=lambda rows: "visit_" + rows["visit_id"],
    )
    columns = ["visit_id", "tree_id", "baum_id", "label_source", "confidence", "owner_genus"]
    return pd.concat([register_rows[columns], owner_rows[columns]], ignore_index=True)


def tree_labels(visits_with_labels: pd.DataFrame, register: pd.DataFrame) -> pd.DataFrame:
    """One row per tree with its labels; a tree seen in several visits keeps its best match."""
    trees = visits_with_labels.copy()
    trees["confidence_rank"] = trees["confidence"].map({"sure": 0}).fillna(1)
    trees = trees.sort_values(["tree_id", "confidence_rank"]).drop_duplicates("tree_id")
    trees = trees.rename(columns={"confidence": "match_confidence"})

    register_labels = register.set_index("baum_id")[["species", "genus", *SIZE_LABEL_COLUMNS]]
    is_register = trees["label_source"] == LABEL_SOURCE_REGISTER
    unknown = set(trees.loc[is_register, "baum_id"]) - set(register_labels.index)
    if unknown:
        raise ValueError(f"baum_id not in the cleaned register: {sorted(unknown)}")
    labels = register_labels.reindex(trees["baum_id"].where(is_register)).reset_index(drop=True)
    trees = pd.concat([trees.reset_index(drop=True), labels], axis=1)
    trees.loc[~is_register.to_numpy(), "genus"] = trees.loc[~is_register.to_numpy(), "owner_genus"]
    no_size_labels = (trees["match_confidence"] != SIZE_LABEL_CONFIDENCE).to_numpy()
    for column in SIZE_LABEL_COLUMNS:
        trees[column] = trees[column].astype("Float64")
        trees.loc[no_size_labels, column] = pd.NA
    return trees.drop(columns=["confidence_rank", "owner_genus"])


def genus_classes(trees: pd.DataFrame) -> list[str]:
    """Genera with at least MIN_REGISTER_TREES_PER_CLASS register trees, then Other.

    Only register trees count, because only they are evaluated.
    """
    register_trees = trees[trees["label_source"] == LABEL_SOURCE_REGISTER]
    counts = register_trees["genus"].value_counts()
    named = sorted(counts[counts >= MIN_REGISTER_TREES_PER_CLASS].index)
    return [*named, OTHER_CLASS]


def classes_from_samples(samples: pd.DataFrame) -> list[str]:
    """The genus classes in report order: named classes alphabetically, then Other."""
    named = sorted(set(samples["genus_class"]) - {OTHER_CLASS})
    return [*named, OTHER_CLASS]


def build_samples(
    matches: pd.DataFrame,
    visits: pd.DataFrame,
    media: pd.DataFrame,
    frames: pd.DataFrame,
    register: pd.DataFrame,
) -> pd.DataFrame:
    """Join matches, visits, photos, video frames and register labels into one sample table."""
    visits_with_labels = labelled_visits(matches)
    trees = tree_labels(visits_with_labels, register)
    classes = genus_classes(trees)
    trees["genus_class"] = trees["genus"].where(trees["genus"].isin(classes), OTHER_CLASS)
    trees = assign_splits(trees)

    files = visits[["media_id", "visit_id"]].merge(
        media[["media_id", "media_kind", "relative_path", "lens"]], on="media_id", validate="1:1"
    )
    photos = files[files["media_kind"] == "photo"].assign(
        image_kind="photo", frame_index=pd.NA, image_path=lambda rows: rows["relative_path"]
    )
    video_frames = (
        files[files["media_kind"] == "video"]
        .drop(columns="relative_path")
        .merge(frames[["media_id", "frame_index", "relative_path"]], on="media_id")
        .assign(image_kind="frame", image_path=lambda rows: rows["relative_path"])
    )
    images = pd.concat([photos, video_frames], ignore_index=True)
    images = images.merge(visits_with_labels[["visit_id", "tree_id"]], on="visit_id")
    samples = images.merge(trees.drop(columns="visit_id"), on="tree_id", validate="m:1")
    samples["frame_index"] = samples["frame_index"].astype("Int64")
    samples["baum_id"] = samples["baum_id"].astype("Int64")
    samples["sample_id"] = samples["media_id"].where(
        samples["image_kind"] == "photo",
        samples["media_id"] + "#" + samples["frame_index"].astype(str).str.zfill(5),
    )
    samples = samples.sort_values(["tree_id", "image_kind", "media_id", "frame_index"])
    return samples.reset_index(drop=True)[SAMPLE_COLUMNS]


def read_samples(path) -> pd.DataFrame:
    """Read labelled_samples.csv with nullable integer columns."""
    return pd.read_csv(
        path,
        dtype={
            "frame_index": "Int64",
            "baum_id": "Int64",
            "trunk_circumference_cm": "Float64",
            "height_class": "Float64",
            "crown_class": "Float64",
            "fold": "int64",
        },
        keep_default_na=True,
    )

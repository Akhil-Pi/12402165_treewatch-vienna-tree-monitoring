import pandas as pd

from treewatch.dataset import build_samples, genus_classes, labelled_visits, tree_labels


def make_register(genera_by_id: dict[int, str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "baum_id": list(genera_by_id),
            "species": [f"{genus} spec." for genus in genera_by_id.values()],
            "genus": list(genera_by_id.values()),
            "trunk_circumference_cm": 120.0,
            "height_class": 3.0,
            "crown_class": 2.0,
        }
    )


def make_matches(rows) -> pd.DataFrame:
    """rows: (visit_id, baum_id, confidence, owner_genus)."""
    return pd.DataFrame(
        [(visit, baum_id, confidence, "", owner) for visit, baum_id, confidence, owner in rows],
        columns=["visit_id", "baum_id", "confidence", "notes", "owner_genus"],
    )


def make_files(visit_ids):
    """Each visit: one photo and one video; each video has two frames."""
    visits = pd.DataFrame(
        [(f"{visit}_p.jpg", visit) for visit in visit_ids]
        + [(f"{visit}_v.mp4", visit) for visit in visit_ids],
        columns=["media_id", "visit_id"],
    )
    media = pd.DataFrame(
        {
            "media_id": visits["media_id"],
            "media_kind": ["photo"] * len(visit_ids) + ["video"] * len(visit_ids),
            "relative_path": "data/raw/" + visits["media_id"],
            "lens": "main",
        }
    )
    frames = pd.DataFrame(
        [
            (f"{visit}_v.mp4", index, f"frames/{visit}/{index}.jpg")
            for visit in visit_ids
            for index in (0, 30)
        ],
        columns=["media_id", "frame_index", "relative_path"],
    )
    return visits, media, frames


# Six Acer trees make a class; one Tilia tree goes to Other.
REGISTER = make_register({**{100 + index: "Acer" for index in range(6)}, 200: "Tilia"})


def standard_matches():
    rows = [(f"v_{index}", str(100 + index), "genus_only", "") for index in range(6)]
    rows[0] = ("v_0", "100", "sure", "")
    rows += [
        ("v_tilia", "200", "sure", ""),
        ("v_unsure", "101", "unsure", ""),
        ("v_owner", "", "no_tree", "Quercus"),
        ("v_none", "", "no_tree", ""),
        ("v_open", "", "", ""),
    ]
    return make_matches(rows)


def build():
    matches = standard_matches()
    visits, media, frames = make_files(matches["visit_id"])
    return build_samples(matches, visits, media, frames, REGISTER)


def test_labels_come_from_the_register_and_size_only_from_sure_matches():
    trees = build().drop_duplicates("tree_id").set_index("tree_id")
    assert trees.loc["baum_200", "genus"] == "Tilia"
    assert trees.loc["baum_100", "trunk_circumference_cm"] == 120
    assert pd.isna(trees.loc["baum_101", "trunk_circumference_cm"])


def test_unsure_and_no_tree_without_genus_and_open_rows_give_no_samples():
    visits = set(build()["visit_id"])
    assert {"v_unsure", "v_none", "v_open"}.isdisjoint(visits)


def test_owner_genus_trees_are_extra_training_data():
    owner = build().query("label_source == 'owner'")
    assert set(owner["tree_id"]) == {"visit_v_owner"}
    assert set(owner["genus"]) == {"Quercus"}
    assert set(owner["split"]) == {"extra"}


def test_classes_count_register_trees_and_small_genera_become_other():
    samples = build()
    trees = samples.drop_duplicates("tree_id").set_index("tree_id")
    assert trees.loc["baum_100", "genus_class"] == "Acer"
    assert trees.loc["baum_200", "genus_class"] == "Other"
    assert trees.loc["visit_v_owner", "genus_class"] == "Other"


def test_each_photo_and_frame_is_one_sample():
    samples = build()
    tree = samples[samples["tree_id"] == "baum_100"]
    assert sorted(tree["image_kind"]) == ["frame", "frame", "photo"]
    assert sorted(tree["sample_id"]) == ["v_0_p.jpg", "v_0_v.mp4#00000", "v_0_v.mp4#00030"]


def test_a_tree_seen_in_two_visits_is_one_tree_with_its_best_match():
    matches = make_matches([("v_a", "100", "genus_only", ""), ("v_b", "100", "sure", "")])
    trees = tree_labels(labelled_visits(matches), REGISTER)
    assert len(trees) == 1
    assert trees.loc[0, "match_confidence"] == "sure"


def test_owner_trees_do_not_count_towards_classes():
    trees = pd.DataFrame(
        {"label_source": ["owner"] * 5 + ["register"], "genus": ["Quercus"] * 5 + ["Acer"]}
    )
    assert genus_classes(trees) == ["Other"]

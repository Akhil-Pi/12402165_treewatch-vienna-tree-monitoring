import pandas as pd

from treewatch.splits import NO_FOLD, assign_splits, is_test_tree


def make_trees(baum_ids, genus_classes=None, owner_visits=()):
    genus_classes = genus_classes or ["Acer"] * len(baum_ids)
    register = pd.DataFrame(
        {
            "tree_id": [f"baum_{baum_id}" for baum_id in baum_ids],
            "baum_id": pd.array(baum_ids, dtype="Int64"),
            "label_source": "register",
            "genus_class": genus_classes,
        }
    )
    owner = pd.DataFrame(
        {
            "tree_id": [f"visit_{visit}" for visit in owner_visits],
            "baum_id": pd.array([pd.NA] * len(owner_visits), dtype="Int64"),
            "label_source": "owner",
            "genus_class": "Acer",
        }
    )
    return pd.concat([register, owner], ignore_index=True)


def test_test_split_is_sticky_when_trees_are_added():
    before = {baum_id: is_test_tree(baum_id) for baum_id in range(1000)}
    trees = assign_splits(make_trees(list(range(2000))))
    after = trees.set_index("baum_id")["split"].eq("test")
    assert all(after[baum_id] == is_test for baum_id, is_test in before.items())


def test_test_share_is_about_twenty_percent():
    share = sum(is_test_tree(baum_id) for baum_id in range(1, 1001)) / 1000
    assert 0.16 < share < 0.24


def test_every_tree_is_in_one_split_and_cv_trees_in_one_fold():
    classes = ["Acer", "Tilia", "Other"] * 40
    trees = assign_splits(make_trees(list(range(120)), classes))
    assert trees["tree_id"].is_unique
    in_cv = trees[trees["split"] == "cv"]
    assert set(in_cv["fold"]) == {0, 1, 2, 3, 4}
    assert (trees.loc[trees["split"] == "test", "fold"] == NO_FOLD).all()


def test_folds_are_stratified_by_class():
    classes = ["Acer", "Tilia"] * 60
    trees = assign_splits(make_trees(list(range(120)), classes))
    per_fold = pd.crosstab(trees.loc[trees["split"] == "cv", "fold"], trees["genus_class"])
    assert (per_fold > 0).all().all()


def test_owner_trees_are_extra_training_only():
    trees = assign_splits(make_trees(list(range(50)), owner_visits=["v_a", "v_b"]))
    owner = trees[trees["label_source"] == "owner"]
    assert (owner["split"] == "extra").all()
    assert (owner["fold"] == NO_FOLD).all()

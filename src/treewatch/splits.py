"""Train/test split and grouped cross-validation folds, decided per tree.

The test split is a sticky hash of baum_id: it depends only on the ID, so adding trees later
never moves an existing tree in or out of test. Trees identified only by the owner (no
register match) never enter test or a validation fold; they are extra training data.
"""

import hashlib
import warnings

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

TEST_SALT = "treewatch-test-v1"
TEST_FRACTION = 0.2
FOLD_COUNT = 5
FOLD_SEED = 0

SPLIT_TEST = "test"
SPLIT_CROSS_VALIDATION = "cv"
SPLIT_EXTRA_TRAINING = "extra"
NO_FOLD = -1


def is_test_tree(baum_id: int) -> bool:
    """True for about TEST_FRACTION of all IDs, always the same for one ID."""
    digest = hashlib.sha1(f"{TEST_SALT}:{int(baum_id)}".encode()).hexdigest()
    return int(digest[:8], 16) / 2**32 < TEST_FRACTION


def assign_splits(trees: pd.DataFrame) -> pd.DataFrame:
    """Add split and fold to a table with one row per tree.

    trees needs tree_id, baum_id (empty for owner-only trees), label_source and genus_class.
    Folds are stratified by genus_class over the register trees that are not in test.
    """
    if trees["tree_id"].duplicated().any():
        raise ValueError("assign_splits needs one row per tree")
    trees = trees.copy()
    is_register = trees["label_source"] == "register"
    is_test = is_register & trees["baum_id"].map(
        lambda baum_id: pd.notna(baum_id) and is_test_tree(baum_id)
    )
    trees["split"] = SPLIT_EXTRA_TRAINING
    trees.loc[is_register, "split"] = SPLIT_CROSS_VALIDATION
    trees.loc[is_test, "split"] = SPLIT_TEST
    trees["fold"] = NO_FOLD

    in_cross_validation = trees["split"] == SPLIT_CROSS_VALIDATION
    folds = tree_folds(trees[in_cross_validation], FOLD_SEED)
    trees.loc[in_cross_validation, "fold"] = folds.to_numpy()
    return trees


def tree_folds(trees: pd.DataFrame, seed: int, fold_count: int = FOLD_COUNT) -> pd.Series:
    """Fold number per tree_id for one shuffle, stratified by genus_class (one row per tree)."""
    splitter = StratifiedGroupKFold(n_splits=fold_count, shuffle=True, random_state=seed)
    with warnings.catch_warnings():
        # A class with fewer trees than folds cannot be in every fold; expected with about 70
        # trees, and the dataset report shows the trees per class and fold instead.
        warnings.filterwarnings("ignore", message="The least populated class")
        fold_rows = list(splitter.split(trees, trees["genus_class"], groups=trees["tree_id"]))
    folds = pd.Series(NO_FOLD, index=pd.Index(trees["tree_id"]), name="fold")
    for fold, (_, validation_rows) in enumerate(fold_rows):
        folds.iloc[validation_rows] = fold
    return folds

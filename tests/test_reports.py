import pandas as pd

from treewatch.reports import dataset_report, markdown_table


def test_markdown_table_formats_numbers_and_empty_cells():
    table = pd.DataFrame({"value": [0.12345, 1234.5], "note": ["a", None]}, index=["x", "y"])
    assert markdown_table(table.rename_axis("row")).splitlines() == [
        "| row | value | note |",
        "|---|---|---|",
        "| x | 0.123 | a |",
        "| y | 1234 |  |",
    ]


def test_dataset_report_lists_classes_splits_and_match_statistics():
    samples = pd.DataFrame(
        {
            "tree_id": ["baum_1", "baum_2", "visit_v"],
            "image_kind": ["photo", "frame", "photo"],
            "lens": ["main", "main", "ultrawide"],
            "label_source": ["register", "register", "owner"],
            "genus_class": ["Acer", "Other", "Acer"],
            "split": ["cv", "test", "extra"],
            "fold": [0, -1, -1],
            "trunk_circumference_cm": [100.0, None, None],
            "height_class": [2.0, None, None],
        }
    )
    matches = pd.DataFrame({"confidence": ["sure", "genus_only", "no_tree", ""]})
    statistics = pd.DataFrame({"distance_rank": [1, 3], "distance_m": [10.0, 60.0]})
    register = pd.DataFrame({"trunk_circumference_cm": [80.0, 120.0], "height_class": [2.0, 3.0]})
    report = dataset_report(samples, matches, statistics, register, ["Acer", "Other"])
    assert "Register trees: 2; trees with an owner-identified genus: 1" in report
    assert "| Acer | 1 | 0 | 1 | 2 | 0 |" in report
    assert "| all register matches | 2 | 50 | 2 | 35 | 50 |" in report

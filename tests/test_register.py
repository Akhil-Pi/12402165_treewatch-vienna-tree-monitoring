import pandas as pd
import pytest

from treewatch.register import clean_register

INSIDE_VIENNA = "POINT (16.37 48.21)"


def register_row(**overrides):
    """One valid register row; tests override the fields they are about."""
    row = {
        "BAUM_ID": 1,
        "SHAPE": INSIDE_VIENNA,
        "GATTUNG_ART": "Acer platanoides (Spitzahorn)",
        "STAMMUMFANG": 120,
        "BAUMHOEHE": 3,
        "KRONENDURCHMESSER": 2,
        "KRONENDURCHMESSER_TXT": "4-6 m",
        "PFLANZJAHR": 1990,
        "BEZIRK": 1,
        "GEBIETSGRUPPE": "MA 42",
    }
    row.update(overrides)
    return row


def make_register(*rows):
    return pd.DataFrame([register_row(BAUM_ID=index, **row) for index, row in enumerate(rows)])


def test_placeholder_rows_are_dropped():
    register = make_register({}, {"GATTUNG_ART": " Jungbaum wird gepflanzt "})
    assert clean_register(register)["baum_id"].tolist() == [0]


@pytest.mark.parametrize(
    ("source_column", "clean_column"),
    [
        ("PFLANZJAHR", "planting_year"),
        ("STAMMUMFANG", "trunk_circumference_cm"),
        ("BAUMHOEHE", "height_class"),
        ("KRONENDURCHMESSER", "crown_class"),
    ],
)
def test_zero_means_missing(source_column, clean_column):
    clean = clean_register(make_register({source_column: 0}, {}))
    assert pd.isna(clean.loc[0, clean_column])
    assert pd.notna(clean.loc[1, clean_column])


def test_trees_outside_vienna_are_dropped():
    register = make_register({}, {"SHAPE": "POINT (14.29 48.31)", "BEZIRK": None})
    assert clean_register(register)["baum_id"].tolist() == [0]


def test_crown_class_is_missing_when_code_and_text_disagree():
    register = make_register(
        {"KRONENDURCHMESSER": 4, "KRONENDURCHMESSER_TXT": ">21 m"},
        {"KRONENDURCHMESSER": 4, "KRONENDURCHMESSER_TXT": "10-12 m"},
    )
    clean = clean_register(register)
    assert pd.isna(clean.loc[0, "crown_class"])
    assert clean.loc[1, "crown_class"] == 4


def test_shape_is_parsed_longitude_first():
    clean = clean_register(make_register({"SHAPE": "POINT (16.36035 48.21146)"}))
    assert clean.loc[0, "longitude"] == pytest.approx(16.36035)
    assert clean.loc[0, "latitude"] == pytest.approx(48.21146)


def test_malformed_shape_fails_loudly():
    with pytest.raises(ValueError, match="SHAPE"):
        clean_register(make_register({"SHAPE": "LINESTRING (1 2, 3 4)"}))


def test_genus_is_the_first_word_of_the_species():
    clean = clean_register(
        make_register({"GATTUNG_ART": "Pyrus calleryana 'Chanticleer' (Zierbirne)"})
    )
    assert clean.loc[0, "genus"] == "Pyrus"


def test_missing_column_fails_loudly():
    register = make_register({}).drop(columns="STAMMUMFANG")
    with pytest.raises(ValueError, match="STAMMUMFANG"):
        clean_register(register)


def test_duplicate_tree_ids_fail_loudly():
    register = make_register({}, {})
    register["BAUM_ID"] = 7
    with pytest.raises(ValueError, match="unique"):
        clean_register(register)

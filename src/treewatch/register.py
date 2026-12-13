"""Load and clean the Vienna tree register (Baumkataster)."""

from pathlib import Path

import pandas as pd

from treewatch.geo import is_inside_vienna

REQUIRED_REGISTER_COLUMNS = [
    "BAUM_ID",
    "SHAPE",
    "GATTUNG_ART",
    "STAMMUMFANG",
    "BAUMHOEHE",
    "KRONENDURCHMESSER",
    "KRONENDURCHMESSER_TXT",
    "PFLANZJAHR",
    "BEZIRK",
    "GEBIETSGRUPPE",
]

PLACEHOLDER_SPECIES = "Jungbaum wird gepflanzt"

# The register stores "missing" as 0 in these columns, not as empty cells.
ZERO_MEANS_MISSING_COLUMNS = ["PFLANZJAHR", "STAMMUMFANG", "BAUMHOEHE", "KRONENDURCHMESSER"]

# Expected text for each crown class code; 17 trees disagree and their crown label is dropped.
CROWN_CLASS_TEXT = {
    1: "0-3 m",
    2: "4-6 m",
    3: "7-9 m",
    4: "10-12 m",
    5: "13-15 m",
    6: "16-18 m",
    7: "19-21 m",
    8: ">21 m",
}

HEIGHT_CLASS_TEXT = {
    1: "0-5 m",
    2: "6-10 m",
    3: "11-15 m",
    4: "16-20 m",
    5: "21-25 m",
    6: "26-30 m",
    7: "31-35 m",
    8: "> 35 m",
}

SHAPE_PATTERN = r"POINT \(([-\d.]+) ([-\d.]+)\)"

CLEAN_REGISTER_COLUMNS = [
    "baum_id",
    "latitude",
    "longitude",
    "species",
    "genus",
    "trunk_circumference_cm",
    "height_class",
    "crown_class",
    "planting_year",
    "district",
    "managing_department",
]


def check_required_columns(table: pd.DataFrame, required_columns: list[str], source: str) -> None:
    """Raise a ValueError naming every required column missing from a table."""
    missing_columns = [column for column in required_columns if column not in table.columns]
    if missing_columns:
        raise ValueError(f"{source} is missing columns: {missing_columns}")


def load_register(path: Path) -> pd.DataFrame:
    """Read the register CSV and check that every column the cleaning needs is present."""
    register = pd.read_csv(path, low_memory=False)
    check_required_columns(register, REQUIRED_REGISTER_COLUMNS, str(path))
    return register


def drop_placeholders(register: pd.DataFrame) -> pd.DataFrame:
    """Rule 1: drop rows that mark a planned tree, not a real one."""
    is_placeholder = register["GATTUNG_ART"].str.strip() == PLACEHOLDER_SPECIES
    return register[~is_placeholder]


def zero_to_missing(register: pd.DataFrame) -> pd.DataFrame:
    """Rule 2: treat 0 as missing in planting year, circumference, height and crown."""
    register = register.copy()
    for column in ZERO_MEANS_MISSING_COLUMNS:
        values = pd.to_numeric(register[column], errors="coerce").astype("Int64")
        register[column] = values.mask(values == 0)
    return register


def parse_shape(register: pd.DataFrame) -> pd.DataFrame:
    """Rule 5: parse `POINT (longitude latitude)` into latitude and longitude columns."""
    coordinates = register["SHAPE"].str.extract(SHAPE_PATTERN).astype(float)
    if coordinates.isna().any().any():
        raise ValueError("register has SHAPE values that are not 'POINT (longitude latitude)'")
    register = register.copy()
    register["longitude"] = coordinates[0]
    register["latitude"] = coordinates[1]
    return register


def drop_outside_vienna(register: pd.DataFrame) -> pd.DataFrame:
    """Rule 3: drop trees outside Vienna's bounding box (they have no district either)."""
    return register[is_inside_vienna(register["latitude"], register["longitude"])]


def drop_conflicting_crown_classes(register: pd.DataFrame) -> pd.DataFrame:
    """Rule 4: set the crown class to missing where its code and text disagree."""
    expected_text = register["KRONENDURCHMESSER"].map(CROWN_CLASS_TEXT)
    conflicting = expected_text.notna() & (
        register["KRONENDURCHMESSER_TXT"].str.strip() != expected_text
    )
    register = register.copy()
    register["KRONENDURCHMESSER"] = register["KRONENDURCHMESSER"].mask(conflicting)
    return register


def genus_from_species(species: pd.Series) -> pd.Series:
    """Rule 6: the genus is the first word of the Latin name."""
    return species.str.strip().str.split().str[0]


def clean_register(register: pd.DataFrame) -> pd.DataFrame:
    """Apply the six cleaning rules and return one row per real tree with English column names."""
    check_required_columns(register, REQUIRED_REGISTER_COLUMNS, "register")
    trees = drop_placeholders(register)
    trees = zero_to_missing(trees)
    trees = parse_shape(trees)
    # Rule 3 needs the parsed coordinates, so it runs after rule 5.
    trees = drop_outside_vienna(trees)
    trees = drop_conflicting_crown_classes(trees)

    clean = pd.DataFrame(
        {
            "baum_id": trees["BAUM_ID"].astype("int64"),
            "latitude": trees["latitude"],
            "longitude": trees["longitude"],
            "species": trees["GATTUNG_ART"].str.strip(),
            "genus": genus_from_species(trees["GATTUNG_ART"]),
            "trunk_circumference_cm": trees["STAMMUMFANG"],
            "height_class": trees["BAUMHOEHE"],
            "crown_class": trees["KRONENDURCHMESSER"],
            "planting_year": trees["PFLANZJAHR"],
            "district": pd.to_numeric(trees["BEZIRK"], errors="coerce").astype("Int64"),
            "managing_department": trees["GEBIETSGRUPPE"],
        }
    )
    if not clean["baum_id"].is_unique:
        raise ValueError("BAUM_ID is not unique in the cleaned register")
    return clean.reset_index(drop=True)[CLEAN_REGISTER_COLUMNS]

import pandas as pd
import pytest

from treewatch.cli import build_parser, main

PIPELINE_COMMANDS = [
    "check-matches",
    "clean-register",
    "inventory-media",
    "group-visits",
    "review-visits",
    "match-candidates",
    "tree-matches-template",
    "extract-frames",
    "build-dataset",
    "baselines",
    "report-dataset",
    "report-results",
]


def test_missing_command_is_an_error():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


@pytest.mark.parametrize("command", PIPELINE_COMMANDS)
def test_every_pipeline_command_is_available(command):
    assert build_parser().parse_args([command]).command == command


def test_template_command_refuses_to_write_the_owner_file():
    with pytest.raises(SystemExit, match="owner"):
        main(["tree-matches-template", "--output", "manifests/tree_matches.csv"])


def write_check_matches_inputs(directory, tree_matches_rows):
    """Minimal media, visits, register and tree_matches files for check-matches."""
    pd.DataFrame(
        {
            "media_id": ["a.jpg"],
            "relative_path": ["photos/a.jpg"],
            "media_kind": ["photo"],
            "walk_date": ["2026-11-05"],
            "captured_at_utc": ["2026-11-05T08:00:00+0000"],
            "captured_at_local": ["2026-11-05T09:00:00+0100"],
            "duration_s": [None],
            "latitude": [48.2],
            "longitude": [16.37],
            "has_gps": [True],
            "width": [4000],
            "height": [2252],
            "file_size_bytes": [1],
            "focal_length_35mm": [23],
            "lens": ["main"],
        }
    ).to_csv(directory / "media.csv", index=False)
    pd.DataFrame(
        {
            "media_id": ["a.jpg"],
            "visit_id": ["v_a"],
            "position_in_visit": [1],
            "walk_date": ["2026-11-05"],
            "media_kind": ["photo"],
            "lens": ["main"],
            "new_visit_reason": ["first file of walk"],
        }
    ).to_csv(directory / "visits.csv", index=False)
    pd.DataFrame(
        {
            "baum_id": [100],
            "species": ["Acer campestre"],
            "genus": ["Acer"],
            "trunk_circumference_cm": [90],
            "height_class": [2],
            "crown_class": [2],
            "planting_year": [2000],
            "latitude": [48.2001],
            "longitude": [16.37],
        }
    ).to_parquet(directory / "register.parquet")
    pd.DataFrame(tree_matches_rows, columns=["visit_id", "baum_id", "confidence", "notes"]).to_csv(
        directory / "tree_matches.csv", index=False
    )
    return [
        "check-matches",
        "--media-csv",
        str(directory / "media.csv"),
        "--visits-csv",
        str(directory / "visits.csv"),
        "--clean-register",
        str(directory / "register.parquet"),
        "--tree-matches-csv",
        str(directory / "tree_matches.csv"),
    ]


def test_check_matches_passes_a_valid_file(tmp_path, capsys):
    main(write_check_matches_inputs(tmp_path, [("v_a", "100", "sure", "")]))
    assert "1 of 1 visits done" in capsys.readouterr().out


def test_check_matches_fails_on_an_invalid_file(tmp_path):
    arguments = write_check_matches_inputs(tmp_path, [("v_a", "999", "sure", "")])
    with pytest.raises(SystemExit, match="1 errors"):
        main(arguments)


def test_report_results_reads_every_metrics_file(tmp_path):
    for run in ["baselines", "frozen_features"]:
        (tmp_path / "runs" / run).mkdir(parents=True)
        pd.DataFrame(
            {
                "baseline": [run, run, run],
                "task": "genus",
                "fold": ["0", "1", "pooled"],
                "metric": "macro_f1",
                "value": [0.2, 0.4, 0.3],
                "ci_low": [None, None, 0.1],
                "ci_high": [None, None, 0.5],
                "trees": [5, 5, 10],
            }
        ).to_csv(tmp_path / "runs" / run / "metrics.csv", index=False)
    output = tmp_path / "results.md"
    main(["report-results", "--runs-directory", str(tmp_path / "runs"), "--output", str(output)])
    report = output.read_text(encoding="utf-8")
    assert "| baseline | trees | macro_f1 |" in report
    assert "| frozen_features | 10 | 0.300 ± 0.100 (pooled 0.300 [0.100, 0.500]) |" in report


def test_report_results_without_metrics_is_an_error(tmp_path):
    with pytest.raises(SystemExit, match="no metrics.csv"):
        main(["report-results", "--runs-directory", str(tmp_path)])

import numpy as np
import pandas as pd
import pytest

from treewatch.cli import build_parser, main
from treewatch.dataset import SAMPLE_COLUMNS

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
    "embed",
    "fair-scores",
    "plot-results",
    "sweep-summary",
    "explain",
    "rank-videos",
    "field-kit",
    "check-export",
    "demo",
]


def test_missing_command_is_an_error():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


@pytest.mark.parametrize("command", PIPELINE_COMMANDS)
def test_every_pipeline_command_is_available(command):
    assert build_parser().parse_args([command]).command == command


def test_reconstruct_probe_needs_a_video():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["reconstruct-probe"])
    arguments = build_parser().parse_args(["reconstruct-probe", "--video", "a.mp4"])
    assert arguments.video == ["a.mp4"]


def test_predict_needs_photos():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["predict"])
    arguments = build_parser().parse_args(["predict", "a.jpg", "b.jpg", "--backend", "torch"])
    assert arguments.photos == ["a.jpg", "b.jpg"] and arguments.backend == "torch"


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
    assert "| model | trees | macro_f1 |" in report
    assert "| frozen_features | 10 | 0.300 ± 0.100 (pooled 0.300 [0.100, 0.500]) |" in report


def test_report_results_without_metrics_is_an_error(tmp_path):
    with pytest.raises(SystemExit, match="no metrics.csv"):
        main(["report-results", "--runs-directory", str(tmp_path)])


def write_training_run(run_directory, pooled_macro_f1):
    """A synthetic training run folder: metrics, predictions and per-fold CSV logs."""
    run_directory.mkdir(parents=True)
    pd.DataFrame(
        {
            "baseline": ["M test"],
            "task": ["genus"],
            "fold": ["pooled"],
            "metric": ["macro_f1"],
            "value": [pooled_macro_f1],
        }
    ).to_csv(run_directory / "metrics.csv", index=False)
    pd.DataFrame(
        {"tree_id": [1, 2], "fold": [0, 1], "true_class": ["Acer", "Tilia"]}
        | {"p_Acer": [0.9, 0.2], "p_Tilia": [0.1, 0.8]}
    ).to_csv(run_directory / "predictions.csv", index=False)
    for fold, epochs in enumerate([3, 5]):
        log_directory = run_directory / f"fold_{fold}" / "csv"
        log_directory.mkdir(parents=True)
        # CSVLogger writes training and validation metrics on separate rows of one epoch.
        rows = []
        for epoch in range(epochs):
            rows.append({"epoch": epoch, "train/loss": 1.0 / (epoch + 1), "train/macro_f1": 0.5})
            rows.append({"epoch": epoch, "val/loss": 1.2, "val/tree_macro_f1": 0.4})
        pd.DataFrame(rows).to_csv(log_directory / "metrics.csv", index=False)


def test_latest_runs_takes_the_newest_timestamp_and_skips_sweeps(tmp_path):
    from treewatch.cli import latest_runs

    runs = tmp_path / "runs"
    (runs / "baselines").mkdir(parents=True)
    (runs / "baselines" / "metrics.csv").write_text("x\n", encoding="utf-8")
    for name in ["2026-12-14_10-00-00", "2026-12-14_11-00-00", "multirun_2026-12-14_12-00-00"]:
        (runs / "m2" / name).mkdir(parents=True)
        (runs / "m2" / name / "metrics.csv").write_text("x\n", encoding="utf-8")
    (runs / "m9" / "2026-12-14_10-00-00").mkdir(parents=True)  # crashed run, no metrics

    latest = latest_runs(runs)

    assert latest == {
        "baselines": runs / "baselines",
        "m2": runs / "m2" / "2026-12-14_11-00-00",
    }


def test_plot_results_draws_curves_and_the_best_confusion_matrix(tmp_path, capsys):
    runs = tmp_path / "runs"
    write_training_run(runs / "m_low" / "2026-12-14_10-00-00", pooled_macro_f1=0.3)
    write_training_run(runs / "m_high" / "2026-12-14_10-00-00", pooled_macro_f1=0.6)
    figures = tmp_path / "figures"

    main(["plot-results", "--runs-directory", str(runs), "--output-directory", str(figures)])

    assert (figures / "m_low_learning_curves.png").stat().st_size > 0
    assert (figures / "m_high_learning_curves.png").stat().st_size > 0
    assert (figures / "confusion_matrix.png").stat().st_size > 0
    assert "confusion matrix of m_high" in capsys.readouterr().out


def write_sweep_point(sweep_directory, number, learning_rate, fold_values):
    point = sweep_directory / str(number)
    (point / ".hydra").mkdir(parents=True)
    (point / ".hydra" / "overrides.yaml").write_text(
        f"- model.optimizer.lr={learning_rate}\n- experiment=m5_mlp_adamw\n"
        "- hparams_search=head_grid\n",
        encoding="utf-8",
    )
    rows = [
        {"baseline": "M5", "task": "genus", "fold": str(fold), "metric": "macro_f1", "value": v}
        for fold, v in enumerate(fold_values)
    ]
    rows.append(
        {
            "baseline": "M5",
            "task": "genus",
            "fold": "pooled",
            "metric": "macro_f1",
            "value": float(np.mean(fold_values)),
            "ci_low": 0.1,
            "ci_high": 0.9,
        }
    )
    pd.DataFrame(rows).to_csv(point / "metrics.csv", index=False)


def test_sweep_summary_ranks_points_by_their_fold_mean(tmp_path):
    sweep = tmp_path / "runs" / "m5_mlp_adamw" / "multirun_2026-12-14_12-00-00"
    write_sweep_point(sweep, 0, 0.001, [0.4, 0.5])
    write_sweep_point(sweep, 1, 0.003, [0.6, 0.7])
    (sweep / "2").mkdir()  # still running: no metrics yet
    output = tmp_path / "sweep.md"

    main(["sweep-summary", "--runs-directory", str(tmp_path / "runs"), "--output", str(output)])

    report = output.read_text(encoding="utf-8")
    first, second = (
        line for line in report.splitlines() if line.startswith("| 1 ") or line.startswith("| 2 ")
    )
    assert "model.optimizer.lr=0.003" in first and "0.650 ± 0.050" in first
    assert "model.optimizer.lr=0.001" in second
    assert "experiment=" not in report


def choices_of(command: str, option: str) -> list[str]:
    subparsers = next(
        action for action in build_parser()._actions if action.dest == "command"
    ).choices
    return next(a for a in subparsers[command]._actions if option in a.option_strings).choices


def test_typed_choices_match_the_code():
    """The parser spells them out, because importing the lists would load torch every time."""
    from treewatch.fair_score_runs import RECIPE_TITLES
    from treewatch.features import BACKBONES

    assert choices_of("embed", "--backbone") == list(BACKBONES)
    assert choices_of("fair-scores", "--recipe") == list(RECIPE_TITLES)


def test_embed_photos_only_skips_frames_and_test_trees(tmp_path, monkeypatch):
    """The large models take seconds per image, and the chosen recipe learns from photos."""
    from PIL import Image

    from treewatch import features

    rows = []
    for name, kind, split in [
        ("a", "photo", "cv"), ("b", "frame", "cv"), ("c", "photo", "extra"), ("d", "photo", "test")
    ]:  # fmt: skip
        path = tmp_path / f"{name}.jpg"
        Image.new("RGB", (64, 64)).save(path)
        rows.append(
            {"sample_id": name, "image_kind": kind, "image_path": str(path), "split": split,
             "tree_id": "t_cv" if split == "cv" else name}
        )  # fmt: skip
    pd.DataFrame(rows).reindex(columns=SAMPLE_COLUMNS).assign(fold=-1).to_csv(
        tmp_path / "samples.csv", index=False
    )
    untrained = features.create_backbone
    monkeypatch.setattr(features, "create_backbone", lambda name: untrained(name, pretrained=False))
    main(
        ["embed", "--backbone", "resnet50", "--photos-only",
         "--samples-csv", str(tmp_path / "samples.csv"),
         "--feature-directory", str(tmp_path / "features")]
    )  # fmt: skip
    cache = pd.read_parquet(tmp_path / "features" / "resnet50" / "embeddings.parquet")
    assert {path[-5:-4] for path in cache.index} == {"a", "c"}
    assert (tmp_path / "features" / "resnet50" / "model.json").exists()

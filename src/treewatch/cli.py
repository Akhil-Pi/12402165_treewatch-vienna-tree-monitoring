"""Command line entry point: `treewatch <command>`, one command per pipeline stage.

Each command reads files and writes one output file. Default paths are relative to the
repository root, so run the commands from there.
"""

import argparse
import os
from pathlib import Path, PurePath

import pandas as pd

from treewatch import (
    baselines,
    dataset,
    frames,
    matching,
    media,
    register,
    reports,
    review_pages,
    visits,
)

DEFAULT_REGISTER_CSV = Path("data/register/BAUMKATOGD.csv")
DEFAULT_CLEAN_REGISTER = Path("data/interim/register_clean.parquet")
DEFAULT_RAW_DIRECTORY = Path("data/raw")
DEFAULT_MEDIA_CSV = Path("manifests/media.csv")
DEFAULT_OVERRIDES_CSV = Path("manifests/visit_overrides.csv")
DEFAULT_VISITS_CSV = Path("manifests/visits.csv")
DEFAULT_THUMBNAIL_DIRECTORY = Path("data/interim/thumbnails")
DEFAULT_VISIT_REVIEW = Path("data/interim/visit_review.html")
DEFAULT_MATCH_REVIEW = Path("data/interim/match_review.html")
DEFAULT_TREE_MATCHES_TEMPLATE = Path("data/interim/tree_matches_template.csv")
# The owner's file; code only reads it and never writes to this path.
OWNER_TREE_MATCHES_CSV = Path("manifests/tree_matches.csv")
DEFAULT_FRAME_DIRECTORY = Path("data/interim/frames")
DEFAULT_FRAMES_CSV = Path("manifests/frames.csv")
DEFAULT_SAMPLES_CSV = Path("manifests/labelled_samples.csv")
DEFAULT_FEATURE_CACHE = Path("data/interim/features/handcrafted.parquet")
DEFAULT_RUNS_DIRECTORY = Path("runs")
DEFAULT_BASELINE_METRICS = Path("runs/baselines/metrics.csv")
DEFAULT_DATASET_REPORT = Path("reports/dataset.md")
DEFAULT_RESULTS_REPORT = Path("reports/results.md")


def ensure_parent_directory(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def run_clean_register(arguments: argparse.Namespace) -> None:
    raw_register = register.load_register(arguments.register_csv)
    clean = register.clean_register(raw_register)
    ensure_parent_directory(arguments.output)
    clean.to_parquet(arguments.output, index=False)
    print(
        f"{len(raw_register):,} register rows -> {len(clean):,} trees, "
        f"{clean['genus'].nunique()} genera; wrote {arguments.output}"
    )


def run_inventory_media(arguments: argparse.Namespace) -> None:
    if arguments.exif_csv is not None:
        exif = media.read_exif_csv(arguments.exif_csv)
    else:
        exif = media.run_exiftool(arguments.raw_directory)
    media_table = media.build_media_table(exif)
    ensure_parent_directory(arguments.output)
    media.write_media_table(media_table, arguments.output)
    counts = media_table["media_kind"].value_counts()
    print(
        f"{len(media_table)} files ({counts.get('photo', 0)} photos, "
        f"{counts.get('video', 0)} videos), {(~media_table['has_gps']).sum()} without GPS; "
        f"wrote {arguments.output}"
    )


def run_group_visits(arguments: argparse.Namespace) -> None:
    media_table = media.read_media_table(arguments.media_csv)
    overrides = visits.load_overrides(arguments.overrides_csv)
    rules = visits.VisitGroupingRules(
        new_visit_gap_seconds=arguments.gap_seconds,
        photo_after_video_starts_visit=not arguments.no_photo_after_video_rule,
        large_jump_metres=arguments.jump_metres,
    )
    visit_table = visits.group_visits(media_table, overrides, rules)
    ensure_parent_directory(arguments.output)
    visit_table.to_csv(arguments.output, index=False, lineterminator="\n")

    summary = visits.summarise_visits(visit_table, media_table)
    print(
        f"{len(visit_table)} files in {len(summary)} visits "
        f"({len(media_table) - len(visit_table)} excluded, {len(overrides)} overrides)"
    )
    print("visits started by:", summary["new_visit_reason"].value_counts().to_dict())
    flags = summary["flags"].str.split(", ").explode()
    print(
        f"flagged visits: {(summary['flags'] != '').sum()},",
        flags[flags != ""].value_counts().to_dict(),
    )
    print(f"wrote {arguments.output}")


def load_visits_with_media(arguments: argparse.Namespace):
    media_table = media.read_media_table(arguments.media_csv)
    visit_table = visits.read_visit_table(arguments.visits_csv)
    summary = visits.summarise_visits(visit_table, media_table)
    return media_table, visit_table, summary


def prepare_thumbnails(media_table: pd.DataFrame, thumbnail_directory: Path) -> set[str]:
    problems = review_pages.ensure_thumbnails(media_table, Path("."), thumbnail_directory)
    for media_id, error in problems:
        print(f"no thumbnail for {media_id}: {error}")
    return {path.name for path in thumbnail_directory.glob("*.jpg")}


def write_page(page: str, output: Path) -> None:
    ensure_parent_directory(output)
    output.write_text(page, encoding="utf-8")
    print(f"wrote {output}; open it in a browser")


def run_review_visits(arguments: argparse.Namespace) -> None:
    media_table, visit_table, summary = load_visits_with_media(arguments)
    thumbnails = prepare_thumbnails(media_table, arguments.thumbnail_directory)
    page = review_pages.render_visit_review(summary, visit_table, media_table, thumbnails)
    print(f"{len(summary)} visits, {(summary['flags'] != '').sum()} flagged")
    write_page(page, arguments.output)


def run_match_candidates(arguments: argparse.Namespace) -> None:
    media_table, visit_table, summary = load_visits_with_media(arguments)
    clean_register = pd.read_parquet(arguments.clean_register)
    positions = matching.visit_positions(visit_table, media_table)
    candidates = matching.find_candidate_trees(positions, clean_register, arguments.radius_metres)
    thumbnails = prepare_thumbnails(media_table, arguments.thumbnail_directory)
    existing_matches = None
    if arguments.tree_matches_csv.exists():
        existing_matches = matching.read_tree_matches(arguments.tree_matches_csv)
        print(f"pre-filled from {arguments.tree_matches_csv}")
    # Links to the original files are relative to the page, so the page works offline.
    repository_root_from_page = PurePath(os.path.relpath(".", arguments.output.parent)).as_posix()
    page = review_pages.render_match_review(
        summary,
        visit_table,
        media_table,
        positions,
        candidates,
        arguments.radius_metres,
        thumbnails,
        existing_matches,
        repository_root_from_page,
        clean_register["genus"].dropna().unique().tolist(),
    )
    per_visit = candidates.groupby("visit_id").size().reindex(summary["visit_id"], fill_value=0)
    print(
        f"{len(summary)} visits; candidates within {arguments.radius_metres:g} m per visit: "
        f"median {per_visit.median():g}, max {per_visit.max()}, "
        f"visits without candidates: {per_visit[per_visit == 0].index.tolist()}"
    )
    write_page(page, arguments.output)


def run_tree_matches_template(arguments: argparse.Namespace) -> None:
    if arguments.output.resolve() == OWNER_TREE_MATCHES_CSV.resolve():
        raise SystemExit(f"refusing to write {OWNER_TREE_MATCHES_CSV}: it is the owner's file")
    visit_table = visits.read_visit_table(arguments.visits_csv)
    template = matching.tree_matches_template(visit_table)
    ensure_parent_directory(arguments.output)
    template.to_csv(arguments.output, index=False, lineterminator="\n")
    print(
        f"{len(template)} visits; wrote {arguments.output}. "
        f"Copy it to {OWNER_TREE_MATCHES_CSV} and fill it in."
    )


def run_check_matches(arguments: argparse.Namespace) -> None:
    media_table = media.read_media_table(arguments.media_csv)
    visit_table = visits.read_visit_table(arguments.visits_csv)
    clean_register = pd.read_parquet(arguments.clean_register)
    matches = matching.read_tree_matches(arguments.tree_matches_csv)
    positions = matching.visit_positions(visit_table, media_table)
    candidates = matching.find_candidate_trees(positions, clean_register, arguments.radius_metres)
    errors, warnings = matching.validate_tree_matches(
        matches, visit_table, clean_register, candidates
    )

    visit_count = visit_table["visit_id"].nunique()
    done = int(matching.is_match_complete(matches).sum())
    counts = matches["confidence"].replace("", "(not set)").value_counts().to_dict()
    print(f"{done} of {visit_count} visits done; confidence: {counts}")
    owner_genera = matches.loc[matches["owner_genus"] != "", "owner_genus"]
    print(f"owner genus on {len(owner_genera)} rows: {owner_genera.value_counts().to_dict()}")
    for warning in warnings:
        print(f"warning: {warning}")
    for error in errors:
        print(f"error: {error}")
    if errors:
        raise SystemExit(f"{len(errors)} errors in {arguments.tree_matches_csv}")
    print(f"no errors in {arguments.tree_matches_csv}")


def load_valid_tree_matches(arguments: argparse.Namespace):
    """tree_matches.csv plus the tables it refers to; fails on any validation error."""
    media_table = media.read_media_table(arguments.media_csv)
    visit_table = visits.read_visit_table(arguments.visits_csv)
    clean_register = pd.read_parquet(arguments.clean_register)
    matches = matching.read_tree_matches(arguments.tree_matches_csv)
    positions = matching.visit_positions(visit_table, media_table)
    candidates = matching.find_candidate_trees(
        positions, clean_register, matching.CANDIDATE_RADIUS_METRES
    )
    errors, _ = matching.validate_tree_matches(matches, visit_table, clean_register, candidates)
    if errors:
        raise SystemExit(
            f"{len(errors)} errors in {arguments.tree_matches_csv}; run treewatch check-matches"
        )
    return matches, media_table, visit_table, clean_register, positions


def run_extract_frames(arguments: argparse.Namespace) -> None:
    media_table = media.read_media_table(arguments.media_csv)
    videos = media_table[media_table["media_kind"] == "video"]
    rules = frames.FrameSelectionRules(
        max_frames_per_video=arguments.max_frames, min_sharpness=arguments.min_sharpness
    )
    frame_table = frames.extract_frames(videos, Path("."), arguments.frame_directory, rules)
    ensure_parent_directory(arguments.output)
    frame_table.to_csv(arguments.output, index=False, lineterminator="\n")
    per_video = frame_table.groupby("media_id").size().reindex(videos["media_id"], fill_value=0)
    print(
        f"{len(frame_table)} frames from {len(videos)} videos; per video: "
        f"min {per_video.min()}, median {per_video.median():g}, max {per_video.max()}"
    )
    print(
        "kept-frame sharpness quantiles (10/50/90%):",
        frame_table["sharpness"].quantile([0.1, 0.5, 0.9]).round(1).tolist(),
    )
    print(f"wrote {arguments.output} and images under {arguments.frame_directory}")


def run_build_dataset(arguments: argparse.Namespace) -> None:
    matches, media_table, visit_table, clean_register, _ = load_valid_tree_matches(arguments)
    frame_table = pd.read_csv(arguments.frames_csv)
    samples = dataset.build_samples(matches, visit_table, media_table, frame_table, clean_register)
    ensure_parent_directory(arguments.output)
    samples.to_csv(arguments.output, index=False, lineterminator="\n")
    trees = samples.drop_duplicates("tree_id")
    print(f"{len(samples)} samples of {len(trees)} trees")
    print("trees by label source:", trees["label_source"].value_counts().to_dict())
    print(
        "register trees by split:",
        trees.loc[trees["label_source"] == "register", "split"].value_counts().to_dict(),
    )
    print("classes:", dataset.classes_from_samples(samples))
    print(
        pd.crosstab(trees["genus_class"], trees["split"]).to_string(),
    )
    print(f"wrote {arguments.output}")


def run_baselines(arguments: argparse.Namespace) -> None:
    samples = dataset.read_samples(arguments.samples_csv)
    clean_register = pd.read_parquet(arguments.clean_register)
    classes = dataset.classes_from_samples(samples)
    features = None
    if not arguments.no_image_features:
        development = baselines.evaluation_images(baselines.development_samples(samples))
        features = baselines.load_features(
            development["image_path"].tolist(), arguments.feature_cache
        )
    metrics = baselines.run_baselines(samples, clean_register, classes, features)
    ensure_parent_directory(arguments.output)
    metrics.to_csv(arguments.output, index=False, lineterminator="\n")
    pooled = metrics[metrics["fold"] == baselines.POOLED]
    print(pooled.drop(columns="fold").round(3).to_string(index=False))
    print(f"wrote {arguments.output}")


def run_embed(arguments: argparse.Namespace) -> None:
    # Imported here: torch and timm load slowly, and the other commands do not need them.
    from treewatch import features

    samples = dataset.read_samples(arguments.samples_csv)
    image_paths = features.images_to_embed(samples, arguments.include_test)
    for backbone in arguments.backbone or list(features.BACKBONES):
        model = features.create_backbone(backbone)
        path = features.cache_path(backbone, arguments.feature_directory)
        image_size = features.BACKBONES[backbone][1]
        cache, embedded = features.update_embedding_cache(model, image_paths, path, image_size)
        print(
            f"{backbone}: {embedded} images embedded, {len(image_paths) - embedded} from "
            f"cache; {cache.shape[1]} dimensions"
            + ("" if arguments.include_test else "; test images skipped")
        )
        print(f"wrote {path}")


def run_report_dataset(arguments: argparse.Namespace) -> None:
    matches, _, _, clean_register, positions = load_valid_tree_matches(arguments)
    samples = dataset.read_samples(arguments.samples_csv)
    statistics = matching.match_statistics(matches, positions, clean_register)
    report = reports.dataset_report(
        samples, matches, statistics, clean_register, dataset.classes_from_samples(samples)
    )
    ensure_parent_directory(arguments.output)
    arguments.output.write_text(report, encoding="utf-8")
    print(f"wrote {arguments.output}")


def latest_runs(runs_directory: Path) -> dict[str, Path]:
    """Per experiment folder under runs/, the latest run that wrote metrics.csv.

    Baselines write runs/baselines/metrics.csv; training runs write
    runs/<experiment>/<timestamp>/metrics.csv, and timestamps sort in time order.
    Multirun sweeps (multirun_*) are left out; their best point is rerun as an experiment.
    """
    latest = {}
    if not runs_directory.exists():
        return latest
    for experiment in sorted(path for path in runs_directory.iterdir() if path.is_dir()):
        if (experiment / "metrics.csv").exists():
            latest[experiment.name] = experiment
            continue
        runs = sorted(
            run
            for run in experiment.iterdir()
            if (run / "metrics.csv").exists() and not run.name.startswith("multirun_")
        )
        if runs:
            latest[experiment.name] = runs[-1]
    return latest


def run_report_results(arguments: argparse.Namespace) -> None:
    runs = latest_runs(arguments.runs_directory)
    if not runs:
        raise SystemExit(
            f"no metrics.csv under {arguments.runs_directory}; run treewatch baselines"
        )
    metric_files = [run / "metrics.csv" for run in runs.values()]
    metrics = pd.concat([pd.read_csv(path, dtype={"fold": str}) for path in metric_files])
    ensure_parent_directory(arguments.output)
    arguments.output.write_text(reports.results_report(metrics), encoding="utf-8")
    print(f"wrote {arguments.output} from {len(metric_files)} metrics files")


def run_plot_results(arguments: argparse.Namespace) -> None:
    from treewatch import plots

    runs = latest_runs(arguments.runs_directory)
    trained = {name: run for name, run in runs.items() if any(run.glob("fold_*/csv/metrics.csv"))}
    if not trained:
        raise SystemExit(f"no training runs under {arguments.runs_directory}")
    output = arguments.output_directory
    pooled_f1 = {}
    for name, run in trained.items():
        metrics = pd.read_csv(run / "metrics.csv", dtype={"fold": str})
        title = metrics["baseline"].iloc[0]
        plots.learning_curves(
            plots.read_fold_logs(run), title, output / f"{name}_learning_curves.png"
        )
        pooled = metrics[
            (metrics["fold"] == baselines.POOLED)
            & (metrics["task"] == "genus")
            & (metrics["metric"] == "macro_f1")
        ]
        pooled_f1[name] = (float(pooled["value"].iloc[0]), title)
    chosen = arguments.confusion_experiment or max(pooled_f1, key=lambda name: pooled_f1[name][0])
    predictions = pd.read_csv(trained[chosen] / "predictions.csv")
    plots.confusion_matrix_figure(
        predictions, pooled_f1[chosen][1], output / "confusion_matrix.png"
    )
    print(f"learning curves for {sorted(trained)}; confusion matrix of {chosen}")
    print(f"wrote figures under {output}")


def add_match_inputs(command: argparse.ArgumentParser) -> None:
    command.add_argument("--media-csv", type=Path, default=DEFAULT_MEDIA_CSV)
    command.add_argument("--visits-csv", type=Path, default=DEFAULT_VISITS_CSV)
    command.add_argument("--clean-register", type=Path, default=DEFAULT_CLEAN_REGISTER)
    command.add_argument("--tree-matches-csv", type=Path, default=OWNER_TREE_MATCHES_CSV)


def add_visit_inputs(command: argparse.ArgumentParser) -> None:
    command.add_argument("--media-csv", type=Path, default=DEFAULT_MEDIA_CSV)
    command.add_argument("--visits-csv", type=Path, default=DEFAULT_VISITS_CSV)
    command.add_argument("--thumbnail-directory", type=Path, default=DEFAULT_THUMBNAIL_DIRECTORY)


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser with one subcommand per pipeline stage."""
    parser = argparse.ArgumentParser(
        prog="treewatch", description="TreeWatch Vienna data pipeline."
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="<command>")

    clean_register = commands.add_parser(
        "clean-register", help="clean the tree register into a parquet table"
    )
    clean_register.add_argument("--register-csv", type=Path, default=DEFAULT_REGISTER_CSV)
    clean_register.add_argument("--output", type=Path, default=DEFAULT_CLEAN_REGISTER)
    clean_register.set_defaults(handler=run_clean_register)

    inventory_media = commands.add_parser(
        "inventory-media", help="read capture time, GPS and size of every photo and video"
    )
    inventory_media.add_argument("--raw-directory", type=Path, default=DEFAULT_RAW_DIRECTORY)
    inventory_media.add_argument(
        "--exif-csv",
        type=Path,
        default=None,
        help="use a saved exiftool CSV export instead of running exiftool",
    )
    inventory_media.add_argument("--output", type=Path, default=DEFAULT_MEDIA_CSV)
    inventory_media.set_defaults(handler=run_inventory_media)

    group_visits = commands.add_parser(
        "group-visits", help="group photos and videos into visits (one tree each)"
    )
    group_visits.add_argument("--media-csv", type=Path, default=DEFAULT_MEDIA_CSV)
    group_visits.add_argument("--overrides-csv", type=Path, default=DEFAULT_OVERRIDES_CSV)
    defaults = visits.VisitGroupingRules()
    group_visits.add_argument("--gap-seconds", type=float, default=defaults.new_visit_gap_seconds)
    group_visits.add_argument("--jump-metres", type=float, default=defaults.large_jump_metres)
    group_visits.add_argument("--no-photo-after-video-rule", action="store_true")
    group_visits.add_argument("--output", type=Path, default=DEFAULT_VISITS_CSV)
    group_visits.set_defaults(handler=run_group_visits)

    review_visits = commands.add_parser(
        "review-visits", help="HTML page with the thumbnails of every visit"
    )
    add_visit_inputs(review_visits)
    review_visits.add_argument("--output", type=Path, default=DEFAULT_VISIT_REVIEW)
    review_visits.set_defaults(handler=run_review_visits)

    match_candidates = commands.add_parser(
        "match-candidates", help="HTML page with candidate register trees and a map per visit"
    )
    add_visit_inputs(match_candidates)
    match_candidates.add_argument("--clean-register", type=Path, default=DEFAULT_CLEAN_REGISTER)
    match_candidates.add_argument(
        "--radius-metres", type=float, default=matching.CANDIDATE_RADIUS_METRES
    )
    match_candidates.add_argument(
        "--tree-matches-csv",
        type=Path,
        default=OWNER_TREE_MATCHES_CSV,
        help="pre-fill the form from this file if it exists (read only)",
    )
    match_candidates.add_argument("--output", type=Path, default=DEFAULT_MATCH_REVIEW)
    match_candidates.set_defaults(handler=run_match_candidates)

    check_matches = commands.add_parser(
        "check-matches", help="validate tree_matches.csv against visits and the register"
    )
    check_matches.add_argument("--media-csv", type=Path, default=DEFAULT_MEDIA_CSV)
    check_matches.add_argument("--visits-csv", type=Path, default=DEFAULT_VISITS_CSV)
    check_matches.add_argument("--clean-register", type=Path, default=DEFAULT_CLEAN_REGISTER)
    check_matches.add_argument("--tree-matches-csv", type=Path, default=OWNER_TREE_MATCHES_CSV)
    check_matches.add_argument(
        "--radius-metres", type=float, default=matching.CANDIDATE_RADIUS_METRES
    )
    check_matches.set_defaults(handler=run_check_matches)

    template = commands.add_parser(
        "tree-matches-template", help="empty tree_matches table with one row per visit"
    )
    template.add_argument("--visits-csv", type=Path, default=DEFAULT_VISITS_CSV)
    template.add_argument("--output", type=Path, default=DEFAULT_TREE_MATCHES_TEMPLATE)
    template.set_defaults(handler=run_tree_matches_template)

    extract = commands.add_parser(
        "extract-frames", help="save the sharpest frames of each video as training images"
    )
    extract.add_argument("--media-csv", type=Path, default=DEFAULT_MEDIA_CSV)
    extract.add_argument("--frame-directory", type=Path, default=DEFAULT_FRAME_DIRECTORY)
    extract.add_argument("--max-frames", type=int, default=frames.MAX_FRAMES_PER_VIDEO)
    extract.add_argument("--min-sharpness", type=float, default=frames.MIN_SHARPNESS)
    extract.add_argument("--output", type=Path, default=DEFAULT_FRAMES_CSV)
    extract.set_defaults(handler=run_extract_frames)

    build = commands.add_parser(
        "build-dataset", help="labelled samples with splits and folds from the matches"
    )
    add_match_inputs(build)
    build.add_argument("--frames-csv", type=Path, default=DEFAULT_FRAMES_CSV)
    build.add_argument("--output", type=Path, default=DEFAULT_SAMPLES_CSV)
    build.set_defaults(handler=run_build_dataset)

    baseline = commands.add_parser(
        "baselines", help="baseline metrics on the cross-validation folds (never the test split)"
    )
    baseline.add_argument("--samples-csv", type=Path, default=DEFAULT_SAMPLES_CSV)
    baseline.add_argument("--clean-register", type=Path, default=DEFAULT_CLEAN_REGISTER)
    baseline.add_argument("--feature-cache", type=Path, default=DEFAULT_FEATURE_CACHE)
    baseline.add_argument(
        "--no-image-features", action="store_true", help="skip B2 (no image is read)"
    )
    baseline.add_argument("--output", type=Path, default=DEFAULT_BASELINE_METRICS)
    baseline.set_defaults(handler=run_baselines)

    embed = commands.add_parser(
        "embed", help="cache frozen-backbone embeddings of the labelled images"
    )
    embed.add_argument(
        "--backbone",
        action="append",
        choices=["resnet50", "dinov2_small"],
        help="repeat for several; default: all backbones",
    )
    embed.add_argument("--samples-csv", type=Path, default=DEFAULT_SAMPLES_CSV)
    embed.add_argument("--feature-directory", type=Path, default=Path("data/interim/features"))
    embed.add_argument(
        "--include-test",
        action="store_true",
        help="also embed test images; only for the final evaluation",
    )
    embed.set_defaults(handler=run_embed)

    report_dataset = commands.add_parser("report-dataset", help="write reports/dataset.md")
    add_match_inputs(report_dataset)
    report_dataset.add_argument("--samples-csv", type=Path, default=DEFAULT_SAMPLES_CSV)
    report_dataset.add_argument("--output", type=Path, default=DEFAULT_DATASET_REPORT)
    report_dataset.set_defaults(handler=run_report_dataset)

    report_results = commands.add_parser(
        "report-results", help="write reports/results.md from every runs/*/metrics.csv"
    )
    report_results.add_argument("--runs-directory", type=Path, default=DEFAULT_RUNS_DIRECTORY)
    report_results.add_argument("--output", type=Path, default=DEFAULT_RESULTS_REPORT)
    report_results.set_defaults(handler=run_report_results)

    plot_results = commands.add_parser(
        "plot-results",
        help="learning curves of the latest training runs and a confusion matrix",
    )
    plot_results.add_argument("--runs-directory", type=Path, default=DEFAULT_RUNS_DIRECTORY)
    plot_results.add_argument(
        "--confusion-experiment",
        help="experiment folder for the confusion matrix (default: best pooled macro-F1)",
    )
    plot_results.add_argument("--output-directory", type=Path, default=Path("reports/figures"))
    plot_results.set_defaults(handler=run_plot_results)

    return parser


def main(argv: list[str] | None = None) -> None:
    """Parse the arguments and run the chosen command."""
    arguments = build_parser().parse_args(argv)
    arguments.handler(arguments)

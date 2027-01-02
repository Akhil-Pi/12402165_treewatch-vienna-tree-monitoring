"""Command line entry point: `treewatch <command>`, one command per pipeline stage.

Each command reads files and writes one output file. Default paths are relative to the
repository root, so run the commands from there.
"""

import argparse
import json
import os
from pathlib import Path, PurePath

import numpy as np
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
DEFAULT_FAIR_SCORE_PREDICTIONS = Path("runs/fair_scores/predictions.csv")
DEFAULT_FAIR_SCORE_REPORT = Path("reports/fair_scores.md")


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


def run_fair_scores(arguments: argparse.Namespace) -> None:
    """Score the fixed recipe list by place and by tree; the test split is never read."""
    from treewatch import evaluation, fair_score_runs, fair_scores, places

    recipes = arguments.recipe or list(fair_score_runs.RECIPE_TITLES)
    # Report order is the fixed order of the list, whatever order was typed.
    recipes = [name for name in fair_score_runs.RECIPE_TITLES if name in recipes]
    samples = dataset.read_samples(arguments.samples_csv)
    development = baselines.development_samples(samples)
    classes = dataset.classes_from_samples(development)
    positions = places.tree_positions(development, pd.read_csv(arguments.media_csv))
    handcrafted = None
    if "B2" in recipes:
        images = baselines.evaluation_images(development)
        handcrafted = baselines.load_features(
            images["image_path"].tolist(), arguments.feature_cache
        )
    head_epochs = {}
    for name in set(recipes) & set(fair_score_runs.HEAD_EXPERIMENTS):
        from treewatch.training.fixed_epoch_heads import recorded_epochs

        head_epochs[name] = recorded_epochs(
            fair_score_runs.HEAD_EXPERIMENTS[name], arguments.runs_directory
        )
    inputs = fair_score_runs.FairScoreInputs(
        samples,
        positions,
        places.assign_places(positions),
        classes,
        arguments.feature_directory,
        handcrafted,
        dict(sorted(head_epochs.items())),
    )
    jobs = fair_score_runs.fair_score_jobs(recipes, arguments.tree_repeats)
    print(f"{len(recipes)} recipes, {len(jobs)} jobs, {arguments.workers} at a time")
    tables = fair_score_runs.run_side_by_side(
        fair_score_runs.run_job, inputs, jobs, arguments.workers
    )
    predictions = pd.concat(tables, ignore_index=True)
    predictions["recipe"] = pd.Categorical(predictions["recipe"], recipes, ordered=True)
    predictions = predictions.sort_values(["recipe", "scheme", "repeat", "tree_id"])
    predictions["recipe"] = predictions["recipe"].astype(str)
    ensure_parent_directory(arguments.predictions)
    predictions.to_csv(arguments.predictions, index=False, lineterminator="\n")

    shuffles = pd.DataFrame()
    start = fair_score_runs.STARTING_RECIPE
    if start in recipes and arguments.shuffles:
        print(f"shuffle check: {arguments.shuffles} times")
        shuffles = pd.DataFrame(
            fair_score_runs.run_side_by_side(
                fair_score_runs.run_shuffle,
                inputs,
                list(range(arguments.shuffles)),
                arguments.workers,
            )
        )

    by_place = {
        name: table[table["scheme"] == fair_scores.SCHEME_PLACE]
        for name, table in predictions.groupby("recipe", sort=False)
    }
    candidates = {
        name: by_place[name] for name in fair_score_runs.CANDIDATE_RECIPES if name in by_place
    }
    chosen, comparisons = (
        fair_scores.apply_switch_rule(candidates, classes) if candidates else ("none", {})
    )
    against_start = {
        name: evaluation.paired_place_bootstrap(table, by_place[start], classes)
        for name, table in by_place.items()
        if start in by_place and name != start
    }
    summary = fair_score_runs.score_summary(predictions, classes)
    tree_classes = by_place[recipes[0]].drop_duplicates("tree_id")
    report = reports.fair_scores_report(
        summary,
        fair_score_runs.RECIPE_TITLES,
        against_start,
        chosen,
        comparisons,
        shuffles,
        tree_classes,
        fair_score_runs.model_costs(recipes, arguments.feature_directory),
        inputs.head_epochs,
        start,
        fair_scores.REQUIRED_WIN_SHARE,
        fair_score_runs.SHUFFLE_TOLERANCE,
    )
    ensure_parent_directory(arguments.output)
    arguments.output.write_text(report, encoding="utf-8")
    print(summary.round(3).to_string(index=False))
    print(f"recipe that stays: {chosen}")
    print(f"wrote {arguments.predictions} and {arguments.output}")


def run_embed(arguments: argparse.Namespace) -> None:
    # Imported here: torch and timm load slowly, and the other commands do not need them.
    from treewatch import features

    samples = dataset.read_samples(arguments.samples_csv)
    image_paths = features.images_to_embed(samples, arguments.include_test, arguments.photos_only)
    for backbone in arguments.backbone or features.DEFAULT_BACKBONES:
        model = features.create_backbone(backbone)
        path = features.cache_path(backbone, arguments.feature_directory)
        cache, embedded = features.update_embedding_cache(model, image_paths, path, backbone)
        description = features.describe_backbone(model, backbone)
        features.description_path(backbone, arguments.feature_directory).write_text(
            json.dumps(description, indent=2) + "\n", encoding="utf-8"
        )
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


def latest_sweep(runs_directory: Path) -> Path:
    """The most recent Hydra multirun folder under runs/<experiment>/multirun_<time>."""
    sweeps = sorted(runs_directory.glob("*/multirun_*"), key=lambda path: path.name)
    if not sweeps:
        raise SystemExit(f"no multirun_* sweep under {runs_directory}")
    return sweeps[-1]


def run_sweep_summary(arguments: argparse.Namespace) -> None:
    sweep_directory = arguments.sweep_directory or latest_sweep(arguments.runs_directory)
    points = reports.sweep_points(sweep_directory)
    ensure_parent_directory(arguments.output)
    arguments.output.write_text(reports.sweep_report(points, sweep_directory), encoding="utf-8")
    best = points.iloc[0]
    print(f"{len(points)} points; best: {best['overrides']} (fold mean {best['fold_mean']:.3f})")
    print(f"wrote {arguments.output}")


def run_explain(arguments: argparse.Namespace) -> None:
    """Worst mistakes, coverage curve and Grad-CAM of one experiment; SHAP for B2."""
    from treewatch import explain, plots
    from treewatch.features import evaluation_transform, load_image

    runs = latest_runs(arguments.runs_directory)
    experiment = arguments.experiment or best_genus_experiment(runs)
    if experiment not in runs:
        raise SystemExit(f"no finished run of {experiment} under {arguments.runs_directory}")
    run = runs[experiment]
    print(f"explaining {experiment} ({run})")
    predictions = pd.read_csv(run / "predictions.csv")
    title = pd.read_csv(run / "metrics.csv")["baseline"].iloc[0]
    samples = dataset.read_samples(arguments.samples_csv)
    output = arguments.output_directory

    mistakes = explain.worst_mistakes(predictions)
    photos = [
        load_image(Path(explain.representative_photo(samples, tree_id)))
        for tree_id in mistakes["tree_id"]
    ]
    plots.worst_mistakes_figure(
        mistakes,
        photos,
        f"{title}: most confident mistakes (cross-validation)",
        output / "worst_mistakes.png",
    )
    plots.coverage_figure(
        explain.coverage_curve(predictions),
        f"{title}\nanswering only the most confident trees (cross-validation)",
        output / "coverage_curve.png",
    )

    panels = []
    chosen = pd.concat([explain.most_confident_correct(predictions), mistakes], ignore_index=True)
    config = explain.load_run_config(run)
    transform = evaluation_transform(config.backbone)
    for fold, fold_trees in chosen.groupby("fold", sort=True):
        network, layer, prefix_tokens, classes = explain.fold_image_network(run, int(fold))
        for row in fold_trees.itertuples():
            image = transform(load_image(Path(explain.representative_photo(samples, row.tree_id))))
            heatmap = explain.grad_cam(
                network, layer, image, classes.index(row.predicted_class), prefix_tokens
            )
            mean = torch_tensor(transform.transforms[-1].mean)
            std = torch_tensor(transform.transforms[-1].std)
            shown = (image * std[:, None, None] + mean[:, None, None]).clamp(0, 1)
            right = row.predicted_class == row.true_class
            panels.append(
                {
                    "image": shown.permute(1, 2, 0).numpy(),
                    "heatmap": heatmap,
                    "caption": f"true {row.true_class}\npredicted {row.predicted_class}"
                    f" ({row.confidence:.2f})",
                    "right": right,
                }
            )
    panels.sort(key=lambda panel: not panel["right"])
    plots.grad_cam_figure(
        panels,
        f"{title}: Grad-CAM for the predicted genus\n"
        "top: most confident right trees; bottom: most confident wrong trees (photo in grey)",
        output / "grad_cam.png",
    )

    development_photos = baselines.evaluation_images(baselines.development_samples(samples))
    features = baselines.load_features(
        development_photos["image_path"].tolist(), arguments.feature_cache
    )
    importance = explain.forest_shap_importance(
        features.to_numpy(), development_photos["genus_class"].to_numpy()
    )
    plots.shap_figure(
        importance,
        "B2 colour+texture forest: mean |SHAP| per feature group and genus\n"
        "(forest fitted on all development photos)",
        output / "shap_b2.png",
    )
    print(f"{len(mistakes)} mistakes, {len(panels)} Grad-CAM panels, SHAP for B2")
    print(f"wrote figures under {output}")


def best_genus_experiment(runs: dict[str, Path]) -> str:
    """The trained genus experiment with the highest mean fold macro-F1 per tree (CV only)."""
    scores = {}
    for name, run in runs.items():
        if not (run / "predictions.csv").exists() or not (run / ".hydra").exists():
            continue
        metrics = pd.read_csv(run / "metrics.csv", dtype={"fold": str})
        per_fold = metrics[
            (metrics["task"] == "genus")
            & (metrics["metric"] == "macro_f1")
            & (metrics["fold"] != baselines.POOLED)
            & (metrics["fold"] != baselines.TEST_FOLD)
        ]
        if len(per_fold):
            scores[name] = per_fold["value"].mean()
    if not scores:
        raise SystemExit("no trained genus experiment under runs/")
    return max(scores, key=scores.get)


def torch_tensor(values):
    import torch

    return torch.as_tensor(values, dtype=torch.float32)


def run_rank_videos(arguments: argparse.Namespace) -> None:
    from treewatch import reconstruction

    media = pd.read_csv(arguments.media_csv)
    samples = dataset.read_samples(arguments.samples_csv)
    videos = reconstruction.videos_of_development_trees(media, samples)
    ranking = reconstruction.rank_videos(videos, Path.cwd())
    ensure_parent_directory(arguments.output)
    ranking.to_csv(arguments.output, index=False, lineterminator="\n")
    print(ranking.head(10).round(4).to_string(index=False))
    print(f"wrote {arguments.output} ({len(ranking)} videos of development trees)")


def run_reconstruct_probe(arguments: argparse.Namespace) -> None:
    from treewatch import plots, reconstruction

    media = pd.read_csv(arguments.media_csv).set_index("media_id")
    samples = dataset.read_samples(arguments.samples_csv)
    allowed = reconstruction.videos_of_development_trees(media.reset_index(), samples)
    allowed = allowed.set_index("media_id")
    rows = []
    for media_id in arguments.video:
        if media_id not in allowed.index:
            raise SystemExit(
                f"{media_id} is not a video of a development tree (test trees are refused)"
            )
        tree_id = allowed.loc[media_id, "tree_id"]
        tree = samples[samples["tree_id"] == tree_id].iloc[0]
        # Owner-genus trees have no register species, only the genus the owner identified.
        tree_name = (
            tree["species"] if pd.notna(tree["species"]) else f"{tree['genus']} (owner genus)"
        )
        stem = Path(media_id).stem
        work = arguments.work_directory / stem
        frames = reconstruction.probe_frames(Path(media.loc[media_id, "relative_path"]))
        reconstruction.write_probe_frames(frames, work / "images")
        model = reconstruction.reconstruct(work / "images", work)
        shape = {"tree_points": 0, "height_to_width": float("nan")}
        if model.frames_registered >= 2:
            shape = reconstruction.scale_free_shape(
                model.points, model.camera_rotations, model.camera_centres
            )
            plots.reconstruction_figure(
                model.points,
                model.camera_centres,
                reconstruction.scene_axes(model.camera_rotations),
                f"{media_id}: {tree_name} ({model.frames_registered}/{model.frames_total} "
                f"frames registered, {len(model.points)} points)",
                arguments.figure_directory / f"reconstruction_{stem}.png",
            )
        rows.append(
            {
                "media_id": media_id,
                "tree": f"{tree_id}, {tree['genus']}",
                "backend": "COLMAP (pycolmap)",
                "frames_registered": model.frames_registered,
                "frames_total": model.frames_total,
                "registered_share": model.frames_registered / max(model.frames_total, 1),
                "points": len(model.points),
                "tree_points": shape["tree_points"],
                "reprojection_error_px": round(model.mean_reprojection_error_pixels, 3),
                "height_to_width": round(shape["height_to_width"], 2),
            }
        )
        print(rows[-1])
    clips = pd.DataFrame(rows)
    ensure_parent_directory(arguments.output)
    arguments.output.write_text(
        reports.reconstruction_report(
            clips, reconstruction.GO_MIN_REGISTERED_SHARE, reconstruction.GO_MIN_CLIPS
        ),
        encoding="utf-8",
    )
    decision = reconstruction.go_decision(clips["registered_share"].tolist())
    print(f"registration criterion met: {decision}; trunk criterion: judge the figures")
    print(f"wrote {arguments.output}")


def run_predict(arguments: argparse.Namespace) -> None:
    from treewatch.inference import TreePredictor

    predictor = TreePredictor(arguments.model_directory, arguments.backend)
    prediction = predictor.predict_tree([Path(photo) for photo in arguments.photos])
    if arguments.json:
        print(json.dumps(prediction, indent=2))
        return
    print(f"tree ({len(arguments.photos)} photos, mean of the photo probabilities):")
    for genus, probability in prediction["tree"]:
        print(f"  {genus:<10} {probability:.2f}")
    for image in prediction["images"]:
        genus, probability = image["top"]
        print(f"{image['image']}: {genus} {probability:.2f}")


def run_demo(arguments: argparse.Namespace) -> None:
    from treewatch.demo import launch_app

    launch_app(arguments.model_directory, arguments.port)


def run_check_export(arguments: argparse.Namespace) -> None:
    from treewatch import inference

    directory = arguments.model_directory
    card = inference.read_model_card(directory)
    quantized_path = directory / inference.QUANTIZED_ONNX_FILE
    inference.quantize_int8(directory / inference.ONNX_FILE, quantized_path)
    photos = inference.development_photo_paths(dataset.read_samples(arguments.samples_csv))
    reference = inference.TreePredictor(directory, "torch")
    images = reference.image_batch(photos)
    reference_logits = reference.backend.logits(images)
    rows = []
    for name, backend, file_name in [
        ("PyTorch", "torch", inference.ONNX_FILE),
        ("ONNX", "onnx", inference.ONNX_FILE),
        ("ONNX int8 (dynamic)", "onnx", inference.QUANTIZED_ONNX_FILE),
    ]:
        if backend == "torch":
            logits, size_mb = reference_logits, np.nan
        else:
            logits = inference.OnnxBackend(directory / file_name).logits(images)
            size_mb = (directory / file_name).stat().st_size / 1e6
        rows.append(
            {
                "variant": name,
                "size_mb": size_mb,
                "latency_ms": inference.latency_in_fresh_process(directory, backend, file_name),
                **inference.logit_agreement(reference_logits, logits),
            }
        )
    table = pd.DataFrame(rows)
    print(table.round(6).to_string(index=False))
    ensure_parent_directory(arguments.output)
    arguments.output.write_text(reports.serving_report(card, table, len(photos)), encoding="utf-8")
    print(f"wrote {arguments.output}")


def run_field_kit(arguments: argparse.Namespace) -> None:
    from treewatch import field_kit

    output = arguments.output_directory
    output.mkdir(parents=True, exist_ok=True)
    page = field_kit.marker_page()
    field_kit.save_print_image(page, output / "aruco_marker_150mm.png")
    pd.DataFrame(columns=field_kit.FIELD_LOG_COLUMNS).to_csv(
        output / "field_log_template.csv", index=False, lineterminator="\n"
    )
    (output / "field_walk_checklist.md").write_text(field_kit.CHECKLIST, encoding="utf-8")
    print(f"marker id(s) found in the page: {field_kit.detect_marker_ids(page)}")
    print(f"wrote marker, field log template and checklist under {output}")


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
        pooled = metrics[
            (metrics["fold"] == baselines.POOLED)
            & (metrics["task"] == "genus")
            & (metrics["metric"] == "macro_f1")
        ]
        if pooled.empty:
            continue  # size regressions (M7) have no genus curves or confusion matrix
        title = metrics["baseline"].iloc[0]
        plots.learning_curves(
            plots.read_fold_logs(run), title, output / f"{name}_learning_curves.png"
        )
        pooled_f1[name] = (float(pooled["value"].iloc[0]), title)
    chosen = arguments.confusion_experiment or max(pooled_f1, key=lambda name: pooled_f1[name][0])
    predictions = pd.read_csv(trained[chosen] / "predictions.csv")
    plots.confusion_matrix_figure(
        predictions, pooled_f1[chosen][1], output / "confusion_matrix.png"
    )
    final_test = runs.get("final_test")
    if final_test is not None and (final_test / "predictions.csv").exists():
        test_metrics = pd.read_csv(final_test / "metrics.csv", dtype={"fold": str})
        plots.confusion_matrix_figure(
            pd.read_csv(final_test / "predictions.csv"),
            test_metrics["baseline"].iloc[0],
            output / "test_confusion_matrix.png",
            subtitle="per tree, test split, evaluated once",
        )
        print("test confusion matrix from runs/final_test")
    print(f"learning curves for {sorted(pooled_f1)}; confusion matrix of {chosen}")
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
        choices=[
            "resnet50",
            "dinov2_small",
            "dinov2_base",
            "plantclef_base",
            "bioclip2",
            "dinov2_base_448",
            "plantclef_base_448",
        ],
        help="repeat for several; default: resnet50 and dinov2_small",
    )
    embed.add_argument("--samples-csv", type=Path, default=DEFAULT_SAMPLES_CSV)
    embed.add_argument("--feature-directory", type=Path, default=Path("data/interim/features"))
    embed.add_argument(
        "--photos-only",
        action="store_true",
        help="skip video frames; the large models take seconds per image",
    )
    embed.add_argument(
        "--include-test",
        action="store_true",
        help="also embed test images; only for the final evaluation",
    )
    embed.set_defaults(handler=run_embed)

    fair = commands.add_parser(
        "fair-scores", help="practice scores on held-out places; writes reports/fair_scores.md"
    )
    fair.add_argument(
        "--recipe",
        action="append",
        choices=[
            "G0",
            "B0",
            "B2",
            "R0",
            "C1",
            "M2",
            "S1",
            "P1",
            "P2",
            "P3",
            "P4",
            "P5",
            "P6",
            "P7",
        ],
        help="repeat for several; default: all recipes",
    )
    fair.add_argument("--samples-csv", type=Path, default=DEFAULT_SAMPLES_CSV)
    fair.add_argument("--media-csv", type=Path, default=DEFAULT_MEDIA_CSV)
    fair.add_argument("--feature-directory", type=Path, default=Path("data/interim/features"))
    fair.add_argument("--feature-cache", type=Path, default=DEFAULT_FEATURE_CACHE)
    fair.add_argument("--runs-directory", type=Path, default=DEFAULT_RUNS_DIRECTORY)
    fair.add_argument("--tree-repeats", type=int, default=20, help="shuffles of the tree split")
    fair.add_argument("--shuffles", type=int, default=20, help="runs of the shuffle check")
    fair.add_argument("--workers", type=int, default=4, help="processes side by side")
    fair.add_argument("--predictions", type=Path, default=DEFAULT_FAIR_SCORE_PREDICTIONS)
    fair.add_argument("--output", type=Path, default=DEFAULT_FAIR_SCORE_REPORT)
    fair.set_defaults(handler=run_fair_scores)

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

    sweep_summary = commands.add_parser(
        "sweep-summary", help="write reports/sweep.md ranking the points of a Hydra sweep"
    )
    sweep_summary.add_argument("--runs-directory", type=Path, default=DEFAULT_RUNS_DIRECTORY)
    sweep_summary.add_argument(
        "--sweep-directory", type=Path, help="multirun folder (default: the latest one)"
    )
    sweep_summary.add_argument("--output", type=Path, default=Path("reports/sweep.md"))
    sweep_summary.set_defaults(handler=run_sweep_summary)

    rank_videos = commands.add_parser(
        "rank-videos", help="parallax and sideways motion of development-tree videos"
    )
    rank_videos.add_argument("--media-csv", type=Path, default=DEFAULT_MEDIA_CSV)
    rank_videos.add_argument("--samples-csv", type=Path, default=DEFAULT_SAMPLES_CSV)
    rank_videos.add_argument("--output", type=Path, default=Path("data/interim/video_motion.csv"))
    rank_videos.set_defaults(handler=run_rank_videos)

    reconstruct_probe = commands.add_parser(
        "reconstruct-probe",
        help="COLMAP reconstruction of chosen videos, reports/reconstruction_probe.md",
    )
    reconstruct_probe.add_argument(
        "--video", action="append", required=True, help="media_id of a video"
    )
    reconstruct_probe.add_argument("--media-csv", type=Path, default=DEFAULT_MEDIA_CSV)
    reconstruct_probe.add_argument("--samples-csv", type=Path, default=DEFAULT_SAMPLES_CSV)
    reconstruct_probe.add_argument(
        "--work-directory", type=Path, default=Path("data/interim/reconstruction")
    )
    reconstruct_probe.add_argument(
        "--output", type=Path, default=Path("reports/reconstruction_probe.md")
    )
    reconstruct_probe.add_argument("--figure-directory", type=Path, default=Path("reports/figures"))
    reconstruct_probe.set_defaults(handler=run_reconstruct_probe)

    field_kit_command = commands.add_parser(
        "field-kit", help="printable ArUco marker, field-log template and checklist"
    )
    field_kit_command.add_argument(
        "--output-directory", type=Path, default=Path("data/interim/field_kit")
    )
    field_kit_command.set_defaults(handler=run_field_kit)

    predict_command = commands.add_parser(
        "predict", help="genus of one tree from its photos (exported model)"
    )
    predict_command.add_argument("photos", nargs="+", help="photos of one tree")
    predict_command.add_argument(
        "--model-directory", type=Path, default=Path("runs/deploy/s1_best")
    )
    predict_command.add_argument("--backend", choices=["onnx", "torch"], default="onnx")
    predict_command.add_argument("--json", action="store_true", help="print JSON")
    predict_command.set_defaults(handler=run_predict)

    demo_command = commands.add_parser(
        "demo", help="local web page: upload photos of one tree, get its genus"
    )
    demo_command.add_argument("--model-directory", type=Path, default=Path("runs/deploy/s1_best"))
    demo_command.add_argument("--port", type=int, default=7860)
    demo_command.set_defaults(handler=run_demo)

    check_export_command = commands.add_parser(
        "check-export",
        help="write reports/serving.md: PyTorch vs ONNX vs int8 on development photos",
    )
    check_export_command.add_argument(
        "--model-directory", type=Path, default=Path("runs/deploy/s1_best")
    )
    check_export_command.add_argument(
        "--samples-csv", type=Path, default=Path("manifests/labelled_samples.csv")
    )
    check_export_command.add_argument("--output", type=Path, default=Path("reports/serving.md"))
    check_export_command.set_defaults(handler=run_check_export)

    explain_command = commands.add_parser(
        "explain",
        help="worst mistakes, coverage curve and Grad-CAM of an experiment; SHAP for B2",
    )
    explain_command.add_argument(
        "--experiment",
        help="experiment folder under runs/ (default: highest mean fold macro-F1 per tree)",
    )
    explain_command.add_argument("--runs-directory", type=Path, default=DEFAULT_RUNS_DIRECTORY)
    explain_command.add_argument("--samples-csv", type=Path, default=DEFAULT_SAMPLES_CSV)
    explain_command.add_argument("--feature-cache", type=Path, default=DEFAULT_FEATURE_CACHE)
    explain_command.add_argument("--output-directory", type=Path, default=Path("reports/figures"))
    explain_command.set_defaults(handler=run_explain)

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

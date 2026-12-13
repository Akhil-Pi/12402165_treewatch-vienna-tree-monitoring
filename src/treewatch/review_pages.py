"""HTML review pages for visits and match candidates, with a shared thumbnail cache.

Pages are written to data/interim/ and refer to thumbnails as thumbnails/<stem>.jpg.
"""

import html
from pathlib import Path, PurePosixPath

import cv2
import folium
import pandas as pd
from PIL import Image, ImageOps

from treewatch.register import CROWN_CLASS_TEXT, HEIGHT_CLASS_TEXT

THUMBNAIL_HEIGHT_PIXELS = 220
THUMBNAIL_JPEG_QUALITY = 80
MAP_HEIGHT_PIXELS = 420
MAP_ZOOM = 19

STYLE = """
body { font: 14px sans-serif; margin: 24px; }
section { border: 1px solid #ccc; border-radius: 6px; padding: 10px; margin-bottom: 14px; }
section.flagged { border: 2px solid red; }
.flags { color: red; font-weight: bold; }
.strip { display: flex; gap: 8px; overflow-x: auto; }
figure { margin: 0; }
img { height: 220px; }
.video img { outline: 3px solid royalblue; }
.missing { height: 220px; width: 160px; background: #eee; display: flex; align-items: center; }
figcaption { font-size: 12px; color: #555; }
.match { display: flex; gap: 12px; margin-top: 8px; align-items: flex-start; }
.candidates { max-height: 420px; overflow-y: auto; flex: 1; }
table { border-collapse: collapse; font-size: 12px; }
th, td { border-bottom: 1px solid #ddd; padding: 2px 6px; text-align: left; }
iframe { border: 1px solid #ccc; flex: 1; }
"""


def thumbnail_name(media_id: str) -> str:
    return PurePosixPath(media_id).stem + ".jpg"


def make_thumbnail(source: Path, media_kind: str, thumbnail_path: Path) -> None:
    """Save an upright photo thumbnail, or a video's middle frame."""
    if media_kind == "photo":
        with Image.open(source) as photo:
            # draft() decodes large JPEGs at reduced size, which is much faster.
            photo.draft("RGB", (4 * THUMBNAIL_HEIGHT_PIXELS, 4 * THUMBNAIL_HEIGHT_PIXELS))
            image = ImageOps.exif_transpose(photo).convert("RGB")
    else:
        video = cv2.VideoCapture(str(source))
        video.set(cv2.CAP_PROP_POS_FRAMES, video.get(cv2.CAP_PROP_FRAME_COUNT) // 2)
        frame_read, frame = video.read()
        video.release()
        if not frame_read:
            raise ValueError(f"could not read a frame from {source}")
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    image.thumbnail((2 * THUMBNAIL_HEIGHT_PIXELS, THUMBNAIL_HEIGHT_PIXELS))
    image.save(thumbnail_path, quality=THUMBNAIL_JPEG_QUALITY)


def ensure_thumbnails(
    media: pd.DataFrame, repository_root: Path, thumbnail_directory: Path
) -> list[tuple[str, str]]:
    """Create missing thumbnails; existing ones are reused. Returns (media_id, error) pairs."""
    thumbnail_directory.mkdir(parents=True, exist_ok=True)
    problems = []
    for file in media.itertuples(index=False):
        thumbnail_path = thumbnail_directory / thumbnail_name(file.media_id)
        if thumbnail_path.exists():
            continue
        try:
            make_thumbnail(repository_root / file.relative_path, file.media_kind, thumbnail_path)
        except Exception as error:  # one unreadable file must not stop the review page
            problems.append((file.media_id, str(error)))
    return problems


def figure_html(file, available_thumbnails: set[str] | None) -> str:
    caption = file.media_id
    if file.media_kind == "video" and pd.notna(file.duration_s):
        caption += f" ({file.duration_s:.0f} s)"
    if file.lens == "ultrawide":
        caption += " ultrawide"
    if file.position_in_visit == 1 and file.new_visit_reason:
        caption += f" | start: {file.new_visit_reason}"
    name = thumbnail_name(file.media_id)
    if available_thumbnails is not None and name not in available_thumbnails:
        image = '<div class="missing">no thumbnail</div>'
    else:
        image = f'<img loading="lazy" src="thumbnails/{html.escape(name)}">'
    return (
        f'<figure class="{html.escape(file.media_kind)}">{image}'
        f"<figcaption>{html.escape(caption)}</figcaption></figure>"
    )


def visit_header_html(visit) -> str:
    started = pd.Timestamp(visit.started_at_local).strftime("%Y-%m-%d %H:%M:%S")
    return (
        f"<p><b>{html.escape(visit.visit_id)}</b> {started} | {visit.photos} photos, "
        f"{visit.videos} videos | {visit.minutes} min | photo spread {visit.photo_spread_m} m "
        f"<span class='flags'>{html.escape(visit.flags)}</span></p>"
    )


def visit_section_html(visit, files: pd.DataFrame, available_thumbnails, body: str = "") -> str:
    figures = "".join(figure_html(file, available_thumbnails) for file in files.itertuples())
    css_class = "flagged" if visit.flags else ""
    return (
        f'<section id="{html.escape(visit.visit_id)}" class="{css_class}">'
        f'{visit_header_html(visit)}<div class="strip">{figures}</div>{body}</section>'
    )


def page_html(title: str, introduction: str, sections: list[str]) -> str:
    return (
        f'<!doctype html><html><head><meta charset="utf-8"><title>{html.escape(title)}</title>'
        f"<style>{STYLE}</style></head><body><h1>{html.escape(title)}</h1>{introduction}"
        + "".join(sections)
        + "</body></html>"
    )


def files_by_visit(visits: pd.DataFrame, media: pd.DataFrame) -> dict[str, pd.DataFrame]:
    files = visits.merge(
        media[["media_id", "duration_s", "latitude", "longitude"]], on="media_id", validate="1:1"
    )
    return {visit_id: group for visit_id, group in files.groupby("visit_id", sort=False)}


def render_visit_review(
    summary: pd.DataFrame,
    visits: pd.DataFrame,
    media: pd.DataFrame,
    available_thumbnails: set[str] | None = None,
) -> str:
    """One section per visit with all its thumbnails; flagged visits get a red border."""
    files = files_by_visit(visits, media)
    sections = [
        visit_section_html(visit, files[visit.visit_id], available_thumbnails)
        for visit in summary.itertuples(index=False)
    ]
    introduction = (
        f"<p>{len(summary)} visits, {len(visits)} files, {(summary['flags'] != '').sum()} "
        "flagged. Videos have a blue frame. Every visit should show one tree, all of it, "
        "and nothing else; fix wrong splits in manifests/visit_overrides.csv.</p>"
    )
    return page_html("Visit review", introduction, sections)


def class_text(code, texts: dict[int, str]) -> str:
    return texts.get(int(code), "") if pd.notna(code) else ""


def number_text(value) -> str:
    return "" if pd.isna(value) else str(int(value))


def candidate_table_html(candidates: pd.DataFrame) -> str:
    if candidates.empty:
        return "<p><b>No register tree within the search radius.</b></p>"
    header = (
        "<tr><th>#</th><th>m</th><th>BAUM_ID</th><th>species</th><th>trunk cm</th>"
        "<th>height</th><th>crown</th><th>planted</th></tr>"
    )
    rows = "".join(
        f"<tr><td>{tree.rank}</td><td>{tree.distance_m:.1f}</td><td>{tree.baum_id}</td>"
        f"<td>{html.escape(str(tree.species))}</td>"
        f"<td>{number_text(tree.trunk_circumference_cm)}</td>"
        f"<td>{class_text(tree.height_class, HEIGHT_CLASS_TEXT)}</td>"
        f"<td>{class_text(tree.crown_class, CROWN_CLASS_TEXT)}</td>"
        f"<td>{number_text(tree.planting_year)}</td></tr>"
        for tree in candidates.itertuples(index=False)
    )
    return f'<div class="candidates"><table>{header}{rows}</table></div>'


def candidate_map_html(
    position, files: pd.DataFrame, candidates: pd.DataFrame, radius_metres: float
) -> str:
    """A folium map in a lazily loaded iframe: photo positions, visit position, candidates."""
    candidate_map = folium.Map(
        location=[position.latitude, position.longitude],
        zoom_start=MAP_ZOOM,
        max_zoom=21,
        control_scale=True,
    )
    folium.Circle(
        [position.latitude, position.longitude], radius=radius_metres, color="gray", fill=False
    ).add_to(candidate_map)
    for file in files.dropna(subset=["latitude", "longitude"]).itertuples(index=False):
        folium.CircleMarker(
            [file.latitude, file.longitude],
            radius=4,
            color="royalblue" if file.media_kind == "video" else "black",
            fill=True,
            tooltip=html.escape(file.media_id),
        ).add_to(candidate_map)
    folium.Marker(
        [position.latitude, position.longitude],
        tooltip="visit position (median photo GPS)",
        icon=folium.Icon(color="red", icon="camera"),
    ).add_to(candidate_map)
    for tree in candidates.itertuples(index=False):
        label = f"#{tree.rank} {tree.baum_id} {tree.species}"
        folium.CircleMarker(
            [tree.latitude, tree.longitude],
            radius=6,
            color="darkgreen",
            fill=True,
            fill_opacity=0.6,
            tooltip=html.escape(label),
            popup=html.escape(label),
        ).add_to(candidate_map)
        folium.Marker(
            [tree.latitude, tree.longitude],
            icon=folium.DivIcon(
                html=f'<div style="font-size:10px;font-weight:bold">{tree.rank}</div>',
                icon_anchor=(-6, 6),
            ),
        ).add_to(candidate_map)
    document = candidate_map.get_root().render()
    return (
        f'<iframe loading="lazy" height="{MAP_HEIGHT_PIXELS}" '
        f'srcdoc="{html.escape(document, quote=True)}"></iframe>'
    )


def render_match_review(
    summary: pd.DataFrame,
    visits: pd.DataFrame,
    media: pd.DataFrame,
    positions: pd.DataFrame,
    candidates: pd.DataFrame,
    radius_metres: float,
    available_thumbnails: set[str] | None = None,
) -> str:
    """One card per visit: thumbnails, candidate table and map, for filling tree_matches.csv."""
    files = files_by_visit(visits, media)
    positions_by_visit = positions.set_index("visit_id")
    candidates_by_visit = dict(tuple(candidates.groupby("visit_id", sort=False)))
    empty_candidates = candidates.iloc[0:0]
    sections = []
    for visit in summary.itertuples(index=False):
        visit_candidates = candidates_by_visit.get(visit.visit_id, empty_candidates)
        body = candidate_table_html(visit_candidates)
        if visit.visit_id in positions_by_visit.index:
            position = positions_by_visit.loc[visit.visit_id]
            body += candidate_map_html(
                position, files[visit.visit_id], visit_candidates, radius_metres
            )
        else:
            body += "<p><b>No GPS position for this visit.</b></p>"
        sections.append(
            visit_section_html(
                visit,
                files[visit.visit_id],
                available_thumbnails,
                f'<div class="match">{body}</div>',
            )
        )
    introduction = (
        f"<p>{len(summary)} visits; candidates are register trees within {radius_metres:g} m of "
        "the median photo position, nearest first. The nearest tree is often wrong: the camera "
        "stands 10 to 15 m back. Record one row per visit in manifests/tree_matches.csv: "
        "visit_id, baum_id, confidence (sure, unsure, no_tree), notes.</p>"
    )
    return page_html("Match review", introduction, sections)

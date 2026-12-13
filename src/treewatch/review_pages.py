"""HTML review pages for visits and match candidates, with a shared thumbnail cache.

Pages are written to data/interim/ and refer to thumbnails as thumbnails/<stem>.jpg.
"""

import html
import json
from pathlib import Path, PurePosixPath
from urllib.parse import quote

import cv2
import folium
import pandas as pd
import xyzservices.providers as tile_providers
from PIL import Image, ImageOps

from treewatch.matching import MATCH_CONFIDENCE_VALUES, TREE_MATCHES_COLUMNS, genus_summary
from treewatch.register import CROWN_CLASS_TEXT, HEIGHT_CLASS_TEXT

THUMBNAIL_HEIGHT_PIXELS = 220
THUMBNAIL_JPEG_QUALITY = 80
MAP_HEIGHT_PIXELS = 420
MAP_ZOOM = 19
# Esri imagery has no tiles beyond zoom 19 in most places; Leaflet upscales them.
SATELLITE_MAX_NATIVE_ZOOM = 19
MAP_MAX_ZOOM = 21
# Bump the version when visit IDs change meaning (for example after regrouping), so edits
# saved in the browser under old IDs cannot override the new tree_matches.csv.
MATCHES_STORAGE_KEY = "treewatch:tree_matches:v2"
GENUS_LIST_ID = "register-genera"
POSITRON_TILE_URL = "https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png"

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
section.done { border-left: 8px solid seagreen; }
section.incomplete { border-left: 8px solid orange; }
.genera { font-size: 12px; margin: 6px 0 2px; }
.controls { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; margin-top: 8px; }
.controls input[type=text] { width: 120px; }
.controls input.notes { width: 360px; }
#progress { position: sticky; top: 0; background: #fff; padding: 8px 0; z-index: 10;
  border-bottom: 1px solid #ccc; display: flex; gap: 12px; align-items: center; }
#progress-text { font-weight: bold; }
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


def figure_html(
    file, available_thumbnails: set[str] | None, original_link_prefix: str | None = None
) -> str:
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
    if original_link_prefix is not None:
        # Opens the full-resolution original, to zoom in on bark and leaves.
        href = quote(f"{original_link_prefix}/{file.relative_path}")
        image = f'<a href="{html.escape(href)}" target="_blank">{image}</a>'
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


def visit_section_html(
    visit,
    files: pd.DataFrame,
    available_thumbnails,
    body: str = "",
    original_link_prefix: str | None = None,
) -> str:
    figures = "".join(
        figure_html(file, available_thumbnails, original_link_prefix) for file in files.itertuples()
    )
    css_class = "flagged" if visit.flags else ""
    visit_id = html.escape(visit.visit_id, quote=True)
    return (
        f'<section id="{visit_id}" data-visit="{visit_id}" class="{css_class}">'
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
        media[["media_id", "relative_path", "duration_s", "latitude", "longitude"]],
        on="media_id",
        validate="1:1",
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


def candidate_table_html(candidates: pd.DataFrame, visit_id: str) -> str:
    """Candidate trees with a radio button each, preceded by a genus summary line."""
    if candidates.empty:
        return "<p><b>No register tree within the search radius.</b></p>"
    radio_name = html.escape(f"pick-{visit_id}", quote=True)
    header = (
        "<tr><th></th><th>#</th><th>m</th><th>BAUM_ID</th><th>species</th><th>trunk cm</th>"
        "<th>height</th><th>crown</th><th>planted</th></tr>"
    )
    rows = "".join(
        f'<tr><td><input type="radio" name="{radio_name}" value="{tree.baum_id}"></td>'
        f"<td>{tree.rank}</td><td>{tree.distance_m:.1f}</td><td>{tree.baum_id}</td>"
        f"<td>{html.escape(str(tree.species))}</td>"
        f"<td>{number_text(tree.trunk_circumference_cm)}</td>"
        f"<td>{class_text(tree.height_class, HEIGHT_CLASS_TEXT)}</td>"
        f"<td>{class_text(tree.crown_class, CROWN_CLASS_TEXT)}</td>"
        f"<td>{number_text(tree.planting_year)}</td></tr>"
        for tree in candidates.itertuples(index=False)
    )
    summary = html.escape(genus_summary(candidates))
    return (
        f'<div class="candidates"><p class="genera">{summary}</p>'
        f"<table>{header}{rows}</table></div>"
    )


def match_controls_html() -> str:
    """Other BAUM_ID, confidence, notes and owner genus; the inline script saves them."""
    options = '<option value="">confidence?</option>' + "".join(
        f'<option value="{value}">{value}</option>' for value in MATCH_CONFIDENCE_VALUES
    )
    return (
        '<div class="controls">'
        '<label>other BAUM_ID <input type="text" class="other-baum-id" inputmode="numeric">'
        "</label>"
        f'<select class="confidence">{options}</select>'
        '<input type="text" class="notes" placeholder="notes">'
        '<label title="only for no_tree: the genus you identified, as the register spells it">'
        f'owner genus <input type="text" class="owner-genus" list="{GENUS_LIST_ID}"></label>'
        "</div>"
    )


def rank_icon(rank: int) -> folium.DivIcon:
    """A numbered circle, so markers match the rank column of the table."""
    return folium.DivIcon(
        html=(
            '<div style="width:18px;height:18px;border-radius:9px;background:#2e7d32;'
            "color:#fff;font:bold 10px sans-serif;text-align:center;line-height:18px;"
            f'border:1px solid #fff">{rank}</div>'
        ),
        icon_size=(18, 18),
        icon_anchor=(9, 9),
    )


def candidate_map_html(
    position, files: pd.DataFrame, candidates: pd.DataFrame, radius_metres: float
) -> str:
    """A folium map in a lazily loaded iframe: photo positions, visit position, candidates."""
    candidate_map = folium.Map(
        location=[position.latitude, position.longitude],
        zoom_start=MAP_ZOOM,
        max_zoom=MAP_MAX_ZOOM,
        control_scale=True,
        tiles=None,
    )
    # OpenStreetMap's own tiles are refused for pages opened from a local file, so the base
    # map comes from CARTO. xyzservices' CARTO entry adds an API-key parameter that the
    # tile server does not need (checked Dec 2026), so its URL is given here without it.
    positron = tile_providers.CartoDB.Positron
    folium.TileLayer(
        tiles=POSITRON_TILE_URL,
        attr=positron.html_attribution,
        name="Map",
        subdomains=positron.subdomains,
        max_zoom=MAP_MAX_ZOOM,
        max_native_zoom=positron.max_zoom,
    ).add_to(candidate_map)
    folium.TileLayer(
        tile_providers.Esri.WorldImagery,
        name="Satellite",
        max_zoom=MAP_MAX_ZOOM,
        max_native_zoom=SATELLITE_MAX_NATIVE_ZOOM,
        show=False,
    ).add_to(candidate_map)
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
        trunk = number_text(tree.trunk_circumference_cm) or "?"
        label = html.escape(f"#{tree.rank} {tree.baum_id} {tree.species}, trunk {trunk} cm")
        folium.Marker(
            [tree.latitude, tree.longitude],
            icon=rank_icon(tree.rank),
            tooltip=label,
            popup=label,
        ).add_to(candidate_map)
    folium.LayerControl(collapsed=False).add_to(candidate_map)
    document = candidate_map.get_root().render()
    return (
        f'<iframe loading="lazy" height="{MAP_HEIGHT_PIXELS}" '
        f'srcdoc="{html.escape(document, quote=True)}"></iframe>'
    )


def script_json(value) -> str:
    """JSON safe inside a <script> element: no "</script>" can end it early."""
    return json.dumps(value, ensure_ascii=False).replace("<", "\\u003c")


# Raw string: the JavaScript's own escapes (\n in strings and regexes) must reach the page.
MATCH_FORM_SCRIPT = r"""
const STORAGE_KEY = __STORAGE_KEY__;
const VISIT_IDS = __VISIT_IDS__;
const FROM_CSV = __FROM_CSV__;
const COLUMNS = __COLUMNS__;
const NEEDS_TREE = ["sure", "genus_only", "unsure"];
let saved = {};
try { saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}"); } catch (error) { saved = {}; }

function emptyMatch() { return {baum_id: "", confidence: "", notes: "", owner_genus: ""}; }
function currentMatch(visitId) {
  return {...emptyMatch(), ...(saved[visitId] || FROM_CSV[visitId] || {})};
}
function isDone(match) {
  return match.confidence === "no_tree"
    || (NEEDS_TREE.includes(match.confidence) && match.baum_id !== "");
}
function cardOf(visitId) {
  return document.querySelector(`section[data-visit="${CSS.escape(visitId)}"]`);
}

function readCard(card) {
  const other = card.querySelector(".other-baum-id").value.trim();
  const picked = card.querySelector("input[type=radio]:checked");
  return {
    baum_id: other || (picked ? picked.value : ""),
    confidence: card.querySelector(".confidence").value,
    notes: card.querySelector(".notes").value,
    owner_genus: card.querySelector(".owner-genus").value.trim(),
  };
}

function writeCard(card, match) {
  let onList = false;
  card.querySelectorAll("input[type=radio]").forEach((radio) => {
    radio.checked = radio.value === match.baum_id;
    onList = onList || radio.checked;
  });
  card.querySelector(".other-baum-id").value = onList ? "" : match.baum_id;
  card.querySelector(".confidence").value = match.confidence;
  card.querySelector(".notes").value = match.notes;
  card.querySelector(".owner-genus").value = match.owner_genus;
}

function showState(card, match) {
  const started = match.confidence !== "" || match.baum_id !== "";
  card.classList.toggle("done", isDone(match));
  card.classList.toggle("incomplete", started && !isDone(match));
}

function updateProgress() {
  const done = VISIT_IDS.filter((visitId) => isDone(currentMatch(visitId))).length;
  document.getElementById("progress-text").textContent = `${done} of ${VISIT_IDS.length} done`;
}

function save(card) {
  const match = readCard(card);
  saved[card.dataset.visit] = match;
  localStorage.setItem(STORAGE_KEY, JSON.stringify(saved));
  showState(card, match);
  updateProgress();
}

document.addEventListener("input", (event) => {
  const card = event.target.closest("section[data-visit]");
  if (!card) return;
  const target = event.target;
  if (target.matches("input[type=radio]")) {
    card.querySelector(".other-baum-id").value = "";
  } else if (target.matches(".other-baum-id") && target.value.trim() !== "") {
    card.querySelectorAll("input[type=radio]").forEach((radio) => { radio.checked = false; });
  } else if (target.matches(".confidence") && target.value === "no_tree") {
    card.querySelectorAll("input[type=radio]").forEach((radio) => { radio.checked = false; });
    card.querySelector(".other-baum-id").value = "";
  }
  save(card);
});

function csvField(value) {
  return /[",\r\n]/.test(value) ? `"${value.replace(/"/g, '""')}"` : value;
}

function matchesCsv() {
  const lines = [COLUMNS.join(",")];
  VISIT_IDS.forEach((visitId) => {
    const match = currentMatch(visitId);
    const fields = [visitId, match.baum_id, match.confidence, match.notes, match.owner_genus];
    lines.push(fields.map(csvField).join(","));
  });
  return lines.join("\n") + "\n";
}

document.getElementById("download").addEventListener("click", () => {
  const blob = new Blob([matchesCsv()], {type: "text/csv"});
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = "tree_matches.csv";
  link.click();
  URL.revokeObjectURL(link.href);
});

document.getElementById("discard").addEventListener("click", () => {
  if (!confirm("Discard all edits made in this browser and reload from tree_matches.csv?")) return;
  localStorage.removeItem(STORAGE_KEY);
  saved = {};
  VISIT_IDS.forEach((visitId) => {
    const card = cardOf(visitId);
    if (card) { writeCard(card, currentMatch(visitId)); showState(card, currentMatch(visitId)); }
  });
  updateProgress();
});

VISIT_IDS.forEach((visitId) => {
  const card = cardOf(visitId);
  if (card) { writeCard(card, currentMatch(visitId)); showState(card, currentMatch(visitId)); }
});
updateProgress();
"""


def match_form_script(visit_ids: list[str], existing_matches: pd.DataFrame | None) -> str:
    """The inline script, with the visit order and any existing matches embedded as JSON."""
    from_csv = {}
    if existing_matches is not None:
        for row in existing_matches.itertuples(index=False):
            from_csv[row.visit_id] = {
                "baum_id": row.baum_id,
                "confidence": row.confidence,
                "notes": row.notes,
                "owner_genus": getattr(row, "owner_genus", ""),
            }
    replacements = {
        "__STORAGE_KEY__": script_json(MATCHES_STORAGE_KEY),
        "__VISIT_IDS__": script_json(visit_ids),
        "__FROM_CSV__": script_json(from_csv),
        "__COLUMNS__": script_json(TREE_MATCHES_COLUMNS),
    }
    script = MATCH_FORM_SCRIPT
    for placeholder, value in replacements.items():
        script = script.replace(placeholder, value)
    return f"<script>{script}</script>"


def render_match_review(
    summary: pd.DataFrame,
    visits: pd.DataFrame,
    media: pd.DataFrame,
    positions: pd.DataFrame,
    candidates: pd.DataFrame,
    radius_metres: float,
    available_thumbnails: set[str] | None = None,
    existing_matches: pd.DataFrame | None = None,
    original_link_prefix: str | None = None,
    genus_choices: list[str] | None = None,
) -> str:
    """One form card per visit: thumbnails, genus summary, candidate table, map and controls.

    Choices autosave in the browser and are downloaded as tree_matches.csv.
    """
    files = files_by_visit(visits, media)
    positions_by_visit = positions.set_index("visit_id")
    candidates_by_visit = dict(tuple(candidates.groupby("visit_id", sort=False)))
    empty_candidates = candidates.iloc[0:0]
    sections = []
    for visit in summary.itertuples(index=False):
        visit_candidates = candidates_by_visit.get(visit.visit_id, empty_candidates)
        body = candidate_table_html(visit_candidates, visit.visit_id)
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
                f'<div class="match">{body}</div>{match_controls_html()}',
                original_link_prefix,
            )
        )
    introduction = (
        '<div id="progress"><span id="progress-text"></span>'
        '<button id="download" type="button">Download tree_matches.csv</button>'
        '<button id="discard" type="button">Discard browser edits</button></div>'
        f"<p>{len(summary)} visits; candidates are register trees within {radius_metres:g} m of "
        "the median photo position, nearest first. The nearest tree is often wrong: the camera "
        "stands 10 to 15 m back. Pick a tree (or type another BAUM_ID), set the confidence "
        "(sure, genus_only, unsure, no_tree) and add notes. Choices are saved in this browser; "
        "download the file, save it as manifests/tree_matches.csv and run "
        "<code>treewatch check-matches</code>. Click a thumbnail to open the original.</p>"
    )
    script = match_form_script(summary["visit_id"].tolist(), existing_matches)
    genus_options = "".join(
        f'<option value="{html.escape(genus)}">' for genus in sorted(genus_choices or [])
    )
    script = f'<datalist id="{GENUS_LIST_ID}">{genus_options}</datalist>' + script
    return page_html("Match review", introduction, sections).replace("</body>", f"{script}</body>")

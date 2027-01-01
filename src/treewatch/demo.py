"""Local web demo: add photos of one tree, get its genus from the exported ONNX model.

Runs on this computer only (no public link, no usage statistics), because tree photos can show
people and number plates. Needs the `serving` and `demo` dependency groups, not PyTorch.
"""

from html import escape
from pathlib import Path

from treewatch.inference import TreePredictor

LOCAL_ADDRESS = "127.0.0.1"
DEFAULT_PORT = 7860
# Checked once per lifetime, so uploaded copies are gone after two hours at the latest.
UPLOAD_LIFETIME_SECONDS = 3600
STYLE_SHEET = Path(__file__).with_name("demo.css")
OTHER_CLASS = "Other"
OTHER_DESCRIPTION = "a genus the model does not know"
# Includes genera that may become classes when the dataset grows; others show the genus only.
COMMON_NAMES = {
    "Acer": "maple",
    "Aesculus": "horse chestnut",
    "Celtis": "hackberry",
    "Fraxinus": "ash",
    "Koelreuteria": "golden rain tree",
    "Pinus": "pine",
    "Platanus": "plane tree",
    "Populus": "poplar",
    "Prunus": "cherry or plum",
    "Quercus": "oak",
    "Tilia": "linden",
}
READY_MESSAGE = (
    "Add photos of one tree, for example the whole tree, the trunk with its bark, and the "
    "branches. The genus appears here."
)
PHOTOS_ADDED_MESSAGE = "Press Identify tree to see the genus."
NO_PHOTOS_MESSAGE = "There are no photos yet. Add at least one photo of the tree, then try again."
UNREADABLE_PHOTO_MESSAGE = (
    "One of the files is not a readable photo. Remove it or add it again as JPG or PNG."
)


def common_name(genus: str) -> str:
    return OTHER_DESCRIPTION if genus == OTHER_CLASS else COMMON_NAMES.get(genus, "")


def display_name(genus: str) -> str:
    common = common_name(genus)
    return f"{genus} ({common})" if common else genus


def display_probability(probability: float) -> str:
    """Whole percent, but never a certain-looking 100% or 0%."""
    if probability >= 0.995:
        return "over 99%"
    if probability < 0.005:
        return "under 1%"
    return f"{probability:.0%}"


def photo_captions(prediction: dict) -> list[str]:
    """Each photo's own guess, in the order of the photos."""
    guesses = [image["top"] for image in prediction["images"]]
    return [f"{genus}, {display_probability(probability)}" for genus, probability in guesses]


def message_html(message: str, is_problem: bool = False) -> str:
    role, name = ("alert", "problem") if is_problem else ("status", "ready")
    return f'<p class="message {name}" role="{role}">{escape(message)}</p>'


def common_name_html(genus: str) -> str:
    common = COMMON_NAMES.get(genus)
    return f" <span>{escape(common)}</span>" if common else ""


def answer_html(prediction: dict) -> str:
    """The tree's genus in large type, then its most likely genera as bars."""
    best_genus, _ = prediction["tree"][0]
    photo_count = len(prediction["images"])
    basis = "from 1 photo" if photo_count == 1 else f"average of {photo_count} photos"
    rows = "".join(
        f'<li><span class="genus">{escape(genus)}{common_name_html(genus)}</span>'
        f'<span class="probability">{display_probability(probability)}</span>'
        f'<span class="track" aria-hidden="true">'
        f'<span class="bar" style="--share: {probability:.4f}"></span></span></li>'
        for genus, probability in prediction["tree"]
    )
    return (
        '<div class="answer" role="status">'
        f"<h2>{escape(best_genus)}</h2>"
        f'<p class="common-name">{escape(common_name(best_genus))}</p>'
        f"<ol>{rows}</ol>"
        f'<p class="basis">Model confidence, {basis}</p>'
        "</div>"
    )


def reliability_html(card: dict) -> str:
    """How often the model was right, always visible; what it knows, on request."""
    known = [display_name(genus) for genus in card["classes"] if genus != OTHER_CLASS]
    result = card.get("test_result", {})
    headline = ""
    if "correct_trees" in result:
        headline = (
            f"<p><strong>Right on {result['correct_trees']} of {result['trees']} test trees"
            "</strong></p>"
        )
    details = [f"<p>It knows {len(known)} genera: {escape(', '.join(known))}.</p>"]
    details.append("<p>Any other tree should come out as Other.</p>")
    details.append("<p>It only looks at the middle square of each photo, as shown here.</p>")
    if result:
        low, high = result["ci_95"]
        details.append(
            f"<p>Test macro-F1 {result['value']:.2f} (95% interval {low:.2f} to {high:.2f}) "
            f"on {result['trees']} trees it had never seen.</p>"
        )
    return (
        f'<div class="reliability">{headline}'
        "<p>The confidence can be high even when the answer is wrong.</p>"
        f"<details><summary>What the model knows</summary>{''.join(details)}</details></div>"
    )


def build_app(predictor: TreePredictor):
    """The Gradio page around `TreePredictor.predict_tree`."""
    import gradio

    def identify(photos: list[tuple[str, str | None]] | None):
        """Photos with their own guess as caption, and the answer for the tree."""
        if not photos:
            return gradio.skip(), message_html(NO_PHOTOS_MESSAGE, is_problem=True)
        paths = [Path(path) for path, _ in photos]
        try:
            prediction = predictor.predict_tree(paths)
        except OSError:  # PIL's error for a file that is not a readable image
            return gradio.skip(), message_html(UNREADABLE_PHOTO_MESSAGE, is_problem=True)
        captioned = list(zip(map(str, paths), photo_captions(prediction), strict=True))
        return captioned, answer_html(prediction)

    def forget_answer(photos: list[tuple[str, str | None]] | None):
        """After photos were added or removed, the old guesses no longer describe the set."""
        message = PHOTOS_ADDED_MESSAGE if photos else READY_MESSAGE
        return [(path, None) for path, _ in photos or []], message_html(message)

    with gradio.Blocks(
        title="TreeWatch Vienna",
        analytics_enabled=False,
        delete_cache=(UPLOAD_LIFETIME_SECONDS, UPLOAD_LIFETIME_SECONDS),
    ) as app:
        gradio.HTML(
            "<header><h1>TreeWatch Vienna</h1>"
            "<p>Find the genus of a street or park tree from your photos</p></header>"
        )
        with gradio.Row(elem_id="workspace"):
            with gradio.Column(scale=3, min_width=340):
                # File paths keep the original bytes, so the EXIF rotation reaches `load_image`.
                photos = gradio.Gallery(
                    label="Photos of one tree",
                    type="filepath",
                    file_types=["image"],
                    sources=["upload"],
                    interactive=True,
                    columns=2,
                    height="auto",
                    object_fit="cover",
                    buttons=[],
                    elem_id="photos",
                )
            with gradio.Column(scale=2, min_width=300, elem_id="result"):
                identify_button = gradio.Button("Identify tree", variant="primary", size="lg")
                answer = gradio.HTML(message_html(READY_MESSAGE), elem_id="answer")
                gradio.HTML(reliability_html(predictor.card))
        identify_button.click(identify, photos, [photos, answer], api_name="identify")
        gradio.on(
            [photos.upload, photos.delete],
            forget_answer,
            photos,
            [photos, answer],
            show_progress="hidden",
            api_visibility="private",
        )
    return app


def page_style() -> dict:
    """Launch options that define the look; everything is served from this computer."""
    import gradio

    theme = gradio.themes.Default(
        primary_hue="green",
        neutral_hue="neutral",
        radius_size="sm",
    ).set(
        body_background_fill="#f6f6f5",
        body_background_fill_dark="#141414",
        body_text_color="#1b1c1b",
        body_text_color_dark="#ededeb",
        body_text_color_subdued="#595c59",
        body_text_color_subdued_dark="#a9aca9",
        block_background_fill="#ffffff",
        block_background_fill_dark="#1c1c1c",
        block_shadow="none",
        border_color_primary="#dededc",
        border_color_primary_dark="#343534",
        button_primary_background_fill="#1f6b3a",
        button_primary_background_fill_hover="#18572f",
        button_primary_background_fill_dark="#2a7a47",
        button_primary_background_fill_hover_dark="#236a3d",
        button_primary_text_color="#ffffff",
        button_primary_shadow="none",
        button_primary_shadow_hover="none",
    )
    return {
        "theme": theme,
        "css_paths": STYLE_SHEET,
        "footer_links": [],
    }


def launch_app(model_directory: Path, port: int = DEFAULT_PORT) -> None:
    """Serve the demo on this computer until Ctrl+C."""
    app = build_app(TreePredictor(model_directory))
    app.launch(
        server_name=LOCAL_ADDRESS,
        server_port=port,
        share=False,
        inbrowser=True,
        run_history=False,
        **page_style(),
    )

"""Local web demo: upload photos of one tree, get its genus from the exported ONNX model.

Runs on this computer only (no public link, no usage statistics), because tree photos can show
people and number plates. Needs the `serving` and `demo` dependency groups, not PyTorch.
"""

from pathlib import Path

from treewatch.inference import TOP_COUNT, TreePredictor

LOCAL_ADDRESS = "127.0.0.1"
DEFAULT_PORT = 7860
# Checked once per lifetime, so uploaded copies are gone after two hours at the latest.
UPLOAD_LIFETIME_SECONDS = 3600
OTHER_CLASS = "Other"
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
PHOTO_TABLE_HEADERS = ["Photo", "Best guess", "Probability"]


def display_name(genus: str) -> str:
    if genus == OTHER_CLASS:
        return "Other (a genus the model does not know)"
    common_name = COMMON_NAMES.get(genus)
    return f"{genus} ({common_name})" if common_name else genus


def prediction_for_display(prediction: dict) -> tuple[dict[str, float], list[list[str]]]:
    """Tree probabilities by display name, and one table row per photo."""
    tree = {display_name(genus): probability for genus, probability in prediction["tree"]}
    photos = []
    for image in prediction["images"]:
        genus, probability = image["top"]
        photos.append([Path(image["image"]).name, display_name(genus), f"{probability:.0%}"])
    return tree, photos


def reliability_text(card: dict) -> str:
    """What the model knows and how well it did, taken from the model card."""
    known = ", ".join(display_name(genus) for genus in card["classes"] if genus != OTHER_CLASS)
    lines = [f"**Genera it knows:** {known}. Everything else should come out as Other."]
    result = card.get("test_result")
    if result:
        low, high = result["ci_95"]
        lines.append(
            f"**Test result:** macro-F1 {result['value']:.2f} "
            f"(95% interval {low:.2f} to {high:.2f}) on {result['trees']} trees "
            "it had never seen."
        )
    lines.append(
        "**Probabilities** are the model's own confidence and can be high for a wrong answer."
    )
    return "\n\n".join(lines)


def build_app(predictor: TreePredictor):
    """The Gradio page around `TreePredictor.predict_tree`."""
    import gradio

    def identify(photo_paths: list[str] | None):
        if not photo_paths:
            raise gradio.Error("Add at least one photo first.")
        try:
            prediction = predictor.predict_tree([Path(path) for path in photo_paths])
        except OSError as error:  # PIL's error for a file that is not a readable image
            raise gradio.Error("One of the files could not be read as a photo.") from error
        return prediction_for_display(prediction)

    with gradio.Blocks(
        title="TreeWatch Vienna",
        analytics_enabled=False,
        delete_cache=(UPLOAD_LIFETIME_SECONDS, UPLOAD_LIFETIME_SECONDS),
    ) as app:
        gradio.Markdown(
            "# TreeWatch Vienna\n"
            "Add one or more photos of the **same tree** to find out its genus. "
            "The result is the average over all photos."
        )
        with gradio.Row():
            with gradio.Column():
                # File keeps the original bytes, so the EXIF rotation reaches `load_image`.
                photos = gradio.File(
                    label="Photos of one tree",
                    file_count="multiple",
                    file_types=["image"],
                    type="filepath",
                )
                identify_button = gradio.Button("Identify tree", variant="primary")
                preview = gradio.Gallery(label="Your photos", columns=3, interactive=False)
            with gradio.Column():
                tree_label = gradio.Label(label="This tree", num_top_classes=TOP_COUNT)
                photo_table = gradio.Dataframe(
                    label="Each photo on its own", headers=PHOTO_TABLE_HEADERS, interactive=False
                )
        with gradio.Accordion("How reliable is this?", open=False):
            gradio.Markdown(reliability_text(predictor.card))
        photos.change(lambda paths: paths or [], photos, preview, api_visibility="private")
        identify_button.click(identify, photos, [tree_label, photo_table], api_name="identify")
    return app


def launch_app(model_directory: Path, port: int = DEFAULT_PORT) -> None:
    """Serve the demo on this computer until Ctrl+C."""
    app = build_app(TreePredictor(model_directory))
    app.launch(
        server_name=LOCAL_ADDRESS,
        server_port=port,
        share=False,
        inbrowser=True,
        run_history=False,
    )

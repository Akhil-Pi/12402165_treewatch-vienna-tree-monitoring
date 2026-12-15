"""Field kit for the scale-marker walk: printable ArUco marker, field-log template, checklist.

The marker gives the reconstruction its metric scale: its printed side length is measured with
a ruler, and the reconstructed side length is compared with it. The register's circumference
is never used to set the scale, because the baseline is scored against it.
"""

import cv2
import numpy as np
from PIL import Image

MARKER_DICTIONARY = cv2.aruco.DICT_4X4_50
MARKER_ID = 0
MARKER_SIDE_MILLIMETRES = 150
PRINT_DOTS_PER_INCH = 300
A4_MILLIMETRES = (210, 297)
CHECK_RULER_MILLIMETRES = 100
MILLIMETRES_PER_INCH = 25.4
FIELD_LOG_COLUMNS = ["baum_id", "first_photo_time", "marker_side_mm", "notes"]


def millimetres_to_pixels(millimetres: float) -> int:
    return round(millimetres / MILLIMETRES_PER_INCH * PRINT_DOTS_PER_INCH)


def marker_page() -> np.ndarray:
    """An A4 page (grey, 300 dpi) with the marker centred and a 10 cm check ruler below it.

    The ruler lets the printout be checked: if it does not measure 10 cm, the printer scaled
    the page, and the marker side must be measured and logged anyway.
    """
    width, height = (millimetres_to_pixels(side) for side in A4_MILLIMETRES)
    page = np.full((height, width), 255, dtype=np.uint8)
    side = millimetres_to_pixels(MARKER_SIDE_MILLIMETRES)
    dictionary = cv2.aruco.getPredefinedDictionary(MARKER_DICTIONARY)
    marker = cv2.aruco.generateImageMarker(dictionary, MARKER_ID, side)
    top, left = (height - side) // 2 - millimetres_to_pixels(20), (width - side) // 2
    page[top : top + side, left : left + side] = marker

    ruler_length = millimetres_to_pixels(CHECK_RULER_MILLIMETRES)
    ruler_y = top + side + millimetres_to_pixels(25)
    ruler_left = (width - ruler_length) // 2
    cv2.line(page, (ruler_left, ruler_y), (ruler_left + ruler_length, ruler_y), 0, 4)
    for millimetre in range(0, CHECK_RULER_MILLIMETRES + 1, 10):
        x = ruler_left + millimetres_to_pixels(millimetre)
        tick = millimetres_to_pixels(4 if millimetre % 50 else 7)
        cv2.line(page, (x, ruler_y - tick), (x, ruler_y), 0, 3)
    labels = [
        (f"ArUco 4x4_50, id {MARKER_ID}: print at 100 % (no fit to page)", top - 60),
        (f"marker side should be {MARKER_SIDE_MILLIMETRES} mm; measure and log it", top - 20),
        (f"this line should be {CHECK_RULER_MILLIMETRES // 10} cm", ruler_y + 70),
    ]
    for text, y in labels:
        cv2.putText(page, text, (left, y), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 0, 2, cv2.LINE_AA)
    return page


def save_print_image(page: np.ndarray, path) -> None:
    """PNG with its print resolution stored, so printing at 100 % gives true size."""
    Image.fromarray(page).save(path, dpi=(PRINT_DOTS_PER_INCH, PRINT_DOTS_PER_INCH))


def detect_marker_ids(image: np.ndarray) -> list[int]:
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(MARKER_DICTIONARY))
    _, ids, _ = detector.detectMarkers(image)
    return [] if ids is None else sorted(int(marker_id) for marker_id in ids.ravel())


CHECKLIST = f"""# Field walk checklist: scale-marker videos

For 25 to 30 trees: single stem, no tree guard, a spread of sizes, clear access on one side.
Pick each tree's `BAUM_ID` on the map beforehand.

## Before the walk

- [ ] Print `aruco_marker_150mm.png` at 100 % (no "fit to page"); the check line must measure
      10 cm. Glue the page to cardboard.
- [ ] Measure the printed marker side with a ruler and note it ({MARKER_SIDE_MILLIMETRES} mm
      if printed exactly). Log the measured value, never the nominal one.
- [ ] **Open item:** check at what height Stadt Wien measures `STAMMUMFANG` (presumed 1.0 m)
      and strap the marker there.
- [ ] Elastic band, phone charged, video set to 1080p or 4K at 30 fps, 1x lens.

## Per tree

1. **Photos first**, before the marker goes on, so classification images never show it.
2. Strap the marker to the trunk at the measurement height, facing the walking side.
3. **Clip A, trunk orbit (20 to 30 s):** hold still 1 to 2 s; walk slowly on a 2 to 3 m arc,
   phone at chest height aimed at the trunk; cover at least 180 degrees, ideally 270 or more;
   include the trunk base and some ground.
4. **Clip B, whole tree (15 to 20 s):** from 8 to 15 m, walk sideways 3 to 5 m with the whole
   tree, some ground and buildings in frame.
5. Lock focus and exposure (tap and hold). No zoom.
6. Fill one row of `field_log_template.csv`: `BAUM_ID`, time of the first photo, measured
   marker side in mm, notes (wind, obstacles, partial orbit).

## Avoid

- Turning on the spot (no parallax), fast pans, mostly sky, fences filling the frame.
- Wind, dusk, traffic in front of the tree. Overcast light is best.
"""

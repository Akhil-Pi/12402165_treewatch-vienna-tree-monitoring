from treewatch.field_kit import (
    MARKER_ID,
    MARKER_SIDE_MILLIMETRES,
    PRINT_DOTS_PER_INCH,
    detect_marker_ids,
    marker_page,
    millimetres_to_pixels,
)


def test_marker_size_matches_150_mm_at_300_dpi():
    assert MARKER_SIDE_MILLIMETRES == 150 and PRINT_DOTS_PER_INCH == 300
    assert millimetres_to_pixels(150) == 1772


def test_marker_page_is_a4_and_the_marker_is_detected():
    page = marker_page()
    assert page.shape[:2] == (millimetres_to_pixels(297), millimetres_to_pixels(210))
    assert detect_marker_ids(page) == [MARKER_ID]

import numpy as np

from src.enhance import draw_corners, enhance_scan


# --- enhance_scan -----------------------------------------------------------

def test_enhance_scan_returns_binary_greyscale_image():
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, size=(120, 160, 3), dtype=np.uint8)

    result = enhance_scan(image)

    assert result.shape == (120, 160)  # single channel, same height/width
    assert result.dtype == np.uint8
    assert set(np.unique(result)) <= {0, 255}  # pure black and white only


def test_enhance_scan_turns_an_evenly_lit_page_white():
    page = np.full((100, 100, 3), 200, dtype=np.uint8)

    result = enhance_scan(page)

    assert (result == 255).all()


# --- draw_corners -----------------------------------------------------------

def _square_corners():
    return np.array(
        [[20, 20], [180, 20], [180, 180], [20, 180]], dtype="float32"
    ).reshape(4, 1, 2)


def test_draw_corners_does_not_modify_the_input_image():
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    before = image.copy()

    annotated = draw_corners(image, _square_corners())

    np.testing.assert_array_equal(image, before)  # original untouched
    assert annotated.shape == image.shape
    assert not np.array_equal(annotated, image)  # but something was drawn


def test_draw_corners_marks_each_corner_in_red():
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    corners = _square_corners()

    annotated = draw_corners(image, corners)

    for x, y in corners.reshape(4, 2).astype(int):
        assert tuple(annotated[y, x]) == (0, 0, 255)  # BGR red

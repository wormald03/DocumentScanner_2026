import itertools

import cv2
import numpy as np
import pytest

from src.scanner import (
    find_document_corners,
    order_points,
    scan_document,
    warp_perspective,
)

# A skewed rectangle, listed in the order the scanner should return:
# top-left, top-right, bottom-right, bottom-left
ORDERED_RECT = np.array(
    [[10, 10], [110, 20], [100, 90], [5, 80]], dtype="float32"
)


# --- order_points -----------------------------------------------------------

@pytest.mark.parametrize("perm", list(itertools.permutations(range(4))))
def test_order_points_ignores_input_order(perm):
    """Whichever order the 4 corners arrive in, the output order is the same."""
    shuffled = ORDERED_RECT[list(perm)]
    np.testing.assert_array_equal(order_points(shuffled), ORDERED_RECT)


def test_order_points_returns_float32_4x2():
    result = order_points(ORDERED_RECT)
    assert result.shape == (4, 2)
    assert result.dtype == np.float32


# --- warp_perspective -------------------------------------------------------

def test_warp_output_size_matches_longest_edges():
    image = np.zeros((300, 400, 3), dtype=np.uint8)
    corners = np.array(
        [[50, 50], [250, 50], [250, 150], [50, 150]], dtype="float32"
    ).reshape(4, 1, 2)

    warped = warp_perspective(image, corners)

    assert warped.shape == (100, 200, 3)  # height 100, width 200


def test_warp_flattens_a_skewed_page(synthetic_document):
    """After warping, the output should be (almost) entirely the bright page."""
    image, true_corners = synthetic_document

    warped = warp_perspective(image, true_corners.reshape(4, 1, 2))

    # Ignore a thin border where edge pixels blend with the dark background
    centre = warped[10:-10, 10:-10]
    assert centre.mean() > 235


# --- find_document_corners --------------------------------------------------

def test_find_document_corners_locates_the_page(synthetic_document):
    image, true_corners = synthetic_document

    found = find_document_corners(image)

    assert found is not None
    assert found.shape == (4, 1, 2)
    found_ordered = order_points(found.reshape(4, 2))
    true_ordered = order_points(true_corners)
    distances = np.linalg.norm(found_ordered - true_ordered, axis=1)
    # Detection runs at 20% size, so one pixel there is 5 pixels in the
    # original. Allow roughly 6 small-image pixels of error after scaling up.
    assert distances.max() < 30


def test_find_document_corners_returns_none_when_nothing_is_bright():
    dark = np.full((400, 500, 3), 20, dtype=np.uint8)
    assert find_document_corners(dark) is None


def test_find_document_corners_returns_none_for_non_quadrilateral():
    image = np.full((800, 1000, 3), 30, dtype=np.uint8)
    triangle = np.array([[500, 100], [900, 700], [100, 700]], dtype=np.int32)
    cv2.fillConvexPoly(image, triangle, (240, 240, 240))

    assert find_document_corners(image) is None


# --- scan_document ----------------------------------------------------------

def test_scan_document_returns_none_pair_when_no_document():
    dark = np.full((400, 500, 3), 20, dtype=np.uint8)
    assert scan_document(dark) == (None, None)


def test_scan_document_returns_scan_and_corners(synthetic_document):
    image, _ = synthetic_document

    scanned, corners = scan_document(image)

    assert scanned is not None
    assert corners.shape == (4, 1, 2)
    assert scanned.ndim == 3 and scanned.shape[2] == 3
    # The scan should be smaller than the full photo (page only, no background)
    assert scanned.shape[0] <= image.shape[0]
    assert scanned.shape[1] <= image.shape[1]

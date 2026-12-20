import cv2
import numpy as np
import pytest


@pytest.fixture
def synthetic_document():
    """A bright 'page' on a dark background, plus its true corner positions.

    The page is a slightly skewed quadrilateral so the perspective
    correction has something real to fix.
    """
    image = np.full((800, 1000, 3), 30, dtype=np.uint8)  # dark background
    corners = np.array(
        [[220, 140], [780, 170], [820, 640], [200, 620]], dtype=np.int32
    )
    cv2.fillConvexPoly(image, corners, (240, 240, 240))  # bright page
    return image, corners.astype("float32")

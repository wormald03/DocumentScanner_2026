import cv2
import numpy as np

def enhance_scan(image):
    """
    Applies post-processing to make the scan look clean and readable
    Converts to greyscale, sharpens, and applies adaptive thresholding
    """
    # Convert to greyscale
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Sharpen using an unsharp mask
    # subtracts a blurred version from the original,
    # which emphasises edges and fine detail
    blurred = cv2.GaussianBlur(grey, (0, 0), 3)
    sharpened = cv2.addWeighted(grey, 1.5, blurred, -0.5, 0)

    # Adaptive thresholding
    # Unlike global thresholding, adapts to local lighting variation
    # so the output looks clean even with uneven illumination
    # block size (neighbourhood area)
    # constant subtracted from the mean
    thresholded = cv2.adaptiveThreshold(
        sharpened, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11, 10
    )

    return thresholded


def draw_corners(image, corners):
    # Just for my own reference, so I can see what's working
    # useful ui as well so  might leave in final version
    image_copy = image.copy()

    # Convert to int32 — cv2.polylines requires integer coordinates
    pts = corners.reshape(4, 2).astype(np.int32)

    # Draw lines connecting all 4 corners
    cv2.polylines(
        image_copy,
        [pts],  # use pts not corners here
        isClosed=True,
        color=(0, 255, 0),
        thickness=3
    )

    # Draw a circle at each corner point
    for point in pts:
        cv2.circle(
            image_copy,
            tuple(point),  # already int32, no need for .astype(int)
            radius=8,
            color=(0, 0, 255),
            thickness=-1
        )

    return image_copy
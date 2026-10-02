import cv2
import numpy as np

def order_points(pts):
    """
    Takes 4 corner points in any order and returns them
    [top-left, top-right, bottom-right, bottom-left]
    the perspective transforms
    needs points in a specific order or the output rotates
    """
    rect = np.zeros((4, 2), dtype="float32")

    # Top-left has smallest sum (x+y), bottom-right has largest
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    # Top-right has smallest difference (x-y), bottom-left has largest
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]

    return rect


def find_document_corners(image):
    """
    Uses brightness thresholding rather than edge detection to find
    the document. Much more reliable when the background is textured
    or patterned — works by isolating the bright white page region.
    """
    h, w = image.shape[:2]

    # shrink the image to 20% size
    # This removes fine noise and speeds up processing significantly
    # Corner coordinates are scaled back up afterward
    scale = 0.2
    small = cv2.resize(image, (int(w * scale), int(h * scale)))

    # convert to greyscale
    grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    # threshold to isolate bright white regions
    # Pixels above 180 brightness become white, everything else black
    # This immediately separates the white notebook from the dark sofa
    _, thresh = cv2.threshold(grey, 180, 255, cv2.THRESH_BINARY)

    # morphological close
    # Fills any small dark gaps inside the white region
    # (caused by handwriting, ruled lines, or shadows)
    kernel = np.ones((20, 20), np.uint8)
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=3)

    # find contours on the thresholded image
    contours, _ = cv2.findContours(
        closed, cv2.RETR_EXTERNAL, cv2.RETR_LIST
    )

    if not contours:
        return None

    # take the largest contour — that's the document
    doc_contour = sorted(contours, key=cv2.contourArea, reverse=True)[0]
    perimeter = cv2.arcLength(doc_contour, True)

    # approximate to 4 points
    # 0.03 epsilon is more tolerant than 0.02 — handles curved or
    # slightly irregular document edges better
    approx = cv2.approxPolyDP(doc_contour, 0.03 * perimeter, True)

    if len(approx) != 4:
        return None

    # scale corners back up to full resolution coordinates
    corners = (approx.reshape(4, 2) / scale).astype("float32")
    # Reshape back to match expected format (4, 1, 2)
    return corners.reshape(4, 1, 2)


def warp_perspective(image, corners):
    """
    Takes the original image and the 4 detected corners,
    applies a perspective transform to produce a flat top-down view.
    """
    # Reshape corners from (4, 1, 2) to (4, 2) and order them
    pts = corners.reshape(4, 2).astype("float32")
    rect = order_points(pts)

    (tl, tr, br, bl) = rect

    # Calculate the width of the output image
    # Use the maximum of the top edge width and bottom edge width
    width_top = np.linalg.norm(tr - tl)      # distance top-left to top-right
    width_bottom = np.linalg.norm(br - bl)   # distance bottom-left to bottom-right
    max_width = max(int(width_top), int(width_bottom))

    # Calculate the height of the output image
    height_left = np.linalg.norm(bl - tl)    # distance top-left to bottom-left
    height_right = np.linalg.norm(br - tr)   # distance top-right to bottom-right
    max_height = max(int(height_left), int(height_right))

    # Define the destination points — a perfect rectangle
    dst = np.array([
        [0, 0],                          # top-left
        [max_width - 1, 0],              # top-right
        [max_width - 1, max_height - 1], # bottom-right
        [0, max_height - 1]              # bottom-left
    ], dtype="float32")

    # Compute the perspective transform matrix
    # This is the mathematical operation that maps src points to dst points
    M = cv2.getPerspectiveTransform(rect, dst)

    # Apply the transform to the image
    warped = cv2.warpPerspective(image, M, (max_width, max_height))

    return warped


def scan_document(image):
    """
    Main function — takes a raw image, returns the scanned result.
    Returns (scanned_image, corners) or (None, None) if no document found.
    """
    corners = find_document_corners(image)

    if corners is None:
        return None, None

    scanned = warp_perspective(image, corners)
    return scanned, corners
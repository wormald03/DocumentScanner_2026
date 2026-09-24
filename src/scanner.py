import cv2
import numpy as np

def order_points(pts):
    """
    Takes 4 corner points in any order and returns them
    as [top-left, top-right, bottom-right, bottom-left]
    Important for keeping it the right way round
    DONT CHANGE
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
    Takes image and finds the four corners of the document
    Returns the 4 corner points if found, None if no document detected
    """
    # convert to greyscale - changes to one channel intensity rather than rgb
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Gaussian blur
    # Kernel size is how many pixels are averaged, SigmaX is blur weight
    # dont need sigma as blur does not need to be heavy, increase ksize if images catching other sharps
    blurred = cv2.GaussianBlur(grey, (11, 11), 0)

    # Canny edge detection
    # 75 - edges weaker than this are ignored
    # 200 - edges stronger than this are always kept
    # Edges between the two thresholds are kept only if connected to a strong edge
    edges = cv2.Canny(blurred, 75, 200)

    # find contours,
    # Contours are curves joining continuous points of same intensity
    # RETR_LIST retrieves all contours
    # CHAIN_APPROX_SIMPLE compresses horizontal/vertical segments
    contours, _ = cv2.findContours(
        edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )

    # sort contours by area, keep the 5 largest
    # The document should be the largest rectangular contour
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]

    doc_corners = None

    # find the contour that approximates to 4 points (a quadrilateral)
    for contour in contours:
        # Calculate the perimeter of the contour
        perimeter = cv2.arcLength(contour, True)

        # Approximate the contour to a simpler polygon
        # 0.02 * perimeter = how much the approximation can deviate
        # True means the curve is closed
        approximation = cv2.approxPolyDP(contour, 0.02 * perimeter, True)

        # If the approximated contour has 4 points — it's likely our document
        if len(approximation) == 4:
            doc_corners = approximation
            break

    return doc_corners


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
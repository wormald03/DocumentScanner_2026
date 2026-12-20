# Document Scanner

![CI](https://github.com/wormald03/DocumentScanner_2026/actions/workflows/ci.yml/badge.svg)

A computer vision project that turns a photo of a document into a clean, flat scan, built in Python with OpenCV and an interactive Streamlit web app.

**[Try the live demo here](https://documentscanner2026-e2ojundj5fb8m5twdqvx3f.streamlit.app/)**

---

## Project Overview

This project replicates the document scanning feature found on phones. Given a photo of a page taken at an angle, it detects the document, corrects the perspective to a flat top-down view, and optionally cleans the result into a crisp black-and-white scan.

The project is structured with clean separation of concerns: document detection and perspective correction live in one module, image enhancement in another, so either stage can be changed independently.

---

## Features

- Automatic document detection with no manual corner selection
- Perspective correction that produces a flat, top-down view
- Optional enhancement: sharpening plus adaptive thresholding for clean black-and-white output
- Corner overlay to see exactly what the detector found
- Interactive Streamlit web app with one-click PNG download
- Clear error message when no document is detected
- Command-line script for scanning a single image
- Automated test suite (pytest) run on every push with GitHub Actions

---

## How It Works

### 1. Finding the document (`find_document_corners`)

1. Downscale the image to 20% to remove fine noise and speed up processing
2. Convert to greyscale
3. Threshold at brightness 180 to isolate the bright page from the background
4. Apply a morphological close to fill gaps caused by handwriting, ruled lines or shadows
5. Find external contours and take the largest one as the document
6. Approximate it to a polygon and require exactly 4 points
7. Scale the corners back up to full-resolution coordinates

### 2. Flattening (`warp_perspective`)

1. Order the corners as top-left, top-right, bottom-right, bottom-left using coordinate sums and differences. Wrong ordering flips or rotates the output.
2. Compute the output size from the longest edges
3. Build the perspective matrix with `getPerspectiveTransform` and apply it with `warpPerspective`

### 3. Cleaning up (`enhance_scan`)

1. Convert to greyscale
2. Sharpen with an unsharp mask
3. Apply Gaussian adaptive thresholding so the output stays clean under uneven lighting

---

## Design Decision: Thresholding Instead of Edge Detection

My first version used the standard approach: Gaussian blur, Canny edge detection (thresholds 75 and 200), then the largest contour that approximates to four points. It failed on my test photos for two reasons:

- A **striped background** produced strong edges that competed with the page outline
- **Dark spots** elsewhere in the photo were picked up as edges and contours

Retuning the thresholds and approximation values did not fix it, so I changed approach rather than keep tweaking. The final version isolates the bright page directly with a brightness threshold and a morphological close, which doesn't depend on edge quality. It handled the striped background, stray dark regions and awkward camera angles that broke the first version.

The trade-off is that it assumes a light page on a darker surface (see Limitations). My step-by-step development notes, including the failed attempt, are in `Notes.ipynb`.

---

## Project Structure

```
DocumentScanner_2026/
│
├── .github/
│   └── workflows/
│       └── ci.yml               # GitHub Actions: runs the tests on every push
├── outputs/
│   └── scans/                   # Saved scan results (not tracked on Git)
├── src/
│   ├── scanner.py               # Corner detection, point ordering, perspective warp
│   └── enhance.py               # Image enhancement and corner overlay drawing
├── tests/
│   ├── conftest.py              # Shared fixture: a synthetic skewed page
│   ├── test_scanner.py          # Tests for detection, ordering and warping
│   └── test_enhance.py          # Tests for enhancement and corner drawing
├── app.py                       # Streamlit web application
├── main.py                      # CLI entry point
├── Notes.ipynb                  # Development notes and design reasoning
├── pytest.ini                   # pytest configuration
├── requirements.txt             # Runtime dependencies
├── requirements-dev.txt         # Runtime dependencies plus pytest
├── .gitignore
└── README.md
```

---

## Setup Instructions

### 1. Clone the repository
```bash
git clone https://github.com/wormald03/DocumentScanner_2026.git
cd DocumentScanner_2026
```

### 2. Create and activate a virtual environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
python -m pip install -r requirements.txt
```

### 4a. Run the CLI pipeline
Create a `data/` folder (it is not tracked on Git), place a photo at `data/test_document.jpg`, then run:
```bash
python main.py
```
The result is saved to `outputs/scans/result.png`.

### 4b. Run the Streamlit app
```bash
streamlit run app.py
```

---

## Streamlit App

The web app lets anyone use the scanner without touching any code:

- **Upload** a JPG or PNG photo of a document
- **Toggle** the detected-corner overlay and the black-and-white enhancement from the sidebar
- **View** the original, detected corners and scanned output side by side
- **Download** the scan as a PNG

---

## Testing

The project has an automated test suite using [pytest](https://pytest.org). The tests generate their own synthetic images (a bright skewed page on a dark background), so no photos or datasets are needed.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -v
```

| Area | What the tests check |
|---|---|
| `order_points` | All 24 orderings of the four corners produce the same result |
| `warp_perspective` | Output size matches the page edges, and a skewed page comes out flat |
| `find_document_corners` | Finds the page corners within a small tolerance, and returns `None` for a blank image or a non-four-sided shape |
| `scan_document` | Returns `(None, None)` when no page is found, and a scan plus corners when one is |
| `enhance_scan` | Output is pure black and white, and an evenly lit page comes out white |
| `draw_corners` | Leaves the input image untouched and marks every corner |

**Continuous integration:** `.github/workflows/ci.yml` runs the full test suite on Python 3.10 and 3.12 for every push and pull request.

---

## Pipeline Parameters

| Stage | Setting | Purpose |
|---|---|---|
| Detection | Downscale to 20% | Removes fine noise and speeds up processing |
| Detection | Brightness threshold 180 | Separates the bright page from the background |
| Detection | Morphological close, 20x20 kernel, 3 iterations | Fills gaps from handwriting, ruled lines and shadows |
| Detection | `approxPolyDP` epsilon 3% of perimeter | Tolerates slightly curved or irregular page edges |
| Enhancement | Unsharp mask, Gaussian sigma 3, weights 1.5 / -0.5 | Emphasises edges and fine detail |
| Enhancement | Gaussian adaptive threshold, block size 11, C = 10 | Handles uneven lighting across the page |

---

## Limitations

- Assumes a light page on a darker background. The fixed brightness threshold can fail on white-on-white scenes, very dark photos or strong glare.
- Needs the whole page visible with four clear corners. Heavily curved or folded pages may not approximate to 4 points.
- Detects only the single largest bright region.
- Detection runs at 20% resolution, so corner positions can be off by roughly 20 pixels in the full-size image.
- Tested on a small set of my own photos, not a formal benchmark. The automated tests use synthetic images, so they check the logic rather than real-world accuracy.

---

## Future Improvements

- [x] Unit tests for corner ordering, warp output size and enhancement
- [x] GitHub Actions workflow to run the tests
- [ ] Adaptive or Otsu thresholding instead of a fixed value
- [ ] Refine corner positions at full resolution
- [ ] Fall back to edge-based detection when thresholding finds no document
- [ ] Manual corner adjustment in the web app
- [ ] Optional OCR on the scanned output

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.10+ | Core language |
| OpenCV | Detection, perspective transform and enhancement |
| NumPy | Array and geometry operations |
| Pillow | Image loading and PNG export |
| Streamlit | Interactive web application |
| pytest | Automated testing |
| GitHub Actions | Continuous integration |

---

## Author

**Ewan**
[GitHub](https://github.com/wormald03) · [LinkedIn](https://linkedin.com/in/ewan-wormald)

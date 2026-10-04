import cv2
import os
from src.scanner import scan_document
from src.enhance import enhance_scan

image = cv2.imread("data/test_document.jpg")

scanned, corners = scan_document(image)

if scanned is None:
    print("No document detected.")
else:
    enhanced = enhance_scan(scanned)
    os.makedirs("outputs/scans", exist_ok=True)
    cv2.imwrite("outputs/scans/result.png", enhanced)
    print("Scan saved to outputs/scans/result.png")
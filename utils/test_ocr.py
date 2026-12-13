"""
OCR Diagnostic Script for MedScan AI
Run: python test_ocr.py
Place a medical report image at data/raw_reports/sample.jpg first
"""

import os
import cv2
import numpy as np
from PIL import Image
import pytesseract
import easyocr
import time

IMAGE_PATH = os.path.join("data", "raw_reports", "D:\Med_scan\sample.jpg")

# ── Preprocessing functions ───────────────────────

def preprocess_image(img_array: np.ndarray) -> np.ndarray:
    """Full preprocessing pipeline for medical report images."""

    # 1. Convert to grayscale
    if len(img_array.shape) == 3:
        gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
    else:
        gray = img_array

    # 2. Resize if image is too small (OCR needs at least 300 DPI equivalent)
    h, w = gray.shape
    if w < 1000:
        scale = 1000 / w
        gray = cv2.resize(gray, None, fx=scale, fy=scale,
                          interpolation=cv2.INTER_CUBIC)
        print(f"  Resized from {w}x{h} to {gray.shape[1]}x{gray.shape[0]}")

    # 3. Deskew — straighten tilted scans
    coords = np.column_stack(np.where(gray < 200))
    if len(coords) > 100:
        angle = cv2.minAreaRect(coords.astype(np.float32))[-1]
        if angle < -45:
            angle = 90 + angle
        if abs(angle) > 0.5:  # only deskew if tilt is meaningful
            (h, w) = gray.shape
            center = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            gray = cv2.warpAffine(gray, M, (w, h),
                                  flags=cv2.INTER_CUBIC,
                                  borderMode=cv2.BORDER_REPLICATE)
            print(f"  Deskewed by {angle:.2f} degrees")

    # 4. Denoise
    gray = cv2.fastNlMeansDenoising(gray, h=10)

    # 5. Adaptive thresholding — handles uneven lighting in scanned docs
    binary = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=31,
        C=10
    )

    # 6. Morphological cleanup — removes tiny noise dots
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 1))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    return binary


# ── Diagnostic tests ─────────────────────────────

def test_raw_easyocr(img_array):
    print("\n[TEST 1] EasyOCR — raw image (no preprocessing)")
    reader = easyocr.Reader(["en"], gpu=False)
    t0 = time.time()
    results = reader.readtext(img_array, detail=0, paragraph=True)
    text = " ".join(results).strip()
    print(f"  Time: {time.time()-t0:.1f}s")
    print(f"  Characters extracted: {len(text)}")
    print(f"  Preview: {text[:300]}")
    return text


def test_preprocessed_easyocr(img_array):
    print("\n[TEST 2] EasyOCR — WITH preprocessing")
    processed = preprocess_image(img_array)
    reader = easyocr.Reader(["en"], gpu=False)
    t0 = time.time()
    results = reader.readtext(processed, detail=0, paragraph=True)
    text = " ".join(results).strip()
    print(f"  Time: {time.time()-t0:.1f}s")
    print(f"  Characters extracted: {len(text)}")
    print(f"  Preview: {text[:300]}")
    return text


def test_tesseract(img_array):
    print("\n[TEST 3] Tesseract — WITH preprocessing")
    processed = preprocess_image(img_array)
    pil_img = Image.fromarray(processed)
    t0 = time.time()
    # PSM 6 = assume uniform block of text (best for reports)
    custom_config = r'--oem 3 --psm 6'
    text = pytesseract.image_to_string(pil_img, config=custom_config).strip()
    print(f"  Time: {time.time()-t0:.1f}s")
    print(f"  Characters extracted: {len(text)}")
    print(f"  Preview: {text[:300]}")
    return text


def test_combined(img_array):
    """Run EasyOCR + Tesseract and merge results — best for medical docs."""
    print("\n[TEST 4] Combined EasyOCR + Tesseract merge")
    processed = preprocess_image(img_array)

    # EasyOCR on processed
    reader = easyocr.Reader(["en"], gpu=False)
    easy_results = reader.readtext(processed, detail=1, paragraph=False)

    # Tesseract on processed
    pil_img = Image.fromarray(processed)
    tess_text = pytesseract.image_to_string(
        pil_img, config=r'--oem 3 --psm 6'
    ).strip()

    # Use EasyOCR results with confidence > 0.5
    easy_text = " ".join([
        res[1] for res in easy_results
        if res[2] > 0.5
    ])

    # Merge: prefer EasyOCR but fallback to Tesseract for missed sections
    if len(easy_text) >= len(tess_text):
        final = easy_text
        print(f"  Using: EasyOCR (more text extracted)")
    else:
        final = tess_text
        print(f"  Using: Tesseract (more text extracted)")

    print(f"  Characters extracted: {len(final)}")
    print(f"  Preview: {final[:300]}")
    return final


def save_preprocessed_image(img_array):
    """Save the preprocessed image so you can visually inspect it."""
    processed = preprocess_image(img_array)
    out_path = os.path.join("data", "raw_reports", "debug_preprocessed.jpg")
    cv2.imwrite(out_path, processed)
    print(f"\n[DEBUG] Preprocessed image saved to: {out_path}")
    print("  Open this file to see what OCR actually reads")


# ── Main ─────────────────────────────────────────

if __name__ == "__main__":
    if not os.path.exists(IMAGE_PATH):
        print(f"ERROR: No image found at {IMAGE_PATH}")
        print("Place a medical report image there first.")
        exit()

    print("=" * 55)
    print("MedScan AI — OCR Diagnostic Test")
    print("=" * 55)

    img = cv2.imread(IMAGE_PATH)
    img_array = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img_array.shape[:2]
    print(f"\nImage loaded: {w}x{h} pixels")

    # Save preprocessed for visual inspection
    save_preprocessed_image(img_array)

    # Run all 4 tests
    r1 = test_raw_easyocr(img_array)
    r2 = test_preprocessed_easyocr(img_array)
    r3 = test_tesseract(img_array)
    r4 = test_combined(img_array)

    # Summary
    print("\n" + "=" * 55)
    print("SUMMARY — Characters extracted per method:")
    print(f"  Test 1 — Raw EasyOCR:          {len(r1)}")
    print(f"  Test 2 — Preprocessed EasyOCR: {len(r2)}")
    print(f"  Test 3 — Preprocessed Tesseract:{len(r3)}")
    print(f"  Test 4 — Combined (best):       {len(r4)}")
    print("\nBest method: whichever has the highest character count")
    print("Also open debug_preprocessed.jpg to visually check quality")
    print("=" * 55)
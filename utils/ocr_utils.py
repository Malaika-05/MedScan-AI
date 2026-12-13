from PIL import Image
import pytesseract
import easyocr
import numpy as np
import cv2
import os

# Windows Tesseract path — required on Windows
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

_reader = None


def _get_reader():
    global _reader
    if _reader is None:
        print("Loading EasyOCR...")
        _reader = easyocr.Reader(["en"], gpu=False)
    return _reader


def _to_array(image) -> np.ndarray:
    """Convert PIL Image or numpy array to RGB numpy array."""
    if isinstance(image, Image.Image):
        return np.array(image.convert("RGB"))
    return image


def _assess_quality(img_array: np.ndarray) -> str:
    """
    Check image quality to decide preprocessing level.
    Returns: 'high', 'medium', or 'low'
    """
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape

    # Sharpness via Laplacian variance
    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()

    # Brightness
    brightness = gray.mean()

    if w >= 1000 and sharpness > 100 and 60 < brightness < 220:
        return "high"
    elif w >= 600 and sharpness > 30:
        return "medium"
    else:
        return "low"


def _preprocess_light(img_array: np.ndarray) -> np.ndarray:
    """
    Light preprocessing for already high-quality images.
    Just grayscale + mild contrast boost — don't destroy what's already good.
    """
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)

    # CLAHE — improves contrast without over-processing
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    return enhanced


def _preprocess_heavy(img_array: np.ndarray) -> np.ndarray:
    """
    Full preprocessing for low-quality, dark, or skewed images.
    Phone photos, bad scans, low light conditions.
    """
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)

    # Upscale if too small
    h, w = gray.shape
    if w < 1000:
        scale = 1000 / w
        gray = cv2.resize(gray, None, fx=scale, fy=scale,
                          interpolation=cv2.INTER_CUBIC)

    # Deskew
    coords = np.column_stack(np.where(gray < 200))
    if len(coords) > 100:
        angle = cv2.minAreaRect(coords.astype(np.float32))[-1]
        if angle < -45:
            angle = 90 + angle
        if abs(angle) > 0.5:
            (h2, w2) = gray.shape
            M = cv2.getRotationMatrix2D((w2 // 2, h2 // 2), angle, 1.0)
            gray = cv2.warpAffine(gray, M, (w2, h2),
                                  flags=cv2.INTER_CUBIC,
                                  borderMode=cv2.BORDER_REPLICATE)

    # Denoise
    gray = cv2.fastNlMeansDenoising(gray, h=10)

    # Adaptive threshold
    binary = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=31,
        C=10
    )

    return binary


def extract_text_easyocr(image) -> str:
    """
    Smart EasyOCR extraction — auto-selects preprocessing level.
    Best for medical reports, handles both good and poor quality images.
    """
    img_array = _to_array(image)
    quality   = _assess_quality(img_array)
    reader    = _get_reader()

    if quality == "high":
        # Your images are high quality — use raw with light enhancement
        processed = _preprocess_light(img_array)
    else:
        # Low quality phone photos, dark scans etc
        processed = _preprocess_heavy(img_array)

    # Try with confidence filter first
    results = reader.readtext(processed, detail=1, paragraph=False)
    high_conf_text = " ".join([r[1] for r in results if r[2] > 0.4])

    # If confidence filter removes too much, use raw results
    raw_text = " ".join([r[1] for r in results])

    final = high_conf_text if len(high_conf_text) > len(raw_text) * 0.7 else raw_text
    return final.strip()


def extract_text_tesseract(image) -> str:
    """
    Tesseract extraction with smart preprocessing.
    Requires Tesseract binary installed on Windows.
    """
    img_array = _to_array(image)
    quality   = _assess_quality(img_array)

    if quality == "high":
        processed = _preprocess_light(img_array)
    else:
        processed = _preprocess_heavy(img_array)

    pil_img = Image.fromarray(processed)
    # PSM 6 = uniform block of text — best for structured reports
    config  = r'--oem 3 --psm 6'
    text    = pytesseract.image_to_string(pil_img, config=config)
    return text.strip()


def extract_text_best(image) -> str:
    """
    Runs EasyOCR first. If Tesseract is available, runs both
    and returns whichever extracted more text.
    Falls back gracefully if Tesseract not installed.
    """
    img_array  = _to_array(image)
    easy_text  = extract_text_easyocr(img_array)

    try:
        tess_text = extract_text_tesseract(img_array)
        final = easy_text if len(easy_text) >= len(tess_text) else tess_text
        return final
    except Exception:
        # Tesseract not installed — EasyOCR only, still works fine
        return easy_text


def extract_text_from_path(image_path: str, method: str = "best") -> str:
    """
    Extract text from image file.
    method: 'best' (default) | 'easyocr' | 'tesseract'
    """
    img = Image.open(image_path).convert("RGB")
    if method == "tesseract":
        return extract_text_tesseract(img)
    elif method == "easyocr":
        return extract_text_easyocr(img)
    else:
        return extract_text_best(img)


if __name__ == "__main__":
    test_image = r"D:\Med_scan\data\raw_reports\sample.jpg"
    if not os.path.exists(test_image):
        print("Place image at data/raw_reports/sample.jpg")
    else:
        print("Quality assessment + OCR test...")
        img = Image.open(test_image)
        arr = np.array(img)
        quality = _assess_quality(arr)
        print(f"Image quality detected: {quality}")
        text = extract_text_best(img)
        print(f"Characters extracted: {len(text)}")
        print(f"Text preview:\n{text[:500]}")
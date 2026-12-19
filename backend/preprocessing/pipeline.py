from __future__ import annotations

import base64
import io
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError


SUPPORTED_FORMATS = {"JPEG", "JPG", "PNG", "WEBP"}


class InvalidImageError(ValueError):
    """Raised when uploaded bytes cannot be safely decoded as a supported image."""


@dataclass
class ImageQualityMetrics:
    width: int
    height: int
    mean_brightness: float
    contrast_std: float
    laplacian_sharpness: float
    is_dark: bool
    is_bright: bool
    is_low_contrast: bool
    is_blurry: bool
    exif_transposed: bool
    adaptive_decisions: List[str] = field(default_factory=list)


@dataclass
class PreprocessedImages:
    original_bgr: np.ndarray
    working_bgr: np.ndarray
    scale_factor: float
    grayscale: np.ndarray
    noise_reduced: np.ndarray
    clahe_enhanced: np.ndarray
    otsu_threshold: np.ndarray
    adaptive_threshold: np.ndarray
    edges_canny: np.ndarray
    morphological_closed: np.ndarray
    contours: List[np.ndarray]
    quality: ImageQualityMetrics


def encode_image_base64(image: np.ndarray, ext: str = ".jpg", quality: int = 88) -> str:
    """Encode an OpenCV BGR or grayscale numpy array to a data-URI base64 string."""
    if image is None or image.size == 0:
        return ""
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext.lower() in (".jpg", ".jpeg") else []
    ok, buffer = cv2.imencode(ext, image, params)
    if not ok:
        return ""
    mime = "image/png" if ext.lower() == ".png" else "image/jpeg"
    b64 = base64.b64encode(buffer.tobytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def load_image_from_bytes(image_bytes: bytes, max_dimension: int = 4096) -> Tuple[np.ndarray, bool, str]:
    """
    Safely decode raw image bytes using Pillow, apply EXIF orientation correction,
    and return (BGR numpy array, exif_transposed, original_format).
    """
    if not image_bytes:
        raise InvalidImageError("Empty image payload.")

    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            fmt = (img.format or "").upper()
            if fmt and fmt not in SUPPORTED_FORMATS:
                raise InvalidImageError(f"Unsupported image format '{fmt}'. Supported: JPG, JPEG, PNG, WEBP.")

            exif = img.getexif()
            orientation = exif.get(274, 1) if exif else 1
            exif_transposed = orientation in (2, 3, 4, 5, 6, 7, 8)

            img_corrected = ImageOps.exif_transpose(img)
            if img_corrected.mode != "RGB":
                img_corrected = img_corrected.convert("RGB")

            w, h = img_corrected.size
            if w < 16 or h < 16:
                raise InvalidImageError(f"Image dimensions ({w}x{h}) are too small for plate detection.")
            if max(w, h) > max_dimension:
                ratio = max_dimension / float(max(w, h))
                img_corrected = img_corrected.resize(
                    (max(16, int(round(w * ratio))), max(16, int(round(h * ratio)))),
                    Image.Resampling.LANCZOS,
                )

            rgb = np.array(img_corrected, dtype=np.uint8)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            return bgr, exif_transposed, fmt or "UNKNOWN"
    except InvalidImageError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImageError(f"Unable to decode uploaded image: {exc}") from exc


def resize_aspect_ratio(image: np.ndarray, max_dim: int = 1280) -> Tuple[np.ndarray, float]:
    """Resize an image preserving aspect ratio so max(h, w) <= max_dim. Returns (resized, scale)."""
    h, w = image.shape[:2]
    largest = max(h, w)
    if largest <= max_dim:
        return image.copy(), 1.0
    scale = max_dim / float(largest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, scale


def assess_image_quality(gray: np.ndarray, exif_transposed: bool = False) -> ImageQualityMetrics:
    h, w = gray.shape[:2]
    mean_brightness = float(np.mean(gray))
    contrast_std = float(np.std(gray))
    laplacian_sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    is_dark = mean_brightness < 85.0
    is_bright = mean_brightness > 195.0
    is_low_contrast = contrast_std < 42.0
    is_blurry = laplacian_sharpness < 75.0

    decisions: List[str] = []
    if exif_transposed:
        decisions.append("Applied EXIF orientation correction to upright mobile capture.")
    if is_dark or is_low_contrast:
        decisions.append(
            f"Detected {'low-light' if is_dark else 'low-contrast'} scene (mean={mean_brightness:.1f}, std={contrast_std:.1f}); enabled adaptive CLAHE contrast normalization."
        )
    else:
        decisions.append(
            f"Balanced scene exposure (mean={mean_brightness:.1f}, std={contrast_std:.1f}); retained gentle bilateral edge-preserving filter."
        )
    if is_blurry:
        decisions.append(
            f"Detected mild blur (Laplacian variance={laplacian_sharpness:.1f}); minimized heavy smoothing to preserve thin character strokes."
        )
    else:
        decisions.append(
            f"Sharp image focus (Laplacian variance={laplacian_sharpness:.1f}); applied edge-preserving bilateral denoising."
        )

    return ImageQualityMetrics(
        width=w,
        height=h,
        mean_brightness=round(mean_brightness, 2),
        contrast_std=round(contrast_std, 2),
        laplacian_sharpness=round(laplacian_sharpness, 2),
        is_dark=is_dark,
        is_bright=is_bright,
        is_low_contrast=is_low_contrast,
        is_blurry=is_blurry,
        exif_transposed=exif_transposed,
        adaptive_decisions=decisions,
    )


def auto_canny(gray: np.ndarray, sigma: float = 0.33) -> np.ndarray:
    """Compute Canny edges with automatic thresholds derived from median intensity."""
    median = float(np.median(gray))
    lower = int(max(15, (1.0 - sigma) * median))
    upper = int(min(255, max(lower + 40, (1.0 + sigma) * median)))
    return cv2.Canny(gray, lower, upper)


def preprocess_vehicle_image(
    image_bgr: np.ndarray,
    exif_transposed: bool = False,
    max_working_dim: int = 1280,
) -> PreprocessedImages:
    """
    Run adaptive OpenCV preprocessing pipeline on a vehicle image while preserving
    original full-resolution pixels for high-precision plate cropping.
    """
    working_bgr, scale_factor = resize_aspect_ratio(image_bgr, max_dim=max_working_dim)
    gray = cv2.cvtColor(working_bgr, cv2.COLOR_BGR2GRAY)
    quality = assess_image_quality(gray, exif_transposed=exif_transposed)

    # Adaptive noise reduction: lighter Gaussian when already blurry, Bilateral when crisp
    if quality.is_blurry:
        noise_reduced = cv2.GaussianBlur(gray, (3, 3), 0)
    else:
        noise_reduced = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)

    # Conditional CLAHE boost for dark or low-contrast scenes (and still compute CLAHE preview)
    clip = 3.0 if (quality.is_dark or quality.is_low_contrast) else 2.0
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
    clahe_enhanced = clahe.apply(noise_reduced)

    base_for_thresh = clahe_enhanced if (quality.is_dark or quality.is_low_contrast) else noise_reduced

    _, otsu_thresh = cv2.threshold(
        base_for_thresh, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    adaptive_thresh = cv2.adaptiveThreshold(
        base_for_thresh,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=21,
        C=7,
    )

    edges = auto_canny(base_for_thresh)

    # Morphological open + close to suppress speckles and bridge character/plate gaps
    open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 3))
    opened = cv2.morphologyEx(edges, cv2.MORPH_OPEN, open_kernel, iterations=1)
    morph_closed = cv2.morphologyEx(opened if np.count_nonzero(opened) > 200 else edges, cv2.MORPH_CLOSE, close_kernel)

    contours, _ = cv2.findContours(morph_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    return PreprocessedImages(
        original_bgr=image_bgr,
        working_bgr=working_bgr,
        scale_factor=scale_factor,
        grayscale=gray,
        noise_reduced=noise_reduced,
        clahe_enhanced=clahe_enhanced,
        otsu_threshold=otsu_thresh,
        adaptive_threshold=adaptive_thresh,
        edges_canny=edges,
        morphological_closed=morph_closed,
        contours=list(contours),
        quality=quality,
    )


def generate_plate_ocr_variants(plate_bgr: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Generate focused preprocessing variants of a cropped license plate image
    for comparative OCR evaluation and workspace inspection.
    """
    if plate_bgr is None or plate_bgr.size == 0:
        return {}

    h, w = plate_bgr.shape[:2]
    # Upscale small plate crops so Tesseract has >= 90px character height
    target_h = 120
    scale = max(1.5, target_h / max(1, h))
    if scale > 4.0:
        scale = 4.0
    upscaled = cv2.resize(
        plate_bgr,
        (max(20, int(round(w * scale))), max(20, int(round(h * scale)))),
        interpolation=cv2.INTER_CUBIC,
    )

    # Trim outer 3% border only if crop is large enough, avoiding cutting off characters
    uh, uw = upscaled.shape[:2]
    pad_y = int(uh * 0.03) if uh > 80 else 0
    pad_x = int(uw * 0.02) if uw > 160 else 0
    trimmed = upscaled[pad_y : uh - pad_y, pad_x : uw - pad_x] if (pad_y or pad_x) else upscaled

    gray = cv2.cvtColor(trimmed, cv2.COLOR_BGR2GRAY)
    denoised = cv2.bilateralFilter(gray, d=7, sigmaColor=55, sigmaSpace=55)

    # Mild unsharp mask to crisp up character boundaries
    gaussian = cv2.GaussianBlur(denoised, (0, 0), sigmaX=1.5)
    sharpened = cv2.addWeighted(denoised, 1.5, gaussian, -0.5, 0)

    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(6, 6)).apply(sharpened)

    # 1. Otsu binary — normalize polarity using central plate core (background occupies majority >52%)
    _, otsu = cv2.threshold(clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ch1, ch2 = int(otsu.shape[0] * 0.15), int(otsu.shape[0] * 0.85)
    cw1, cw2 = int(otsu.shape[1] * 0.15), int(otsu.shape[1] * 0.85)
    core_otsu = otsu[ch1:ch2, cw1:cw2]
    otsu_norm = cv2.bitwise_not(otsu) if float(np.mean(core_otsu)) < 127.0 else otsu

    # 2. Adaptive Gaussian threshold
    adaptive = cv2.adaptiveThreshold(
        clahe,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=31,
        C=10,
    )
    core_adap = adaptive[ch1:ch2, cw1:cw2]
    adaptive_norm = cv2.bitwise_not(adaptive) if float(np.mean(core_adap)) < 127.0 else adaptive

    # 3. Raw grayscale polarity check (also invert grayscale if light-text-on-dark plate like EV green)
    gray_for_ocr = cv2.bitwise_not(gray) if float(np.mean(core_otsu)) < 127.0 else gray
    clahe_for_ocr = cv2.bitwise_not(clahe) if float(np.mean(core_otsu)) < 127.0 else clahe

    # 4. Morphological cleanup on Otsu (open noise + close broken strokes slightly)
    morph_clean = cv2.morphologyEx(
        otsu_norm,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)),
        iterations=1,
    )

    # Add quiet white margin (Tesseract performs significantly better with 14-18px white padding)
    def pad_white(img: np.ndarray) -> np.ndarray:
        return cv2.copyMakeBorder(img, 16, 16, 20, 20, cv2.BORDER_CONSTANT, value=255)

    return {
        "grayscale_upscaled": pad_white(gray_for_ocr),
        "clahe_sharpened": pad_white(clahe_for_ocr),
        "otsu_binary": pad_white(otsu_norm),
        "adaptive_binary": pad_white(adaptive_norm),
        "morph_cleaned": pad_white(morph_clean),
    }

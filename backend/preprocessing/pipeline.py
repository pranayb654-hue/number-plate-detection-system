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
    Generate the 7 required preprocessing variants of a cropped license plate image
    for comparative OCR evaluation and workspace inspection without clipping plate edges.
    Variants:
      1. original_grayscale
      2. clahe_enhanced
      3. bilateral_filtered
      4. otsu_threshold
      5. adaptive_threshold
      6. lightly_sharpened
      7. morphologically_cleaned
    """
    if plate_bgr is None or plate_bgr.size == 0:
        return {}

    h, w = plate_bgr.shape[:2]
    # Preserve aspect ratio cleanly while upscaling small plates so Tesseract glyph height >= 90px
    target_h = 132
    scale = max(1.4, target_h / max(1, h))
    if scale > 4.2:
        scale = 4.2
    upscaled = cv2.resize(
        plate_bgr,
        (max(24, int(round(w * scale))), max(20, int(round(h * scale)))),
        interpolation=cv2.INTER_CUBIC,
    )

    gray = cv2.cvtColor(upscaled, cv2.COLOR_BGR2GRAY)
    bilateral = cv2.bilateralFilter(gray, d=7, sigmaColor=50, sigmaSpace=50)

    # Light unsharp mask to crisp up character edges without inventing artificial strokes
    gaussian = cv2.GaussianBlur(bilateral, (0, 0), sigmaX=1.3)
    lightly_sharpened = cv2.addWeighted(bilateral, 1.38, gaussian, -0.38, 0)

    clahe_raw = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(6, 6)).apply(bilateral)

    # Normalize polarity using central core (plate background exceeds foreground glyph ink > 52%)
    _, otsu = cv2.threshold(clahe_raw, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ch1, ch2 = int(otsu.shape[0] * 0.15), int(otsu.shape[0] * 0.85)
    cw1, cw2 = int(otsu.shape[1] * 0.15), int(otsu.shape[1] * 0.85)
    core_otsu = otsu[ch1:ch2, cw1:cw2] if (ch2 > ch1 and cw2 > cw1) else otsu
    is_inverted = float(np.mean(core_otsu)) < 127.0

    otsu_norm = cv2.bitwise_not(otsu) if is_inverted else otsu

    adaptive = cv2.adaptiveThreshold(
        clahe_raw,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=31,
        C=9,
    )
    core_adap = adaptive[ch1:ch2, cw1:cw2] if (ch2 > ch1 and cw2 > cw1) else adaptive
    adaptive_norm = cv2.bitwise_not(adaptive) if float(np.mean(core_adap)) < 127.0 else adaptive

    gray_for_ocr = cv2.bitwise_not(gray) if is_inverted else gray
    bilateral_for_ocr = cv2.bitwise_not(bilateral) if is_inverted else bilateral
    clahe_for_ocr = cv2.bitwise_not(clahe_raw) if is_inverted else clahe_raw
    sharpened_for_ocr = cv2.bitwise_not(lightly_sharpened) if is_inverted else lightly_sharpened

    # Gentle 2x2 morphological close to heal thin broken digit strokes without melting loops
    morph_clean = cv2.morphologyEx(
        otsu_norm,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)),
        iterations=1,
    )

    # Quiet white padding improves Tesseract line segmentation near boundary characters
    def pad_white(img: np.ndarray) -> np.ndarray:
        return cv2.copyMakeBorder(img, 18, 18, 24, 24, cv2.BORDER_CONSTANT, value=255)

    return {
        "original_grayscale": pad_white(gray_for_ocr),
        "clahe_enhanced": pad_white(clahe_for_ocr),
        "bilateral_filtered": pad_white(bilateral_for_ocr),
        "otsu_threshold": pad_white(otsu_norm),
        "adaptive_threshold": pad_white(adaptive_norm),
        "lightly_sharpened": pad_white(sharpened_for_ocr),
        "morphologically_cleaned": pad_white(morph_clean),
    }


def extract_frame_cleaned_variants(plate_bgr: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Remove outer plate frames, dark bumper shadows, and sub-glyph dealer taglines
    using border connected-component suppression and glyph-row projection, producing
    anti-aliased grayscale and clean binary variants with mild deskewing.
    """
    if plate_bgr is None or plate_bgr.size == 0:
        return {}

    h0, w0 = plate_bgr.shape[:2]
    scale = min(4.2, max(1.6, 148.0 / max(1, h0)))
    up = cv2.resize(
        plate_bgr,
        (max(24, int(round(w0 * scale))), max(24, int(round(h0 * scale)))),
        interpolation=cv2.INTER_CUBIC,
    )
    gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
    bilat = cv2.bilateralFilter(gray, 5, 40, 40)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(bilat)

    _, binary = cv2.threshold(clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ch1, ch2 = int(binary.shape[0] * 0.15), int(binary.shape[0] * 0.85)
    cw1, cw2 = int(binary.shape[1] * 0.15), int(binary.shape[1] * 0.85)
    core = binary[ch1:ch2, cw1:cw2] if (ch2 > ch1 and cw2 > cw1) else binary
    is_inverted = float(np.mean(core)) < 127.0
    if is_inverted:
        gray = cv2.bitwise_not(gray)
        clahe = cv2.bitwise_not(clahe)
        binary = cv2.bitwise_not(binary)

    inv = cv2.bitwise_not(binary)
    h, w = inv.shape
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)

    clean_inv = np.zeros_like(inv)
    char_rows: List[Tuple[int, int]] = []
    min_area = max(24, int(h * w * 0.0007))
    for i in range(1, n_lbl):
        x, y, cw, ch, area = stats[i]
        touches_edge = x <= 2 or y <= 2 or (x + cw) >= (w - 2) or (y + ch) >= (h - 2)
        if touches_edge and (cw > w * 0.15 or ch > h * 0.58 or area < max(45, int(h * w * 0.002))):
            continue
        if (cw > w * 0.24 and ch < h * 0.22) or cw > w * 0.44 or ch > h * 0.82 or area < min_area or ch < h * 0.14:
            continue
        clean_inv[labels == i] = 255
        if 0.20 * h <= ch <= 0.72 * h and cw <= w * 0.18:
            char_rows.append((y, y + ch))

    # Fallback cleanly if filtering was overly conservative (e.g., tightly touching letters in tiny crops)
    if len(char_rows) < 2:
        return {}

    cy1 = max(0, int(np.percentile([r[0] for r in char_rows], 10)) - 6)
    cy2 = min(h, int(np.percentile([r[1] for r in char_rows], 90)) + 6)
    if cy2 - cy1 < 14:
        cy1, cy2 = 0, h

    band_inv = clean_inv[cy1:cy2, :]
    band_gray = gray[cy1:cy2, :]

    # Contrast-stretched anti-aliased glyph composite onto bright background
    mask = cv2.dilate(band_inv, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    masked_vals = band_gray[mask > 0]
    if masked_vals.size > 20:
        p_low, p_high = np.percentile(masked_vals, (8, 88))
        stretched = np.clip((band_gray.astype(np.float32) - p_low) * (255.0 / max(12.0, p_high - p_low)), 0, 255).astype(np.uint8)
        aa_gray = np.full_like(band_gray, 255)
        aa_gray[mask > 0] = stretched[mask > 0]
    else:
        aa_gray = band_gray

    band_bin = cv2.bitwise_not(band_inv)

    # Mild projection deskew ONLY for small tilt angles (0.6..6.5 degrees)
    pts = np.column_stack(np.where(band_inv > 0))
    if len(pts) > 40:
        rect = cv2.minAreaRect(pts[:, ::-1].astype(np.float32))
        ang = rect[2]
        if ang < -45:
            ang += 90
        elif ang > 45:
            ang -= 90
        if 0.6 <= abs(ang) <= 6.5:
            center = (aa_gray.shape[1] / 2.0, aa_gray.shape[0] / 2.0)
            M = cv2.getRotationMatrix2D(center, ang, 1.0)
            aa_gray = cv2.warpAffine(aa_gray, M, (aa_gray.shape[1], aa_gray.shape[0]), flags=cv2.INTER_CUBIC, borderValue=255)
            band_bin = cv2.warpAffine(band_bin, M, (band_bin.shape[1], band_bin.shape[0]), flags=cv2.INTER_NEAREST, borderValue=255)

    def pad_w(img: np.ndarray) -> np.ndarray:
        return cv2.copyMakeBorder(img, 24, 24, 28, 28, cv2.BORDER_CONSTANT, value=255)

    return {
        "frame_cleaned_grayscale": pad_w(aa_gray),
        "frame_cleaned_binary": pad_w(band_bin),
    }


def has_two_line_valley(gray_or_bin: np.ndarray) -> bool:
    """Return True if a middle horizontal brightness valley separates two distinct text rows."""
    if gray_or_bin is None or gray_or_bin.size == 0 or gray_or_bin.shape[0] < 48:
        return False
    h = gray_or_bin.shape[0]
    row_means = np.mean(gray_or_bin, axis=1)
    mid_max = float(np.max(row_means[int(h * 0.36) : int(h * 0.64)]))
    top_min = float(np.min(row_means[int(h * 0.14) : int(h * 0.38)]))
    bot_min = float(np.min(row_means[int(h * 0.62) : int(h * 0.86)]))
    return mid_max >= 218.0 and top_min < mid_max - 22.0 and bot_min < mid_max - 22.0


def build_two_line_stitched_plate(gray_or_bin: np.ndarray) -> np.ndarray:
    """Split a two-line plate horizontally near minimum ink valley and stitch side-by-side."""
    if gray_or_bin is None or gray_or_bin.size == 0:
        return gray_or_bin
    h, w = gray_or_bin.shape[:2]
    if h < 48 or w < 40:
        return gray_or_bin
    # Find row with highest white brightness near vertical middle (between 38% and 62% height)
    y0, y1 = int(h * 0.38), int(h * 0.62)
    row_means = np.mean(gray_or_bin[y0:y1, :], axis=1)
    split_y = y0 + int(np.argmax(row_means))
    top_half = gray_or_bin[:split_y, :]
    bot_half = gray_or_bin[split_y:, :]
    target_h = max(top_half.shape[0], bot_half.shape[0])
    top_pad = cv2.copyMakeBorder(top_half, 0, target_h - top_half.shape[0], 0, 12, cv2.BORDER_CONSTANT, value=255)
    bot_pad = cv2.copyMakeBorder(bot_half, 0, target_h - bot_half.shape[0], 12, 0, cv2.BORDER_CONSTANT, value=255)
    return np.hstack([top_pad, bot_pad])

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import cv2
import numpy as np


def compute_iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(area_a + area_b - inter)


def compute_overlap_or_containment(
    box_a: Tuple[int, int, int, int],
    box_b: Tuple[int, int, int, int],
) -> Tuple[float, float]:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0, 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    iou = inter / float(area_a + area_b - inter)
    contain = inter / float(min(area_a, area_b))
    return iou, contain


def order_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 vertices as top-left, top-right, bottom-right, bottom-left."""
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def safe_perspective_rectify(
    crop_bgr: np.ndarray,
    max_skew_ratio: float = 0.28,
) -> Tuple[np.ndarray, bool]:
    """
    Attempt gentle 4-point perspective correction ONLY if a clean interior
    quadrilateral plate border exists and warping preserves aspect ratio.
    Returns (rectified_or_original_bgr, did_warp).
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return crop_bgr, False
    h, w = crop_bgr.shape[:2]
    if w < 56 or h < 18:
        return crop_bgr, False

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.bilateralFilter(gray, 5, 45, 45)
    edges = cv2.Canny(blur, 50, 150)
    edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    crop_area = float(w * h)
    best_quad: np.ndarray | None = None
    best_area = 0.0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < crop_area * 0.45:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            if area > best_area:
                best_area = area
                best_quad = approx.reshape(4, 2).astype("float32")

    if best_quad is None:
        return crop_bgr, False

    ordered = order_points(best_quad)
    tl, tr, br, bl = ordered
    width_top = float(np.linalg.norm(tr - tl))
    width_bot = float(np.linalg.norm(br - bl))
    height_left = float(np.linalg.norm(bl - tl))
    height_right = float(np.linalg.norm(br - tr))

    dst_w = int(round(max(width_top, width_bot)))
    dst_h = int(round(max(height_left, height_right)))

    if dst_w < 36 or dst_h < 14:
        return crop_bgr, False

    # Guard against wild perspective stretch or squashing
    orig_ar = w / float(max(1, h))
    new_ar = dst_w / float(max(1, dst_h))
    if not (0.75 <= new_ar <= 6.2) or abs(new_ar - orig_ar) / max(orig_ar, 1e-3) > max_skew_ratio:
        return crop_bgr, False

    # Only warp if there is actual meaningful skew (> ~2.5 px vertical shear on corners)
    skew = max(abs(float(tr[1] - tl[1])), abs(float(br[1] - bl[1])), abs(float(bl[0] - tl[0])))
    if skew < max(3.0, h * 0.06):
        return crop_bgr, False

    dst = np.array(
        [[0, 0], [dst_w - 1, 0], [dst_w - 1, dst_h - 1], [0, dst_h - 1]],
        dtype="float32",
    )
    matrix = cv2.getPerspectiveTransform(ordered, dst)
    warped = cv2.warpPerspective(crop_bgr, matrix, (dst_w, dst_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    if warped.size == 0:
        return crop_bgr, False
    return warped, True


def extract_controlled_plate_crop(
    image_bgr: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    pad_x_ratio: float = 0.045,
    pad_y_ratio: float = 0.07,
) -> Tuple[np.ndarray, np.ndarray, bool, List[List[int]], Tuple[int, int, int, int]]:
    """
    Extract full-resolution crop from original_bgr using controlled padding
    so first/last plate characters are never clipped, preserving both the
    unrectified crop and tight localization bbox in original coordinates.
    """
    h_img, w_img = image_bgr.shape[:2]
    tx1 = max(0, min(w_img - 1, x1))
    ty1 = max(0, min(h_img - 1, y1))
    tx2 = max(tx1 + 1, min(w_img, x2))
    ty2 = max(ty1 + 1, min(h_img, y2))

    bw = max(1, tx2 - tx1)
    bh = max(1, ty2 - ty1)

    pad_x = max(2, min(10, int(round(bw * pad_x_ratio))))
    pad_y = max(2, min(8, int(round(bh * pad_y_ratio))))

    px1 = max(0, tx1 - pad_x)
    py1 = max(0, ty1 - pad_y)
    px2 = min(w_img, tx2 + pad_x)
    py2 = min(h_img, ty2 + pad_y)

    original_crop = image_bgr[py1:py2, px1:px2].copy()
    rectified_crop, did_warp = safe_perspective_rectify(original_crop)
    polygon = [[tx1, ty1], [tx2, ty1], [tx2, ty2], [tx1, ty2]]
    return original_crop, rectified_crop, did_warp, polygon, (tx1, ty1, tx2, ty2)


def evaluate_plate_candidate_texture(crop_bgr: np.ndarray) -> Dict[str, Any]:
    """
    Analyze texture, horizontal stroke cadence, connected character-like blobs,
    and color properties to distinguish real license plates from red taillights,
    horizontal chrome trims, painted panels, or uniform background regions.
    """
    if crop_bgr is None or crop_bgr.size == 0 or min(crop_bgr.shape[:2]) < 6:
        return {
            "edge_density": 0.0,
            "gray_std": 0.0,
            "sobel_x_energy": 0.0,
            "char_component_count": 0,
            "red_dominance_ratio": 0.0,
            "is_likely_taillight": False,
            "is_likely_uniform_bodywork": True,
            "texture_score": 0.0,
        }

    h, w = crop_bgr.shape[:2]
    # Standardize height for consistent texture scale invariance across distances
    target_h = 56
    scale = target_h / float(max(1, h))
    norm_w = max(24, min(320, int(round(w * scale))))
    resized = cv2.resize(crop_bgr, (norm_w, target_h), interpolation=cv2.INTER_CUBIC)

    b, g, r = cv2.split(resized)
    red_mask = (r.astype(np.int16) > g.astype(np.int16) * 1.45) & (r.astype(np.int16) > b.astype(np.int16) * 1.45) & (r > 110)
    red_dominance_ratio = float(np.mean(red_mask))

    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    gray_std = float(np.std(gray))

    # Horizontal transition / stroke energy (strong for alphanumeric plates, weak for horizontal chrome trim!)
    sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    sobel_x_mean = float(np.mean(np.abs(sobel_x)))
    sobel_y_mean = float(np.mean(np.abs(sobel_y)))

    edges = cv2.Canny(gray, 55, 165)
    edge_density = float(np.count_nonzero(edges)) / float(edges.size)

    # Character connected component count (works on both dark-on-light and light-on-dark polarities)
    _, otsu_dark = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    _, otsu_light = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    best_count = 0
    for binary in (otsu_dark, otsu_light):
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        count = 0
        for idx in range(1, num_labels):
            cw = int(stats[idx, cv2.CC_STAT_WIDTH])
            ch = int(stats[idx, cv2.CC_STAT_HEIGHT])
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if (0.20 * target_h) <= ch <= (0.90 * target_h) and 2 <= cw <= int(norm_w * 0.28) and area >= 10:
                if 0.10 <= (cw / float(max(1, ch))) <= 1.65:
                    count += 1
        best_count = max(best_count, count)

    is_likely_taillight = red_dominance_ratio > 0.58 and best_count <= 2 and sobel_x_mean < 22.0 and gray_std < 42.0
    # Horizontal chrome/bumper slat has overwhelming horizontal-edge dominance on wide >40px crops and zero character cadence
    is_chrome_slat = w >= 40 and h >= 14 and sobel_y_mean > (sobel_x_mean * 3.2 + 25.0) and best_count <= 1
    is_likely_uniform_bodywork = (gray_std < 9.0 and edge_density < 0.018) or is_chrome_slat

    stroke_score = min(1.0, sobel_x_mean / 42.0)
    comp_score = min(1.0, best_count / 7.0)
    contrast_score = min(1.0, gray_std / 48.0)
    texture_score = round(0.42 * stroke_score + 0.38 * comp_score + 0.20 * contrast_score, 4)

    return {
        "edge_density": round(edge_density, 4),
        "gray_std": round(gray_std, 2),
        "sobel_x_energy": round(sobel_x_mean, 2),
        "sobel_y_energy": round(sobel_y_mean, 2),
        "char_component_count": int(best_count),
        "red_dominance_ratio": round(red_dominance_ratio, 4),
        "is_likely_taillight": is_likely_taillight,
        "is_likely_uniform_bodywork": is_likely_uniform_bodywork,
        "texture_score": texture_score,
    }

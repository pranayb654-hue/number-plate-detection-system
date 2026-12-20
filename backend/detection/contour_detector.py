from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from backend.detection.base import BasePlateDetector, DetectionResult, PlateCandidate
from backend.preprocessing.pipeline import PreprocessedImages, auto_canny, preprocess_vehicle_image


def _order_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 points consistently: top-left, top-right, bottom-right, bottom-left."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def _warp_four_point(image_bgr: np.ndarray, corners: np.ndarray) -> Optional[np.ndarray]:
    """Apply perspective transform using 4 ordered corner points."""
    rect = _order_points(corners.astype(np.float32))
    tl, tr, br, bl = rect

    width_a = float(np.linalg.norm(br - bl))
    width_b = float(np.linalg.norm(tr - tl))
    max_w = int(round(max(width_a, width_b)))

    height_a = float(np.linalg.norm(tr - br))
    height_b = float(np.linalg.norm(tl - bl))
    max_h = int(round(max(height_a, height_b)))

    if max_w < 24 or max_h < 10:
        return None
    if max_w / max(1.0, float(max_h)) < 1.0:
        return None

    dst = np.array(
        [[0, 0], [max_w - 1, 0], [max_w - 1, max_h - 1], [0, max_h - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(
        image_bgr,
        matrix,
        (max_w, max_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return warped


def _compute_iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(area_a + area_b - inter)


def _compute_overlap_or_containment(
    box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]
) -> Tuple[float, float]:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0, 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    iou = inter / float(area_a + area_b - inter)
    containment = inter / float(min(area_a, area_b))
    return iou, containment


def _count_character_components(roi_gray: np.ndarray) -> Tuple[int, float]:
    """
    Count connected components inside a candidate ROI that have character-like
    height and aspect ratio. Distinguishes actual text plates from blank walls/grilles.
    """
    h, w = roi_gray.shape[:2]
    if h < 10 or w < 24:
        return 0, 0.0

    # Resize ROI height to ~80px for uniform component sizing
    scale = 80.0 / float(h)
    norm = cv2.resize(roi_gray, (max(32, int(round(w * scale))), 80), interpolation=cv2.INTER_CUBIC)
    nh, nw = norm.shape[:2]
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(norm)
    _, otsu = cv2.threshold(clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Evaluate both polarities (dark text on bright plate vs light text on dark plate)
    best_count = 0
    best_alignment = 0.0
    for binary in (cv2.bitwise_not(otsu), otsu):
        num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
        char_boxes = []
        for idx in range(1, num_labels):
            cx, cy, cw, ch, area = stats[idx]
            if area < 20:
                continue
            h_ratio = ch / float(nh)
            char_ar = cw / max(1.0, float(ch))
            # Characters typically span 22%-82% of plate height (or 18%-48% in 2-line plates)
            if 0.18 <= h_ratio <= 0.86 and 0.12 <= char_ar <= 1.25 and cw < nw * 0.28:
                char_boxes.append((cx, cy, cw, ch, centroids[idx][1]))

        if len(char_boxes) > best_count:
            best_count = len(char_boxes)
            if len(char_boxes) >= 3:
                heights = [b[3] for b in char_boxes]
                std_h = float(np.std(heights)) / max(1.0, float(np.mean(heights)))
                best_alignment = max(0.0, 1.0 - std_h)

    return best_count, best_alignment


class OpenCVContourPlateDetector(BasePlateDetector):
    """
    Multi-cue OpenCV contour-based Indian license plate detector.

    Combines:
      1. Morphological Blackhat/Tophat + Sobel-X character stroke energy + horizontal closing
      2. CLAHE + Bilateral Filter + Auto-Canny + approxPolyDP quadrilateral extraction
      3. Adaptive Gaussian Thresholding + rectangular contour analysis

    Candidate scoring filters out random rectangles using aspect ratio, rectangularity,
    edge density, vertical gradient density, and character-like component count.
    """

    name = "opencv_contour"

    def __init__(self, min_confidence: float = 0.50) -> None:
        self.min_confidence = min_confidence

    def _extract_raw_candidates(
        self, pre: PreprocessedImages
    ) -> List[Tuple[np.ndarray, Tuple[int, int, int, int], np.ndarray, str, float]]:
        """Return raw working-resolution candidates: (contour, bbox, polygon_4pt, strategy, rect_extent)."""
        gray = pre.clahe_enhanced if (pre.quality.is_dark or pre.quality.is_low_contrast) else pre.noise_reduced
        h, w = gray.shape[:2]
        img_area = float(h * w)
        candidates: List[Tuple[np.ndarray, Tuple[int, int, int, int], np.ndarray, str, float]] = []

        # --- Cue 1: Blackhat + Tophat + Sobel-X morphological plate localization ---
        rect_k_w = max(13, int(round(w * 0.025)) | 1)
        rect_k_h = max(5, int(round(h * 0.008)) | 1)
        morph_rect = cv2.getStructuringElement(cv2.MORPH_RECT, (rect_k_w, rect_k_h))
        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, morph_rect)
        tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, morph_rect)
        enhanced_strokes = cv2.addWeighted(blackhat, 0.7, tophat, 0.45, 0)

        # Light region mask helps suppress sky/noisy grass while isolating plate bands
        light_mask = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))
        _, light_mask = cv2.threshold(light_mask, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        grad_x = cv2.Sobel(enhanced_strokes, ddepth=cv2.CV_32F, dx=1, dy=0, ksize=3)
        grad_x = np.absolute(grad_x)
        max_val = float(np.max(grad_x))
        if max_val > 0:
            grad_x = (255.0 * (grad_x / max_val)).astype(np.uint8)
        else:
            grad_x = np.zeros_like(gray, dtype=np.uint8)

        grad_x = cv2.GaussianBlur(grad_x, (5, 5), 0)
        close_k_w = max(17, int(round(w * 0.032)) | 1)
        close_k_h = max(5, int(round(h * 0.009)) | 1)
        grad_closed = cv2.morphologyEx(
            grad_x,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (close_k_w, close_k_h)),
        )
        _, thresh_morph = cv2.threshold(grad_closed, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thresh_morph = cv2.erode(thresh_morph, None, iterations=1)
        thresh_morph = cv2.dilate(thresh_morph, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3)), iterations=2)

        # Secondary tighter closing for smaller / distant plates
        tight_closed = cv2.morphologyEx(
            grad_x,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (max(9, close_k_w // 2 | 1), 3)),
        )
        _, thresh_tight = cv2.threshold(tight_closed, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # --- Cue 2: Bilateral + Auto-Canny + Polygon Approximation ---
        edges = pre.edges_canny
        edges_closed = cv2.morphologyEx(
            edges,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3)),
            iterations=1,
        )

        # --- Cue 3: Adaptive threshold rectangular plates ---
        adap_inv = cv2.bitwise_not(pre.adaptive_threshold)
        adap_closed = cv2.morphologyEx(
            pre.adaptive_threshold,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
        )

        binary_maps = [
            ("morph_sobel_wide", thresh_morph),
            ("morph_sobel_tight", thresh_tight),
            ("canny_quad", edges_closed),
            ("adaptive_plate", adap_closed),
            ("adaptive_inv", adap_inv),
        ]

        for strategy, bmap in binary_maps:
            contours, _ = cv2.findContours(bmap, cv2.RETR_LIST if strategy == "canny_quad" else cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contours = sorted(contours, key=cv2.contourArea, reverse=True)[:80]
            for cnt in contours:
                area = float(cv2.contourArea(cnt))
                if area < img_area * 0.0005 or area > img_area * 0.35:
                    continue

                x, y, bw, bh = cv2.boundingRect(cnt)
                if bw < 28 or bh < 10:
                    continue
                bbox_ar = bw / float(bh)

                rot_rect = cv2.minAreaRect(cnt)
                (_, _), (rw, rh), angle = rot_rect
                if rw < 10 or rh < 10:
                    continue
                long_side = max(rw, rh)
                short_side = min(rw, rh)
                rot_ar = long_side / max(1.0, short_side)
                rot_area = max(1.0, rw * rh)
                extent = area / rot_area

                # Indian plates: single-line (~2.2..6.2) or two-line (~1.15..2.35)
                if not (1.15 <= rot_ar <= 7.0 or 1.15 <= bbox_ar <= 7.0):
                    continue
                if extent < 0.38:
                    continue

                # Check if contour cleanly approximates to a 4-point quadrilateral
                peri = cv2.arcLength(cnt, True)
                approx = cv2.approxPolyDP(cnt, 0.025 * peri, True)
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    poly = approx.reshape(4, 2).astype(np.float32)
                    strat_label = f"{strategy}_4pt"
                else:
                    poly = cv2.boxPoints(rot_rect).astype(np.float32)
                    strat_label = strategy

                candidates.append((cnt, (x, y, x + bw, y + bh), poly, strat_label, float(extent)))

        return candidates

    def _score_candidate(
        self,
        pre: PreprocessedImages,
        bbox: Tuple[int, int, int, int],
        poly: np.ndarray,
        extent: float,
    ) -> Tuple[float, Dict[str, float], int, float]:
        """Compute multi-feature heuristic score in [0, 1] for a working-resolution candidate."""
        gray = pre.grayscale
        h, w = gray.shape[:2]
        x1, y1, x2, y2 = bbox
        x1c, y1c = max(0, x1), max(0, y1)
        x2c, y2c = min(w, x2), min(h, y2)
        bw, bh = x2c - x1c, y2c - y1c
        if bw < 24 or bh < 10:
            return 0.0, {}, 0, 0.0

        roi_gray = gray[y1c:y2c, x1c:x2c]
        roi_edges = pre.edges_canny[y1c:y2c, x1c:x2c]

        ar = bw / float(bh)
        area_ratio = (bw * bh) / float(h * w)

        # 1. Aspect ratio score (peaks for standard 1-line ~4.0 and 2-line ~1.7)
        dist_1line = abs(ar - 4.1) / 2.2
        dist_2line = abs(ar - 1.75) / 0.85
        ar_score = max(0.0, 1.0 - min(dist_1line, dist_2line) * 0.75)
        if ar < 1.15 or ar > 6.6:
            ar_score *= 0.25

        # 2. Area plausibility (typical plates are 0.2% to 18% of image area)
        if 0.002 <= area_ratio <= 0.18:
            area_score = 1.0
        elif 0.0009 <= area_ratio < 0.002 or 0.18 < area_ratio <= 0.28:
            area_score = 0.65
        else:
            area_score = 0.2

        # 3. Edge density (license plates have dense text edges: ideal ~0.08..0.38)
        edge_density = float(np.count_nonzero(roi_edges)) / float(max(1, bw * bh))
        if 0.07 <= edge_density <= 0.42:
            edge_score = 1.0
        elif 0.04 <= edge_density < 0.07 or 0.42 < edge_density <= 0.55:
            edge_score = 0.6
        else:
            edge_score = 0.15

        # 4. Vertical Sobel gradient energy (text strokes are predominantly vertical edges)
        sobel_x = np.abs(cv2.Sobel(roi_gray, cv2.CV_32F, 1, 0, ksize=3))
        sobel_y = np.abs(cv2.Sobel(roi_gray, cv2.CV_32F, 0, 1, ksize=3))
        sx_mean = float(np.mean(sobel_x))
        sy_mean = float(np.mean(sobel_y))
        stroke_ratio = sx_mean / max(1.0, sy_mean)
        stroke_score = min(1.0, max(0.0, (sx_mean / 45.0)) * min(1.25, stroke_ratio / 0.85))

        # 5. Local contrast (standard deviation of plate grayscale)
        contrast = float(np.std(roi_gray))
        contrast_score = min(1.0, contrast / 48.0)

        # 6. Character-like connected components inside the ROI
        char_count, char_align = _count_character_components(roi_gray)
        if 5 <= char_count <= 14:
            char_score = 0.75 + 0.25 * char_align
        elif 3 <= char_count < 5 or 14 < char_count <= 20:
            char_score = 0.45 + 0.15 * char_align
        else:
            char_score = 0.05

        # 7. Rectangularity / extent
        rect_score = min(1.0, extent / 0.72)

        # 8. Soft vertical location prior (license plates rarely sit in extreme top 6% sky)
        center_y_norm = (y1c + y2c) / (2.0 * h)
        pos_score = 0.65 if center_y_norm < 0.08 else 1.0

        # Hard sanity gates to reject random rectangles without text strokes
        if char_count < 2 or edge_density < 0.025 or contrast < 16.0:
            return 0.0, {}, char_count, edge_density

        total_score = (
            0.28 * char_score
            + 0.18 * ar_score
            + 0.16 * stroke_score
            + 0.13 * edge_score
            + 0.11 * rect_score
            + 0.08 * contrast_score
            + 0.06 * area_score
        ) * pos_score

        breakdown = {
            "character_components": round(char_score, 3),
            "aspect_ratio": round(ar_score, 3),
            "vertical_strokes": round(stroke_score, 3),
            "edge_density": round(edge_score, 3),
            "rectangularity": round(rect_score, 3),
            "contrast": round(contrast_score, 3),
            "area_plausibility": round(area_score, 3),
        }
        return round(float(total_score), 4), breakdown, char_count, round(edge_density, 4)

    def detect(
        self,
        image_bgr: np.ndarray,
        exif_transposed: bool = False,
        max_plates: int = 5,
    ) -> DetectionResult:
        pre = preprocess_vehicle_image(image_bgr, exif_transposed=exif_transposed, max_working_dim=1440)
        raw_candidates = self._extract_raw_candidates(pre)

        scored: List[Tuple[float, Tuple[int, int, int, int], np.ndarray, str, Dict[str, float], int, float]] = []
        for _cnt, bbox, poly, strategy, extent in raw_candidates:
            score, breakdown, char_count, edge_density = self._score_candidate(pre, bbox, poly, extent)
            if score >= self.min_confidence:
                scored.append((score, bbox, poly, strategy, breakdown, char_count, edge_density))

        # Sort descending by confidence score and apply IoU + containment NMS + relative pruning
        scored.sort(key=lambda item: item[0], reverse=True)
        kept: List[Tuple[float, Tuple[int, int, int, int], np.ndarray, str, Dict[str, float], int, float]] = []
        top_score = scored[0][0] if scored else 0.0
        for item in scored:
            score, bbox, _poly, _strat, _bk, char_count, _ed = item
            # Prune weak noisy bumper/grille candidates far below the strongest plate
            if kept and (score < max(0.50, top_score * 0.62) or char_count < 3):
                continue
            duplicate = False
            for k in kept:
                iou, containment = _compute_overlap_or_containment(bbox, k[1])
                if iou > 0.28 or containment > 0.62:
                    duplicate = True
                    break
            if duplicate:
                continue
            kept.append(item)
            if len(kept) >= max_plates:
                break

        inv_scale = 1.0 / pre.scale_factor
        orig_h, orig_w = pre.original_bgr.shape[:2]
        orig_area = float(orig_h * orig_w)
        annotated = pre.original_bgr.copy()

        final_candidates: List[PlateCandidate] = []
        for idx, (score, bbox_w, poly_w, strategy, breakdown, char_count, edge_density) in enumerate(kept, start=1):
            wx1, wy1, wx2, wy2 = bbox_w
            ox1 = max(0, int(round(wx1 * inv_scale)))
            oy1 = max(0, int(round(wy1 * inv_scale)))
            ox2 = min(orig_w, int(round(wx2 * inv_scale)))
            oy2 = min(orig_h, int(round(wy2 * inv_scale)))

            bw = max(1, ox2 - ox1)
            bh = max(1, oy2 - oy1)
            # Add small safety margin (3% x, 5% y) so character edges are never clipped
            pad_x = int(round(bw * 0.03))
            pad_y = int(round(bh * 0.05))
            cx1 = max(0, ox1 - pad_x)
            cy1 = max(0, oy1 - pad_y)
            cx2 = min(orig_w, ox2 + pad_x)
            cy2 = min(orig_h, oy2 + pad_y)

            orig_poly = np.clip(
                np.round(poly_w * inv_scale).astype(np.int32),
                [0, 0],
                [orig_w - 1, orig_h - 1],
            )
            ordered_poly = _order_points(orig_poly)

            # Apply perspective warp if polygon is noticeably tilted (>= 4 degrees)
            top_dx = float(ordered_poly[1][0] - ordered_poly[0][0])
            top_dy = float(ordered_poly[1][1] - ordered_poly[0][1])
            tilt_deg = abs(float(np.degrees(np.arctan2(top_dy, max(1.0, abs(top_dx))))))

            perspective_corrected = False
            cropped = None
            if "_4pt" in strategy and 3.5 <= tilt_deg <= 32.0:
                warped = _warp_four_point(pre.original_bgr, ordered_poly)
                if warped is not None and warped.shape[0] >= 12 and warped.shape[1] >= 30:
                    cropped = warped
                    perspective_corrected = True

            if cropped is None:
                cropped = pre.original_bgr[cy1:cy2, cx1:cx2].copy()

            ar = round(bw / float(bh), 3)
            area_ratio = round((bw * bh) / orig_area, 5)

            final_candidates.append(
                PlateCandidate(
                    plate_id=idx,
                    bbox=(ox1, oy1, ox2, oy2),
                    polygon=ordered_poly.astype(int).tolist(),
                    confidence=round(score, 4),
                    aspect_ratio=ar,
                    area_ratio=area_ratio,
                    edge_density=edge_density,
                    character_component_count=char_count,
                    strategy=strategy,
                    perspective_corrected=perspective_corrected,
                    cropped_bgr=cropped,
                    score_breakdown=breakdown,
                )
            )

            # Draw detection box + badge onto annotated copy (original remains untouched)
            thickness = max(2, int(round(max(orig_h, orig_w) / 360)))
            color = (16, 185, 129) if score >= 0.65 else (245, 158, 11)
            cv2.rectangle(annotated, (ox1, oy1), (ox2, oy2), color, thickness)
            if perspective_corrected:
                cv2.polylines(annotated, [ordered_poly.astype(np.int32)], True, (56, 189, 248), max(1, thickness - 1))

            label = f"Plate #{idx} ({score * 100:.0f}%)"
            font_scale = max(0.5, min(1.1, max(orig_h, orig_w) / 1400.0))
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
            label_y1 = max(0, oy1 - th - 12)
            cv2.rectangle(annotated, (ox1, label_y1), (min(orig_w, ox1 + tw + 12), oy1), color, -1)
            cv2.putText(
                annotated,
                label,
                (ox1 + 6, max(th + 4, oy1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (15, 23, 42),
                2,
                cv2.LINE_AA,
            )

        return DetectionResult(
            detector_name=self.name,
            candidates=final_candidates,
            annotated_bgr=annotated,
            preprocessed=pre,
        )

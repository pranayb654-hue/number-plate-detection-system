from __future__ import annotations

from typing import Dict, List, Sequence, Tuple


def compute_bbox_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = [float(v) for v in box_a]
    bx1, by1, bx2, by2 = [float(v) for v in box_b]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1e-6, (bx2 - bx1) * (by2 - by1))
    return inter / (area_a + area_b - inter)


def levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ch_a in enumerate(a, start=1):
        curr = [i]
        for j, ch_b in enumerate(b, start=1):
            cost = 0 if ch_a == ch_b else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def character_error_rate(predicted: str, ground_truth: str) -> float:
    if not ground_truth:
        return 0.0 if not predicted else 1.0
    dist = levenshtein_distance(predicted, ground_truth)
    return dist / float(len(ground_truth))


def match_detections(
    pred_boxes: List[List[int]],
    gt_boxes: List[List[float]],
    iou_threshold: float = 0.5,
) -> Tuple[int, int, int, List[float], List[Tuple[int, int, float]]]:
    """
    Greedy one-to-one IoU matching between predicted boxes and ground-truth boxes.
    Returns (tp, fp, fn, matched_ious, matched_pairs[(pred_idx, gt_idx, iou)]).
    """
    if not pred_boxes and not gt_boxes:
        return 0, 0, 0, [], []
    if not pred_boxes:
        return 0, 0, len(gt_boxes), [], []
    if not gt_boxes:
        return 0, len(pred_boxes), 0, [], []

    pairs: List[Tuple[float, int, int]] = []
    for pi, pbox in enumerate(pred_boxes):
        for gi, gbox in enumerate(gt_boxes):
            iou = compute_bbox_iou(pbox, gbox)
            if iou >= iou_threshold:
                pairs.append((iou, pi, gi))
    pairs.sort(reverse=True)

    used_pred = set()
    used_gt = set()
    matched_ious: List[float] = []
    matched_pairs: List[Tuple[int, int, float]] = []

    for iou, pi, gi in pairs:
        if pi in used_pred or gi in used_gt:
            continue
        used_pred.add(pi)
        used_gt.add(gi)
        matched_ious.append(iou)
        matched_pairs.append((pi, gi, iou))

    tp = len(matched_pairs)
    fp = len(pred_boxes) - tp
    fn = len(gt_boxes) - tp
    return tp, fp, fn, matched_ious, matched_pairs


def compute_detection_summary(
    tp: int,
    fp: int,
    fn: int,
    images_with_gt: int,
    images_detected_hit: int,
    ious: List[float],
) -> Dict[str, float]:
    precision = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    mean_iou = sum(ious) / float(len(ious)) if ious else 0.0
    det_success_rate = images_detected_hit / float(images_with_gt) if images_with_gt > 0 else 0.0
    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "mean_iou": round(mean_iou, 4),
        "detection_success_rate": round(det_success_rate, 4),
    }


def compute_ocr_summary(pairs: List[Tuple[str, str]]) -> Dict[str, float]:
    """
    Compute OCR metrics over (predicted_normalized, ground_truth_normalized) pairs.
    """
    if not pairs:
        return {
            "evaluated_samples": 0,
            "exact_match_accuracy": 0.0,
            "character_accuracy": 0.0,
            "character_error_rate": 0.0,
            "word_error_rate": 0.0,
        }

    exact = 0
    total_chars = 0
    total_edits = 0
    for pred, gt in pairs:
        if pred == gt:
            exact += 1
        total_chars += max(1, len(gt))
        total_edits += levenshtein_distance(pred, gt)

    n = len(pairs)
    exact_acc = exact / float(n)
    cer = total_edits / float(max(1, total_chars))
    char_acc = max(0.0, 1.0 - cer)
    wer = 1.0 - exact_acc  # Each plate string is treated as a single registration token

    return {
        "evaluated_samples": n,
        "exact_matches": exact,
        "exact_match_accuracy": round(exact_acc, 4),
        "character_accuracy": round(char_acc, 4),
        "character_error_rate": round(cer, 4),
        "word_error_rate": round(wer, 4),
    }

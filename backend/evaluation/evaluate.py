from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

BASE_DIR = Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.detection.registry import get_detector
from backend.evaluation.metrics import (
    compute_bbox_iou,
    compute_detection_summary,
    compute_ocr_summary,
    match_detections,
)
from backend.ocr.tesseract_ocr import recognize_plate_text
from backend.preprocessing.pipeline import load_image_from_bytes
from backend.validation.indian_plates import normalize_plate_text


ANN_DIR = BASE_DIR / "data" / "annotations"
OUT_REPORT = BASE_DIR / "data" / "processed" / "evaluation_report.json"


def evaluate_full_vehicle_manifest(manifest_path: Path, iou_threshold: float = 0.5) -> Dict[str, Any]:
    if not manifest_path.exists():
        return {"available": False}

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    detector = get_detector("opencv_contour")

    tp_total = 0
    fp_total = 0
    fn_total = 0
    ious_all: List[float] = []
    images_with_gt = 0
    images_detected_hit = 0
    latencies_ms: List[float] = []
    ocr_pairs_end_to_end: List[Tuple[str, str]] = []
    ocr_pairs_on_gt_crops: List[Tuple[str, str]] = []
    per_image_samples: List[Dict[str, Any]] = []
    failed_count = 0

    for rec in manifest.get("records", []):
        img_path = BASE_DIR / rec["image_path"]
        if not img_path.exists():
            failed_count += 1
            continue

        raw_bytes = img_path.read_bytes()
        t0 = time.perf_counter()
        image_bgr, exif_transposed, _ = load_image_from_bytes(raw_bytes)
        det_res = detector.detect(image_bgr, exif_transposed=exif_transposed, max_plates=5)

        pred_boxes = [list(c.bbox) for c in det_res.candidates]
        gt_objs = rec.get("objects", [])
        gt_boxes = [obj["bbox"] for obj in gt_objs]

        tp, fp, fn, matched_ious, matched_pairs = match_detections(pred_boxes, gt_boxes, iou_threshold=iou_threshold)
        tp_total += tp
        fp_total += fp
        fn_total += fn
        ious_all.extend(matched_ious)

        if gt_boxes:
            images_with_gt += 1
            if tp > 0:
                images_detected_hit += 1

        # End-to-end OCR on matched detections that have ground-truth text
        matched_ocr_sample = ""
        for pi, gi, iou in matched_pairs:
            gt_text = normalize_plate_text(gt_objs[gi].get("plate_text", ""))
            if gt_text:
                ocr_res = recognize_plate_text(det_res.candidates[pi].cropped_bgr, aspect_ratio=det_res.candidates[pi].aspect_ratio)
                ocr_pairs_end_to_end.append((ocr_res.normalized_text, gt_text))
                matched_ocr_sample = ocr_res.normalized_text

        # Also evaluate OCR directly on ground-truth crops when text GT exists (isolates OCR from localization)
        h_img, w_img = image_bgr.shape[:2]
        for obj in gt_objs:
            gt_text = normalize_plate_text(obj.get("plate_text", ""))
            if not gt_text:
                continue
            gx1, gy1, gx2, gy2 = [int(round(v)) for v in obj["bbox"]]
            gx1, gy1 = max(0, gx1), max(0, gy1)
            gx2, gy2 = min(w_img, gx2), min(h_img, gy2)
            if gx2 - gx1 >= 16 and gy2 - gy1 >= 8:
                crop = image_bgr[gy1:gy2, gx1:gx2]
                crop_ocr = recognize_plate_text(crop)
                ocr_pairs_on_gt_crops.append((crop_ocr.normalized_text, gt_text))

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        latencies_ms.append(elapsed_ms)

        if len(per_image_samples) < 15:
            per_image_samples.append(
                {
                    "id": rec.get("id"),
                    "gt_boxes": len(gt_boxes),
                    "pred_boxes": len(pred_boxes),
                    "tp": tp,
                    "best_iou": round(max(matched_ious), 4) if matched_ious else 0.0,
                    "gt_text": gt_objs[0].get("plate_text", "") if gt_objs else "",
                    "pred_text": matched_ocr_sample,
                    "latency_ms": elapsed_ms,
                }
            )

    det_summary = compute_detection_summary(
        tp=tp_total,
        fp=fp_total,
        fn=fn_total,
        images_with_gt=images_with_gt,
        images_detected_hit=images_detected_hit,
        ious=ious_all,
    )

    return {
        "available": True,
        "dataset_name": manifest.get("dataset_name"),
        "source": manifest.get("source"),
        "url": manifest.get("url"),
        "license": manifest.get("license"),
        "is_synthetic": bool(manifest.get("synthetic", False)),
        "total_images_evaluated": len(latencies_ms),
        "failed_images": failed_count,
        "iou_threshold": iou_threshold,
        "average_processing_time_ms": round(sum(latencies_ms) / max(1, len(latencies_ms)), 2),
        "detection_metrics": det_summary,
        "ocr_end_to_end_metrics": compute_ocr_summary(ocr_pairs_end_to_end),
        "ocr_gt_crop_metrics": compute_ocr_summary(ocr_pairs_on_gt_crops),
        "sample_predictions": per_image_samples,
    }


def evaluate_cropped_ocr_manifest(manifest_path: Path, limit: int = 100) -> Dict[str, Any]:
    if not manifest_path.exists():
        return {"available": False}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    pairs: List[Tuple[str, str]] = []
    latencies: List[float] = []
    samples: List[Dict[str, Any]] = []

    for rec in manifest.get("records", [])[:limit]:
        img_path = BASE_DIR / rec["image_path"]
        if not img_path.exists():
            continue
        gt_text = normalize_plate_text(rec["plate_text"])
        t0 = time.perf_counter()
        img_bgr, _, _ = load_image_from_bytes(img_path.read_bytes())
        ocr_res = recognize_plate_text(img_bgr)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        latencies.append(elapsed_ms)
        pairs.append((ocr_res.normalized_text, gt_text))
        if len(samples) < 15:
            samples.append(
                {
                    "id": rec["id"],
                    "ground_truth": gt_text,
                    "predicted": ocr_res.normalized_text,
                    "exact_match": ocr_res.normalized_text == gt_text,
                    "confidence": ocr_res.confidence,
                    "best_variant": ocr_res.best_variant,
                    "latency_ms": elapsed_ms,
                }
            )

    return {
        "available": True,
        "dataset_name": manifest.get("dataset_name"),
        "source": manifest.get("source"),
        "url": manifest.get("url"),
        "is_synthetic": False,
        "average_ocr_time_ms": round(sum(latencies) / max(1, len(latencies)), 2),
        "ocr_metrics": compute_ocr_summary(pairs),
        "sample_predictions": samples,
    }


def main() -> None:
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "methodology": {
            "detector": "OpenCV Multi-Cue Contour Localization (Blackhat/Tophat + Sobel-X + Canny + Adaptive)",
            "ocr": "Tesseract 5 LSTM (--oem 1) with multi-variant preprocessing & Indian format scoring",
            "disclaimer": (
                "Real-world dataset results and synthetic test fixture results are strictly separated. "
                "Contour-based localization accuracy reflects classical CV heuristics without deep object detectors."
            ),
        },
        "real_world_vehicle_detection": evaluate_full_vehicle_manifest(ANN_DIR / "datacluster_manifest.json"),
        "real_world_cropped_ocr": evaluate_cropped_ocr_manifest(ANN_DIR / "zenitsu09_ocr_manifest.json", limit=100),
        "synthetic_test_fixtures": evaluate_full_vehicle_manifest(ANN_DIR / "synthetic_manifest.json"),
    }

    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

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
    compute_detection_summary,
    compute_ocr_summary,
    match_detections,
)
from backend.ocr.tesseract_ocr import recognize_plate_text
from backend.preprocessing.pipeline import load_image_from_bytes
from backend.validation.indian_plates import normalize_plate_text


ANN_DIR = BASE_DIR / "data" / "annotations"
OUT_REPORT = BASE_DIR / "data" / "processed" / "evaluation_report.json"
POST_TRAIN_VERIF = BASE_DIR / "data" / "processed" / "post_training_detection_verification.json"
REGRESSION_IMG = BASE_DIR / "data" / "test" / "regression" / "Screenshot 2026-12-20 103026.png"


def evaluate_full_vehicle_manifest(
    manifest_path: Path,
    detector_name: str = "yolo_plate",
    iou_threshold: float = 0.5,
    run_ocr: bool = True,
) -> Dict[str, Any]:
    if not manifest_path.exists():
        return {"available": False}

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    detector = get_detector(detector_name)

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
        det_res = detector.detect(image_bgr, exif_transposed=exif_transposed, max_plates=8)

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

        matched_ocr_sample = ""
        if run_ocr:
            for pi, gi, iou in matched_pairs:
                gt_text = normalize_plate_text(gt_objs[gi].get("plate_text", ""))
                if gt_text:
                    ocr_res = recognize_plate_text(det_res.candidates[pi].cropped_bgr, aspect_ratio=det_res.candidates[pi].aspect_ratio)
                    ocr_pairs_end_to_end.append((ocr_res.normalized_text, gt_text))
                    matched_ocr_sample = ocr_res.normalized_text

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

        if len(per_image_samples) < 20:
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
        "detector": detector_name,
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
    status_counts = {"success": 0, "uncertain": 0, "failed": 0}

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
        status_counts[ocr_res.status] = status_counts.get(ocr_res.status, 0) + 1
        if len(samples) < 15:
            samples.append(
                {
                    "id": rec["id"],
                    "ground_truth": gt_text,
                    "predicted": ocr_res.normalized_text,
                    "exact_match": ocr_res.normalized_text == gt_text,
                    "confidence": ocr_res.confidence,
                    "status": ocr_res.status,
                    "best_variant": ocr_res.best_variant,
                    "latency_ms": elapsed_ms,
                }
            )

    summary = compute_ocr_summary(pairs)
    summary["ocr_failure_rate"] = round(status_counts["failed"] / max(1, len(pairs)), 4)
    summary["ocr_uncertain_rate"] = round(status_counts["uncertain"] / max(1, len(pairs)), 4)

    return {
        "available": True,
        "dataset_name": manifest.get("dataset_name"),
        "source": manifest.get("source"),
        "url": manifest.get("url"),
        "is_synthetic": False,
        "average_ocr_time_ms": round(sum(latencies) / max(1, len(latencies)), 2),
        "ocr_metrics": summary,
        "status_breakdown": status_counts,
        "sample_predictions": samples,
    }


def evaluate_regression_screenshot() -> Dict[str, Any]:
    if not REGRESSION_IMG.exists():
        return {"available": False}
    raw = REGRESSION_IMG.read_bytes()
    im, ex, _ = load_image_from_bytes(raw)
    out: Dict[str, Any] = {"available": True, "image": "Screenshot 2026-12-20 103026.png", "results": {}}
    for det_name in ("yolo_plate", "opencv_contour"):
        det = get_detector(det_name)
        t0 = time.perf_counter()
        dres = det.detect(im, exif_transposed=ex, max_plates=8)
        det_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        plates = []
        for cand in dres.candidates:
            ores = recognize_plate_text(cand.cropped_bgr, aspect_ratio=cand.aspect_ratio)
            plates.append(
                {
                    "plate_id": cand.plate_id,
                    "bbox": list(cand.bbox),
                    "det_confidence": round(cand.confidence * 100.0, 2),
                    "raw_ocr": ores.raw_text,
                    "normalized_ocr": ores.normalized_text,
                    "ocr_status": ores.status,
                    "ocr_confidence": ores.confidence,
                    "alternatives": ores.validation.alternative_candidates,
                }
            )
        out["results"][det_name] = {
            "num_detections": len(plates),
            "detection_latency_ms": det_ms,
            "plates": plates,
        }
    return out


def main() -> None:
    post_verif = {}
    if POST_TRAIN_VERIF.exists():
        post_verif = json.loads(POST_TRAIN_VERIF.read_text(encoding="utf-8"))

    yolo_datacluster = evaluate_full_vehicle_manifest(
        ANN_DIR / "datacluster_manifest.json", detector_name="yolo_plate", run_ocr=True
    )
    opencv_datacluster = evaluate_full_vehicle_manifest(
        ANN_DIR / "datacluster_manifest.json", detector_name="opencv_contour", run_ocr=False
    )

    yolo_syn = evaluate_full_vehicle_manifest(
        ANN_DIR / "synthetic_manifest.json", detector_name="yolo_plate", run_ocr=True
    )
    opencv_syn = evaluate_full_vehicle_manifest(
        ANN_DIR / "synthetic_manifest.json", detector_name="opencv_contour", run_ocr=False
    )

    zenitsu_ocr = evaluate_cropped_ocr_manifest(ANN_DIR / "zenitsu09_ocr_manifest.json", limit=100)
    reg_103026 = evaluate_regression_screenshot()

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "methodology": {
            "detector": "Fine-Tuned YOLO11n (512px ONNX Runtime CPU) + OpenCV Multi-Cue Contour Comparison",
            "ocr": "Tesseract 5 LSTM (--oem 1) across 7 canonical + frame-cleaned variants (PSM 7, 8, 13, 6, 11)",
            "disclaimer": (
                "Real-world evaluation datasets (keremberke 882-test, DataCluster 47 Indian HD, zenitsu09 100 crops) "
                "are strictly separated from controlled synthetic fixtures. Tesseract confidences reflect raw engine "
                "scores and are not calibrated probabilities."
            ),
        },
        "real_world_vehicle_detection": yolo_datacluster,
        "detector_comparison": {
            "real_world_held_out_test_882": post_verif.get("section_A_held_out_test_882"),
            "pytorch_vs_onnx_validation": post_verif.get("section_B_pytorch_vs_onnx_validation"),
            "leakage_audit": post_verif.get("leakage_audit"),
            "datacluster_47_yolo": yolo_datacluster.get("detection_metrics"),
            "datacluster_47_yolo_ms": yolo_datacluster.get("average_processing_time_ms"),
            "datacluster_47_opencv": opencv_datacluster.get("detection_metrics"),
            "datacluster_47_opencv_ms": opencv_datacluster.get("average_processing_time_ms"),
            "synthetic_yolo": yolo_syn.get("detection_metrics"),
            "synthetic_opencv": opencv_syn.get("detection_metrics"),
        },
        "real_world_cropped_ocr": zenitsu_ocr,
        "synthetic_test_fixtures": yolo_syn,
        "regression_multi_vehicle_103026": reg_103026,
    }

    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

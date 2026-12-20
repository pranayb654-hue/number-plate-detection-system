from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np


BASE_DIR = Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

os.environ.setdefault("YOLO_CONFIG_DIR", str(BASE_DIR / ".yolo_cfg"))

from backend.evaluation.metrics import compute_detection_summary, match_detections


CURATED_YAML = BASE_DIR / "data" / "datasets" / "plate_yolo_curated" / "data.yaml"
HELD_OUT_TEST_DIR = BASE_DIR / "data" / "datasets" / "plate_yolo" / "test"
WEIGHTS_DIR = BASE_DIR / "backend" / "weights"
REPORT_PATH = BASE_DIR / "data" / "processed" / "yolo_training_report.json"


def _load_yolo_gt_boxes(label_path: Path, width: int, height: int) -> List[List[float]]:
    boxes: List[List[float]] = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        _, xc, yc, bw, bh = map(float, parts[:5])
        x1 = max(0.0, (xc - bw / 2.0) * width)
        y1 = max(0.0, (yc - bh / 2.0) * height)
        x2 = min(float(width), (xc + bw / 2.0) * width)
        y2 = min(float(height), (yc + bh / 2.0) * height)
        if x2 > x1 + 2.0 and y2 > y1 + 2.0:
            boxes.append([x1, y1, x2, y2])
    return boxes


def _evaluate_onnx_on_split(
    onnx_path: Path,
    images_dir: Path,
    labels_dir: Path,
    input_size: int = 640,
    conf_thresholds: Tuple[float, ...] = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45),
    iou_nms: float = 0.45,
) -> Dict[str, Any]:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name

    image_paths = sorted(images_dir.glob("*"))
    cached_outputs: List[Tuple[np.ndarray, np.ndarray, List[List[float]]]] = []
    latencies_ms: List[float] = []

    min_conf = min(conf_thresholds)
    for img_path in image_paths:
        im = cv2.imread(str(img_path))
        if im is None:
            continue
        h, w = im.shape[:2]
        gt_boxes = _load_yolo_gt_boxes(labels_dir / f"{img_path.stem}.txt", w, h)

        # Letterbox resize to input_size x input_size
        scale = min(input_size / float(w), input_size / float(h))
        nw, nh = int(round(w * scale)), int(round(h * scale))
        pad_x = (input_size - nw) / 2.0
        pad_y = (input_size - nh) / 2.0

        resized = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
        padded = np.full((input_size, input_size, 3), 114, dtype=np.uint8)
        top, left = int(round(pad_y - 0.1)), int(round(pad_x - 0.1))
        padded[top : top + nh, left : left + nw] = resized

        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(rgb, (2, 0, 1))[None, ...]

        t0 = time.perf_counter()
        raw_out = sess.run(None, {input_name: blob})[0]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        preds = np.squeeze(raw_out, axis=0)
        if preds.ndim == 2 and preds.shape[0] == 5 and preds.shape[1] != 5:
            preds = preds.T  # [N, 5]: xc, yc, bw, bh, score

        scores = preds[:, 4]
        mask = scores >= min_conf
        filtered = preds[mask]
        filtered_scores = scores[mask]

        if len(filtered) > 0:
            cx, cy, bw, bh = filtered[:, 0], filtered[:, 1], filtered[:, 2], filtered[:, 3]
            x1 = np.clip((cx - bw / 2.0 - left) / scale, 0.0, float(w))
            y1 = np.clip((cy - bh / 2.0 - top) / scale, 0.0, float(h))
            x2 = np.clip((cx + bw / 2.0 - left) / scale, 0.0, float(w))
            y2 = np.clip((cy + bh / 2.0 - top) / scale, 0.0, float(h))
            boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)
        else:
            boxes_xyxy = np.zeros((0, 4), dtype=np.float32)

        cached_outputs.append((boxes_xyxy, filtered_scores, gt_boxes))

    sweep: List[Dict[str, Any]] = []
    best_entry: Dict[str, Any] | None = None

    for conf_thr in conf_thresholds:
        tp_sum, fp_sum, fn_sum = 0, 0, 0
        ious_all: List[float] = []
        img_with_gt, img_hit = 0, 0

        for boxes_xyxy, scores, gt_boxes in cached_outputs:
            keep_mask = scores >= conf_thr
            cand_boxes = boxes_xyxy[keep_mask]
            cand_scores = scores[keep_mask]

            kept_boxes: List[List[float]] = []
            if len(cand_boxes) > 0:
                xywh = [
                    [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])]
                    for b in cand_boxes
                ]
                indices = cv2.dnn.NMSBoxes(xywh, cand_scores.tolist(), float(conf_thr), float(iou_nms))
                if len(indices) > 0:
                    flat = [int(i[0]) if isinstance(i, (list, tuple, np.ndarray)) else int(i) for i in indices]
                    kept_boxes = [cand_boxes[i].tolist() for i in flat]

            tp, fp, fn, matched_ious, _ = match_detections(kept_boxes, gt_boxes, iou_threshold=0.5)
            tp_sum += tp
            fp_sum += fp
            fn_sum += fn
            ious_all.extend(matched_ious)
            if gt_boxes:
                img_with_gt += 1
                if tp > 0:
                    img_hit += 1

        summary = compute_detection_summary(tp_sum, fp_sum, fn_sum, img_with_gt, img_hit, ious_all)
        entry = {"conf_threshold": conf_thr, **summary}
        sweep.append(entry)
        if best_entry is None or entry["f1_score"] > best_entry["f1_score"]:
            best_entry = entry

    return {
        "images_evaluated": len(cached_outputs),
        "avg_onnx_inference_ms": round(sum(latencies_ms) / max(1, len(latencies_ms)), 2),
        "best_operating_point": best_entry,
        "confidence_sweep": sweep,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune YOLO11n on license plates and export ONNX.")
    parser.add_argument("--base-model", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--export-imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()

    from ultralytics import YOLO

    if not CURATED_YAML.exists():
        raise FileNotFoundError(f"Curated dataset YAML missing: {CURATED_YAML}")

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    runs_project = BASE_DIR / "runs" / "detect"

    print(f"[Train] Loading pretrained base model {args.base_model} for plate fine-tuning...", flush=True)
    model = YOLO(args.base_model)
    t_start = time.perf_counter()

    results = model.train(
        data=str(CURATED_YAML),
        epochs=args.epochs,
        patience=6,
        imgsz=args.imgsz,
        batch=args.batch,
        cache="ram",
        device="cpu",
        workers=0,
        optimizer="AdamW",
        lr0=0.002,
        lrf=0.02,
        cos_lr=True,
        warmup_epochs=2.0,
        mosaic=1.0,
        close_mosaic=3,
        mixup=0.08,
        scale=0.60,
        degrees=6.0,
        shear=2.5,
        perspective=0.0005,
        hsv_h=0.015,
        hsv_s=0.55,
        hsv_v=0.40,
        fliplr=0.5,
        project=str(runs_project),
        name="bharat_plate_yolo11n",
        exist_ok=True,
        plots=True,
        verbose=True,
    )
    train_seconds = round(time.perf_counter() - t_start, 2)

    save_dir = Path(results.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    if not best_pt.exists():
        raise RuntimeError(f"Training completed without best.pt at {best_pt}")

    target_pt = WEIGHTS_DIR / "plate_detector.pt"
    shutil.copy2(best_pt, target_pt)

    best_model = YOLO(str(target_pt))
    val_metrics = best_model.val(
        data=str(CURATED_YAML),
        split="val",
        imgsz=args.export_imgsz,
        device="cpu",
        plots=False,
        verbose=False,
    )

    print(f"[Export] Exporting ONNX model at imgsz={args.export_imgsz}...", flush=True)
    exported_path = Path(
        best_model.export(
            format="onnx",
            imgsz=args.export_imgsz,
            opset=17,
            simplify=True,
            dynamic=False,
        )
    )
    target_onnx = WEIGHTS_DIR / "plate_detector.onnx"
    if exported_path.resolve() != target_onnx.resolve():
        shutil.copy2(exported_path, target_onnx)

    # Sweep confidence on curated real validation set with ONNX Runtime
    val_dir = BASE_DIR / "data" / "datasets" / "plate_yolo_curated" / "valid"
    onnx_val_eval = _evaluate_onnx_on_split(
        target_onnx,
        val_dir / "images",
        val_dir / "labels",
        input_size=args.export_imgsz,
        conf_thresholds=(0.18, 0.22, 0.25, 0.28, 0.32, 0.36, 0.42),
    )
    chosen_conf = float(onnx_val_eval["best_operating_point"]["conf_threshold"])

    # Evaluate on held-out 882-image keremberke/test split with ONNX Runtime at the tuned confidence
    onnx_test_eval = _evaluate_onnx_on_split(
        target_onnx,
        HELD_OUT_TEST_DIR / "images",
        HELD_OUT_TEST_DIR / "labels",
        input_size=args.export_imgsz,
        conf_thresholds=(chosen_conf,),
    )

    report = {
        "model_architecture": "YOLO11n fine-tuned single-class license_plate",
        "base_weights": args.base_model,
        "dataset": "keremberke/license-plate-object-detection (CC BY 4.0) curated + Indian multi-vehicle augmentation",
        "training_config": {
            "epochs": args.epochs,
            "train_imgsz": args.imgsz,
            "inference_onnx_imgsz": args.export_imgsz,
            "batch": args.batch,
            "optimizer": "AdamW",
            "cos_lr": True,
            "train_duration_seconds": train_seconds,
        },
        "weights": {
            "pytorch_path": str(target_pt.relative_to(BASE_DIR)).replace("\\", "/"),
            "onnx_path": str(target_onnx.relative_to(BASE_DIR)).replace("\\", "/"),
            "onnx_size_mb": round(target_onnx.stat().st_size / (1024 * 1024), 2),
        },
        "ultralytics_val_metrics": {
            "precision": round(float(val_metrics.box.mp), 4),
            "recall": round(float(val_metrics.box.mr), 4),
            "mAP50": round(float(val_metrics.box.map50), 4),
            "mAP50_95": round(float(val_metrics.box.map), 4),
        },
        "onnx_validation_threshold_tuning": onnx_val_eval,
        "held_out_test_882_evaluation": onnx_test_eval["best_operating_point"],
        "held_out_test_avg_onnx_ms": onnx_test_eval["avg_onnx_inference_ms"],
        "recommended_conf_threshold": chosen_conf,
        "recommended_nms_iou": 0.45,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

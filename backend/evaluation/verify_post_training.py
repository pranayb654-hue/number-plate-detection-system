from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

os.environ.setdefault("YOLO_CONFIG_DIR", str(BASE_DIR / ".yolo_cfg"))

from backend.detection.contour_detector import OpenCVContourPlateDetector
from backend.detection.plate_geometry import (
    compute_overlap_or_containment,
    evaluate_plate_candidate_texture,
)
from backend.detection.yolo_detector import YOLOPlateDetector
from backend.evaluation.metrics import (
    compute_bbox_iou,
    compute_detection_summary,
    match_detections,
)
from backend.preprocessing.pipeline import load_image_from_bytes


CURATED_DIR = BASE_DIR / "data" / "datasets" / "plate_yolo_curated"
HELD_OUT_TEST_DIR = BASE_DIR / "data" / "datasets" / "plate_yolo" / "test"
DATACLUSTER_MANIFEST = BASE_DIR / "data" / "annotations" / "datacluster_manifest.json"
REGRESSION_IMG = BASE_DIR / "data" / "test" / "regression" / "Screenshot 2026-12-20 103026.png"
WEIGHTS_DIR = BASE_DIR / "backend" / "weights"
PROCESSED_DIR = BASE_DIR / "data" / "processed"


def _dhash(img_bgr: np.ndarray, hash_size: int = 8) -> int:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    val = 0
    for bit in diff.flatten():
        val = (val << 1) | int(bool(bit))
    return val


def _hamming(h1: int, h2: int) -> int:
    return (h1 ^ h2).bit_count()


def audit_data_leakage() -> Dict[str, Any]:
    """Check exact MD5 and near-duplicate dHash leakage across train, valid, and held-out sets."""
    splits = {
        "curated_train": CURATED_DIR / "train" / "images",
        "curated_valid": CURATED_DIR / "valid" / "images",
        "held_out_test": HELD_OUT_TEST_DIR / "images",
        "held_out_datacluster": BASE_DIR / "data" / "raw" / "datacluster_sample" / "images",
    }
    hashes: Dict[str, Dict[str, Tuple[str, int, str]]] = {}

    for split_name, folder in splits.items():
        md5_map: Dict[str, Tuple[str, int, str]] = {}
        if folder.exists():
            for p in sorted(folder.glob("*")):
                if p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
                    continue
                raw = p.read_bytes()
                md5 = hashlib.md5(raw).hexdigest()
                arr = np.frombuffer(raw, dtype=np.uint8)
                im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                dh = _dhash(im) if im is not None else 0
                stem_norm = p.stem.replace("real_", "")
                md5_map[p.name] = (md5, dh, stem_norm)
        hashes[split_name] = md5_map

    def _pair_leak(s1: str, s2: str) -> Dict[str, Any]:
        d1, d2 = hashes[s1], hashes[s2]
        stems1 = {v[2] for v in d1.values()}
        stems2 = {v[2] for v in d2.values()}
        stem_overlap = len(stems1 & stems2)

        md5_1 = {v[0] for v in d1.values()}
        md5_2 = {v[0] for v in d2.values()}
        md5_overlap = len(md5_1 & md5_2)

        dh2 = [v[1] for v in d2.values()]
        near_dups = 0
        for _, dh1, _ in d1.values():
            if any(_hamming(dh1, h2) <= 2 for h2 in dh2):
                near_dups += 1
        return {
            "stem_overlap": stem_overlap,
            "exact_md5_overlap": md5_overlap,
            "near_duplicate_dhash_le_2": near_dups,
        }

    pairs = {
        "train_vs_valid": _pair_leak("curated_train", "curated_valid"),
        "train_vs_held_out_test": _pair_leak("curated_train", "held_out_test"),
        "valid_vs_held_out_test": _pair_leak("curated_valid", "held_out_test"),
        "train_vs_datacluster": _pair_leak("curated_train", "held_out_datacluster"),
        "valid_vs_datacluster": _pair_leak("curated_valid", "held_out_datacluster"),
    }
    return {
        "counts": {k: len(v) for k, v in hashes.items()},
        "pair_audit": pairs,
    }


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


def _run_onnx_raw(
    sess,
    input_size: int,
    image_bgr: np.ndarray,
    conf_thr: float = 0.05,
    nms_iou: float = 0.45,
) -> Tuple[List[List[float]], List[float], List[int], float]:
    input_name = sess.get_inputs()[0].name
    h, w = image_bgr.shape[:2]
    scale = min(input_size / float(w), input_size / float(h))
    nw, nh = int(round(w * scale)), int(round(h * scale))
    pad_x = (input_size - nw) / 2.0
    pad_y = (input_size - nh) / 2.0

    # Ultralytics LetterBox uses INTER_LINEAR consistently across PyTorch & ONNX exports
    resized = cv2.resize(image_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    padded = np.full((input_size, input_size, 3), 114, dtype=np.uint8)
    top = int(round(pad_y - 0.1))
    left = int(round(pad_x - 0.1))
    padded[top : top + nh, left : left + nw] = resized

    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    blob = np.transpose(rgb, (2, 0, 1))[None, ...]

    t0 = time.perf_counter()
    raw_out = sess.run(None, {input_name: blob})[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    preds = np.squeeze(raw_out, axis=0)
    if preds.ndim == 2 and preds.shape[0] == 5 and preds.shape[1] != 5:
        preds = preds.T

    scores = preds[:, 4]
    mask = scores >= conf_thr
    filtered = preds[mask]
    filtered_scores = scores[mask]

    if len(filtered) == 0:
        return [], [], [], elapsed_ms

    cx, cy, bw, bh = filtered[:, 0], filtered[:, 1], filtered[:, 2], filtered[:, 3]
    x1 = np.clip((cx - bw / 2.0 - left) / scale, 0.0, float(w))
    y1 = np.clip((cy - bh / 2.0 - top) / scale, 0.0, float(h))
    x2 = np.clip((cx + bw / 2.0 - left) / scale, 0.0, float(w))
    y2 = np.clip((cy + bh / 2.0 - top) / scale, 0.0, float(h))
    boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)

    xywh = [[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])] for b in boxes_xyxy]
    indices = cv2.dnn.NMSBoxes(xywh, filtered_scores.tolist(), float(conf_thr), float(nms_iou))
    if len(indices) == 0:
        return [], [], [], elapsed_ms

    flat = [int(i[0]) if isinstance(i, (list, tuple, np.ndarray)) else int(i) for i in indices]
    kept_boxes = [boxes_xyxy[i].tolist() for i in flat]
    kept_scores = [float(filtered_scores[i]) for i in flat]
    kept_classes = [0 for _ in flat]
    return kept_boxes, kept_scores, kept_classes, elapsed_ms


def _compute_map_from_records(
    records: List[Tuple[List[List[float]], List[float], List[List[float]]]],
) -> Dict[str, float]:
    """
    Compute COCO-style 101-point interpolated AP@0.50 and AP@0.50:0.95 from cached per-image predictions & GT.
    """
    total_gt = sum(len(gt) for _, _, gt in records)
    if total_gt == 0:
        return {"mAP50": 0.0, "mAP50_95": 0.0}

    all_preds: List[Tuple[float, int, List[float]]] = []
    for img_idx, (pboxes, pscores, _) in enumerate(records):
        for box, score in zip(pboxes, pscores):
            all_preds.append((float(score), img_idx, box))
    all_preds.sort(key=lambda x: x[0], reverse=True)

    iou_thresholds = [0.5 + 0.05 * k for k in range(10)]
    aps: List[float] = []

    for iou_thr in iou_thresholds:
        used_gt = [set() for _ in records]
        tp = np.zeros(len(all_preds), dtype=np.float64)
        fp = np.zeros(len(all_preds), dtype=np.float64)

        for idx, (_score, img_idx, pbox) in enumerate(all_preds):
            gt_list = records[img_idx][2]
            best_iou = 0.0
            best_gi = -1
            for gi, gbox in enumerate(gt_list):
                if gi in used_gt[img_idx]:
                    continue
                iou = compute_bbox_iou(pbox, gbox)
                if iou > best_iou:
                    best_iou = iou
                    best_gi = gi
            if best_gi >= 0 and best_iou >= iou_thr:
                used_gt[img_idx].add(best_gi)
                tp[idx] = 1.0
            else:
                fp[idx] = 1.0

        tp_cum = np.cumsum(tp)
        fp_cum = np.cumsum(fp)
        recall = tp_cum / float(total_gt)
        precision = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)

        mrec = np.concatenate(([0.0], recall, [1.0]))
        mpre = np.concatenate(([1.0], precision, [0.0]))
        mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
        x = np.linspace(0, 1, 101)
        ap = float(np.trapezoid(np.interp(x, mrec, mpre), x))
        aps.append(ap)

    return {
        "mAP50": round(aps[0], 4),
        "mAP50_95": round(float(np.mean(aps)), 4),
    }


def benchmark_pytorch_vs_onnx(
    images_dir: Path,
    labels_dir: Path,
    pt_model,
    onnx_512_sess,
    onnx_640_sess,
    conf_eval: float = 0.28,
) -> Dict[str, Any]:
    """Compare PyTorch vs ONNX Runtime at BOTH 512px and 640px on identical validation images."""
    img_paths = sorted(images_dir.glob("*"))

    def _run_pt(imgsz: int) -> Tuple[List[Tuple[List[List[float]], List[float], List[int], List[List[float]]]], List[float]]:
        recs = []
        lats = []
        for p in img_paths:
            im = cv2.imread(str(p))
            if im is None:
                continue
            h, w = im.shape[:2]
            gt = _load_yolo_gt_boxes(labels_dir / f"{p.stem}.txt", w, h)
            t0 = time.perf_counter()
            res = pt_model.predict(im, imgsz=imgsz, conf=0.05, iou=0.45, device="cpu", verbose=False)[0]
            lats.append((time.perf_counter() - t0) * 1000.0)
            boxes = res.boxes.xyxy.cpu().numpy().tolist() if res.boxes is not None and len(res.boxes) else []
            scores = res.boxes.conf.cpu().numpy().tolist() if res.boxes is not None and len(res.boxes) else []
            classes = [int(c) for c in res.boxes.cls.cpu().numpy().tolist()] if res.boxes is not None and len(res.boxes) else []
            recs.append((boxes, scores, classes, gt))
        return recs, lats

    def _run_ox(sess, imgsz: int):
        recs = []
        lats = []
        for p in img_paths:
            im = cv2.imread(str(p))
            if im is None:
                continue
            h, w = im.shape[:2]
            gt = _load_yolo_gt_boxes(labels_dir / f"{p.stem}.txt", w, h)
            boxes, scores, classes, ms = _run_onnx_raw(sess, imgsz, im, conf_thr=0.05, nms_iou=0.45)
            lats.append(ms)
            recs.append((boxes, scores, classes, gt))
        return recs, lats

    pt512, lat_pt512 = _run_pt(512)
    ox512, lat_ox512 = _run_ox(onnx_512_sess, 512)
    pt640, lat_pt640 = _run_pt(640)
    ox640, lat_ox640 = _run_ox(onnx_640_sess, 640)

    def _metrics(recs, lats) -> Dict[str, Any]:
        ap = _compute_map_from_records([(b, s, g) for b, s, _, g in recs])
        tp_s, fp_s, fn_s = 0, 0, 0
        ious_all = []
        img_gt, img_hit = 0, 0
        for b, s, _, g in recs:
            fb = [box for box, sc in zip(b, s) if sc >= conf_eval]
            tp, fp, fn, mious, _ = match_detections(fb, g, iou_threshold=0.5)
            tp_s += tp
            fp_s += fp
            fn_s += fn
            ious_all.extend(mious)
            if g:
                img_gt += 1
                if tp > 0:
                    img_hit += 1
        det = compute_detection_summary(tp_s, fp_s, fn_s, img_gt, img_hit, ious_all)
        return {
            **det,
            **ap,
            "avg_latency_ms": round(float(np.mean(lats)), 2),
            "p95_latency_ms": round(float(np.percentile(lats, 95)), 2),
        }

    def _parity(pt_recs, ox_recs) -> Dict[str, Any]:
        count_exact = 0
        box_ious: List[float] = []
        coord_diffs: List[float] = []
        conf_diffs: List[float] = []
        class_mismatches = 0

        for (pb, ps, pc, _), (ob, os_, oc, _) in zip(pt_recs, ox_recs):
            pb_f = [(b, s, c) for b, s, c in zip(pb, ps, pc) if s >= conf_eval]
            ob_f = [(b, s, c) for b, s, c in zip(ob, os_, oc) if s >= conf_eval]
            if len(pb_f) == len(ob_f):
                count_exact += 1
            for p_box, p_s, p_c in pb_f:
                best_iou, best_j = 0.0, -1
                for j, (o_box, _o_s, _o_c) in enumerate(ob_f):
                    iou = compute_bbox_iou(p_box, o_box)
                    if iou > best_iou:
                        best_iou = iou
                        best_j = j
                if best_j >= 0:
                    o_box, o_s, o_c = ob_f[best_j]
                    box_ious.append(best_iou)
                    coord_diffs.extend([abs(p_box[k] - o_box[k]) for k in range(4)])
                    conf_diffs.append(abs(p_s - o_s))
                    if p_c != o_c:
                        class_mismatches += 1
        return {
            "exact_count_match_rate": round(count_exact / max(1, len(pt_recs)), 4),
            "matched_pairs": len(box_ious),
            "mean_pt_vs_onnx_iou": round(float(np.mean(box_ious)) if box_ious else 0.0, 4),
            "mean_coord_diff_px": round(float(np.mean(coord_diffs)) if coord_diffs else 0.0, 3),
            "max_coord_diff_px": round(float(np.max(coord_diffs)) if coord_diffs else 0.0, 3),
            "mean_conf_diff": round(float(np.mean(conf_diffs)) if conf_diffs else 0.0, 5),
            "max_conf_diff": round(float(np.max(conf_diffs)) if conf_diffs else 0.0, 5),
            "class_mismatches": class_mismatches,
        }

    return {
        "pytorch_512": _metrics(pt512, lat_pt512),
        "onnx_512": _metrics(ox512, lat_ox512),
        "pytorch_640": _metrics(pt640, lat_pt640),
        "onnx_640": _metrics(ox640, lat_ox640),
        "parity_512": _parity(pt512, ox512),
        "parity_640": _parity(pt640, ox640),
    }


def evaluate_filtering_ablation_on_valid(
    sess,
    input_size: int,
    images_dir: Path,
    labels_dir: Path,
    conf_thr: float,
) -> Dict[str, Any]:
    """Check whether plate_geometry texture filters drop genuine plates vs rejecting FPs on validation data."""
    img_paths = sorted(images_dir.glob("*"))

    raw_tp = raw_fp = raw_fn = 0
    flt_tp = flt_fp = flt_fn = 0
    suppressed_tps = 0
    suppressed_fps = 0
    img_gt = img_hit_raw = img_hit_flt = 0

    for p in img_paths:
        im = cv2.imread(str(p))
        if im is None:
            continue
        h, w = im.shape[:2]
        img_area = float(max(1, h * w))
        gt = _load_yolo_gt_boxes(labels_dir / f"{p.stem}.txt", w, h)
        boxes, scores, _, _ = _run_onnx_raw(sess, input_size, im, conf_thr=conf_thr, nms_iou=0.45)

        kept_filtered = []
        rejected = []
        for box, score in zip(boxes, scores):
            x1, y1, x2, y2 = [int(round(v)) for v in box]
            bw, bh = x2 - x1, y2 - y1
            ar = bw / float(max(1, bh))
            area_ratio = (bw * bh) / img_area
            drop = False
            if bw < 12 or bh < 6 or not (0.72 <= ar <= 6.8) or not (0.00015 <= area_ratio <= 0.55):
                drop = True
            else:
                crop = im[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]
                tex = evaluate_plate_candidate_texture(crop)
                if (tex["is_likely_taillight"] and score < 0.55) or (tex["is_likely_uniform_bodywork"] and score < 0.52):
                    drop = True
            if drop:
                rejected.append(box)
            else:
                kept_filtered.append(box)

        tp_r, fp_r, fn_r, _, _ = match_detections(boxes, gt, iou_threshold=0.5)
        tp_f, fp_f, fn_f, _, _ = match_detections(kept_filtered, gt, iou_threshold=0.5)
        raw_tp += tp_r; raw_fp += fp_r; raw_fn += fn_r
        flt_tp += tp_f; flt_fp += fp_f; flt_fn += fn_f
        if gt:
            img_gt += 1
            if tp_r > 0: img_hit_raw += 1
            if tp_f > 0: img_hit_flt += 1

        for rbox in rejected:
            if any(compute_bbox_iou(rbox, g) >= 0.5 for g in gt):
                suppressed_tps += 1
            else:
                suppressed_fps += 1

    return {
        "raw_yolo": compute_detection_summary(raw_tp, raw_fp, raw_fn, img_gt, img_hit_raw, []),
        "filtered_yolo": compute_detection_summary(flt_tp, flt_fp, flt_fn, img_gt, img_hit_flt, []),
        "genuine_plates_suppressed_by_filter": suppressed_tps,
        "false_positives_suppressed_by_filter": suppressed_fps,
    }


def evaluate_held_out_test_once(
    onnx_path: Path,
    input_size: int,
    conf_thr: float,
) -> Dict[str, Any]:
    """Read-only final evaluation on held-out 882-image keremberke/test split."""
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    imgs = sorted((HELD_OUT_TEST_DIR / "images").glob("*"))
    lbl_dir = HELD_OUT_TEST_DIR / "labels"

    ap_records = []
    tp_s = fp_s = fn_s = 0
    ious_all = []
    lats = []
    img_gt = img_hit = 0

    for p in imgs:
        im = cv2.imread(str(p))
        if im is None:
            continue
        h, w = im.shape[:2]
        gt = _load_yolo_gt_boxes(lbl_dir / f"{p.stem}.txt", w, h)
        boxes_all, scores_all, _, ms = _run_onnx_raw(sess, input_size, im, conf_thr=0.05, nms_iou=0.45)
        lats.append(ms)
        ap_records.append((boxes_all, scores_all, gt))

        boxes_thr = [b for b, s in zip(boxes_all, scores_all) if s >= conf_thr]
        tp, fp, fn, mious, _ = match_detections(boxes_thr, gt, iou_threshold=0.5)
        tp_s += tp; fp_s += fp; fn_s += fn
        ious_all.extend(mious)
        if gt:
            img_gt += 1
            if tp > 0:
                img_hit += 1

    ap = _compute_map_from_records(ap_records)
    det = compute_detection_summary(tp_s, fp_s, fn_s, img_gt, img_hit, ious_all)
    return {
        "images_evaluated": len(lats),
        "conf_threshold": conf_thr,
        "input_size": input_size,
        **det,
        **ap,
        "avg_detection_latency_ms": round(float(np.mean(lats)), 2),
        "p95_detection_latency_ms": round(float(np.percentile(lats, 95)), 2),
    }


def compare_detectors_on_datacluster(yolo_det: YOLOPlateDetector, ocv_det: OpenCVContourPlateDetector) -> Dict[str, Any]:
    if not DATACLUSTER_MANIFEST.exists():
        return {"available": False}
    manifest = json.loads(DATACLUSTER_MANIFEST.read_text(encoding="utf-8"))
    out: Dict[str, Any] = {}

    for label, det in (("yolo_plate", yolo_det), ("opencv_contour", ocv_det)):
        tp_s = fp_s = fn_s = 0
        ious_all, lats = [], []
        img_gt = img_hit = 0
        for rec in manifest.get("records", []):
            p = BASE_DIR / rec["image_path"]
            if not p.exists():
                continue
            im, ex, _ = load_image_from_bytes(p.read_bytes())
            gt_boxes = [obj["bbox"] for obj in rec.get("objects", [])]
            t0 = time.perf_counter()
            res = det.detect(im, exif_transposed=ex, max_plates=8)
            lats.append((time.perf_counter() - t0) * 1000.0)
            pred_boxes = [list(c.bbox) for c in res.candidates]
            tp, fp, fn, mious, _ = match_detections(pred_boxes, gt_boxes, iou_threshold=0.5)
            tp_s += tp; fp_s += fp; fn_s += fn
            ious_all.extend(mious)
            if gt_boxes:
                img_gt += 1
                if tp > 0:
                    img_hit += 1
        out[label] = {
            **compute_detection_summary(tp_s, fp_s, fn_s, img_gt, img_hit, ious_all),
            "avg_latency_ms": round(float(np.mean(lats)), 2),
        }
    return out


def run_regression_screenshot_check(yolo_full: YOLOPlateDetector, yolo_tiled: YOLOPlateDetector, ocv_det: OpenCVContourPlateDetector) -> Dict[str, Any]:
    if not REGRESSION_IMG.exists():
        return {"available": False}
    im = cv2.imread(str(REGRESSION_IMG))
    assert im is not None

    t0 = time.perf_counter()
    res_ocv = ocv_det.detect(im, max_plates=8)
    ms_ocv = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    res_yfull = yolo_full.detect(im, max_plates=8)
    ms_yfull = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    res_ytiled = yolo_tiled.detect(im, max_plates=8)
    ms_ytiled = (time.perf_counter() - t0) * 1000.0

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    crops_dir = PROCESSED_DIR / "regression_crops"
    if crops_dir.exists():
        shutil.rmtree(crops_dir)
    crops_dir.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(PROCESSED_DIR / "regression_103026_opencv.jpg"), res_ocv.annotated_bgr)
    cv2.imwrite(str(PROCESSED_DIR / "regression_103026_yolo_full.jpg"), res_yfull.annotated_bgr)
    cv2.imwrite(str(PROCESSED_DIR / "regression_103026_yolo_tiled.jpg"), res_ytiled.annotated_bgr)

    # Create labeled side-by-side banner image
    h, w = im.shape[:2]
    pad_top = 34
    left_panel = cv2.copyMakeBorder(res_ocv.annotated_bgr, pad_top, 0, 0, 0, cv2.BORDER_CONSTANT, value=(20, 24, 34))
    right_panel = cv2.copyMakeBorder(res_ytiled.annotated_bgr, pad_top, 0, 0, 0, cv2.BORDER_CONSTANT, value=(14, 30, 24))
    cv2.putText(left_panel, f"OpenCV Contour ({len(res_ocv.candidates)} dets, {ms_ocv:.0f}ms)", (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (250, 204, 21), 2, cv2.LINE_AA)
    cv2.putText(right_panel, f"YOLO11n ONNX + Tiled NMS ({len(res_ytiled.candidates)} dets, {ms_ytiled:.0f}ms)", (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (52, 211, 153), 2, cv2.LINE_AA)
    banner = np.hstack([left_panel, right_panel])
    cv2.imwrite(str(PROCESSED_DIR / "regression_103026_comparison.jpg"), banner)

    for c in res_ytiled.candidates:
        cv2.imwrite(str(crops_dir / f"yolo_plate_{c.plate_id}.png"), c.cropped_bgr)

    return {
        "image": str(REGRESSION_IMG.relative_to(BASE_DIR)).replace("\\", "/"),
        "opencv_contour": {
            "count": len(res_ocv.candidates),
            "latency_ms": round(ms_ocv, 2),
            "detections": [{"id": c.plate_id, "bbox": list(c.bbox), "conf": c.confidence, "ar": c.aspect_ratio} for c in res_ocv.candidates],
        },
        "yolo_full": {
            "count": len(res_yfull.candidates),
            "latency_ms": round(ms_yfull, 2),
            "detections": [{"id": c.plate_id, "bbox": list(c.bbox), "conf": c.confidence, "ar": c.aspect_ratio} for c in res_yfull.candidates],
        },
        "yolo_tiled": {
            "count": len(res_ytiled.candidates),
            "latency_ms": round(ms_ytiled, 2),
            "detections": [{"id": c.plate_id, "bbox": list(c.bbox), "conf": c.confidence, "ar": c.aspect_ratio} for c in res_ytiled.candidates],
        },
    }


def main() -> None:
    import onnxruntime as ort
    from ultralytics import YOLO

    pt_path = WEIGHTS_DIR / "plate_detector.pt"
    onnx_640_path = WEIGHTS_DIR / "plate_detector_640.onnx"
    onnx_512_path = WEIGHTS_DIR / "plate_detector_512.onnx"
    primary_onnx = WEIGHTS_DIR / "plate_detector.onnx"

    if not pt_path.exists():
        raise FileNotFoundError(f"Trained PyTorch checkpoint missing: {pt_path}")

    pt_model = YOLO(str(pt_path))
    if not onnx_640_path.exists():
        if primary_onnx.exists():
            shutil.copy2(primary_onnx, onnx_640_path)
        else:
            p = Path(pt_model.export(format="onnx", imgsz=640, opset=17, simplify=True, dynamic=False))
            shutil.copy2(p, onnx_640_path)

    if not onnx_512_path.exists():
        p512 = Path(pt_model.export(format="onnx", imgsz=512, opset=17, simplify=True, dynamic=False))
        shutil.copy2(p512, onnx_512_path)

    print("[1/5] Auditing dataset splits for exact/near-duplicate leakage...", flush=True)
    leakage = audit_data_leakage()

    print("[2/5] Running PyTorch vs ONNX parity & resolution comparison (512px vs 640px) on pure-real valid...", flush=True)
    sess_512 = ort.InferenceSession(str(onnx_512_path), providers=["CPUExecutionProvider"])
    sess_640 = ort.InferenceSession(str(onnx_640_path), providers=["CPUExecutionProvider"])

    val_imgs = CURATED_DIR / "valid" / "images"
    val_lbls = CURATED_DIR / "valid" / "labels"

    train_rep = json.loads((PROCESSED_DIR / "yolo_training_report.json").read_text(encoding="utf-8")) if (PROCESSED_DIR / "yolo_training_report.json").exists() else {}
    chosen_conf = float(train_rep.get("recommended_conf_threshold", 0.28))

    b_comp = benchmark_pytorch_vs_onnx(val_imgs, val_lbls, pt_model, sess_512, sess_640, conf_eval=chosen_conf)

    # Pick winning ONNX resolution strictly from validation F1 / mAP50 (never held-out test!)
    score_512 = b_comp["onnx_512"]["f1_score"] + 0.5 * b_comp["onnx_512"]["mAP50"] + 0.25 * b_comp["onnx_512"]["mAP50_95"]
    score_640 = b_comp["onnx_640"]["f1_score"] + 0.5 * b_comp["onnx_640"]["mAP50"] + 0.25 * b_comp["onnx_640"]["mAP50_95"]
    if score_512 >= score_640:
        chosen_input_size = 512
        shutil.copy2(onnx_512_path, primary_onnx)
        chosen_sess = sess_512
    else:
        chosen_input_size = 640
        shutil.copy2(onnx_640_path, primary_onnx)
        chosen_sess = sess_640

    # Save active model inference config for runtime YOLOPlateDetector
    cfg_path = WEIGHTS_DIR / "yolo_config.json"
    cfg_path.write_text(
        json.dumps({"input_size": chosen_input_size, "conf_threshold": chosen_conf, "nms_iou": 0.45}, indent=2),
        encoding="utf-8",
    )

    print(f"[3/5] Running False Positive filtering ablation on validation data (chosen imgsz={chosen_input_size})...", flush=True)
    fp_ablation = evaluate_filtering_ablation_on_valid(chosen_sess, chosen_input_size, val_imgs, val_lbls, conf_thr=chosen_conf)

    print("[4/5] Evaluating locked ONNX model ONCE on held-out 882-image test & 47-image DataCluster Indian set...", flush=True)
    held_out_eval = evaluate_held_out_test_once(primary_onnx, chosen_input_size, conf_thr=chosen_conf)

    yolo_full = YOLOPlateDetector(onnx_path=primary_onnx, input_size=chosen_input_size, conf_threshold=chosen_conf, enable_tiling=False)
    yolo_tiled = YOLOPlateDetector(onnx_path=primary_onnx, input_size=chosen_input_size, conf_threshold=chosen_conf, enable_tiling=True)
    ocv_det = OpenCVContourPlateDetector()

    datacluster_cmp = compare_detectors_on_datacluster(yolo_tiled, ocv_det)

    print("[5/5] Running mandatory regression test on Screenshot 2026-12-20 103026.png...", flush=True)
    reg_res = run_regression_screenshot_check(yolo_full, yolo_tiled, ocv_det)

    full_report = {
        "leakage_audit": leakage,
        "selected_inference_config": {"input_size": chosen_input_size, "conf_threshold": chosen_conf, "nms_iou": 0.45},
        "section_B_pytorch_vs_onnx_validation": b_comp,
        "section_E_filtering_ablation_valid": fp_ablation,
        "section_A_held_out_test_882": held_out_eval,
        "section_A_datacluster_47_comparison": datacluster_cmp,
        "section_C_regression_103026": reg_res,
    }
    out_file = PROCESSED_DIR / "post_training_detection_verification.json"
    out_file.write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    print(json.dumps(full_report, indent=2))


if __name__ == "__main__":
    main()

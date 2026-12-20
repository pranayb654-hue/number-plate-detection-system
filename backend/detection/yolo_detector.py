from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from backend.detection.base import BasePlateDetector, DetectionResult, PlateCandidate
from backend.detection.plate_geometry import (
    compute_overlap_or_containment,
    evaluate_plate_candidate_texture,
    extract_controlled_plate_crop,
)
from backend.preprocessing.pipeline import preprocess_vehicle_image


BASE_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_ONNX_PATH = BASE_DIR / "backend" / "weights" / "plate_detector.onnx"
YOLO_CONFIG_PATH = BASE_DIR / "backend" / "weights" / "yolo_config.json"
TRAINING_REPORT_PATH = BASE_DIR / "data" / "processed" / "yolo_training_report.json"

_SESSION_LOCK = threading.Lock()
_SESSION_CACHE: Dict[str, object] = {}


def _load_default_inference_config() -> Tuple[int, float, float]:
    if YOLO_CONFIG_PATH.exists():
        try:
            data = json.loads(YOLO_CONFIG_PATH.read_text(encoding="utf-8"))
            imgsz = int(data.get("input_size", 640))
            conf = max(0.20, min(0.50, float(data.get("conf_threshold", 0.28))))
            iou = max(0.30, min(0.70, float(data.get("nms_iou", 0.45))))
            return imgsz, conf, iou
        except (OSError, ValueError, TypeError):
            pass
    if TRAINING_REPORT_PATH.exists():
        try:
            data = json.loads(TRAINING_REPORT_PATH.read_text(encoding="utf-8"))
            val = float(data.get("recommended_conf_threshold", 0.28))
            return 640, max(0.22, min(0.45, val)), 0.45
        except (OSError, ValueError, TypeError):
            pass
    return 640, 0.28, 0.45


def _get_ort_session(onnx_path: Path):
    import onnxruntime as ort

    key = str(onnx_path.resolve())
    with _SESSION_LOCK:
        sess = _SESSION_CACHE.get(key)
        if sess is None:
            if not onnx_path.exists():
                raise FileNotFoundError(
                    f"Trained plate detector ONNX weights not found at '{onnx_path}'. "
                    "Run backend/training/train_yolo.py first."
                )
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
            _SESSION_CACHE[key] = sess
        return sess


class YOLOPlateDetector(BasePlateDetector):
    """
    Fine-tuned YOLO11n single-class license plate detector executing via ONNX Runtime
    with geometric, texture, and taillight/bodywork false-positive validation.
    """

    name = "yolo_plate"

    def __init__(
        self,
        onnx_path: Path | str | None = None,
        input_size: Optional[int] = None,
        conf_threshold: Optional[float] = None,
        nms_iou_threshold: Optional[float] = None,
        enable_tiling: bool = True,
    ) -> None:
        cfg_size, cfg_conf, cfg_iou = _load_default_inference_config()
        self.onnx_path = Path(onnx_path) if onnx_path else DEFAULT_ONNX_PATH
        self.input_size = input_size if input_size is not None else cfg_size
        self.conf_threshold = conf_threshold if conf_threshold is not None else cfg_conf
        self.nms_iou_threshold = nms_iou_threshold if nms_iou_threshold is not None else cfg_iou
        self.enable_tiling = enable_tiling

    def _infer_tile(
        self,
        tile_bgr: np.ndarray,
        offset_x: int,
        offset_y: int,
        conf_thr: float,
        full_w: Optional[int] = None,
    ) -> List[Tuple[int, int, int, int, float, str]]:
        sess = _get_ort_session(self.onnx_path)
        input_name = sess.get_inputs()[0].name

        h, w = tile_bgr.shape[:2]
        scale = min(self.input_size / float(w), self.input_size / float(h))
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        pad_x = (self.input_size - nw) / 2.0
        pad_y = (self.input_size - nh) / 2.0

        resized = cv2.resize(tile_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        padded = np.full((self.input_size, self.input_size, 3), 114, dtype=np.uint8)
        top = int(round(pad_y - 0.1))
        left = int(round(pad_x - 0.1))
        padded[top : top + nh, left : left + nw] = resized

        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(rgb, (2, 0, 1))[None, ...]

        raw_out = sess.run(None, {input_name: blob})[0]
        preds = np.squeeze(raw_out, axis=0)
        if preds.ndim == 2 and preds.shape[0] == 5 and preds.shape[1] != 5:
            preds = preds.T  # [N, 5]: xc, yc, bw, bh, conf

        scores = preds[:, 4]
        mask = scores >= conf_thr
        filtered = preds[mask]
        filtered_scores = scores[mask]

        results: List[Tuple[int, int, int, int, float, str]] = []
        is_tile = offset_x > 0 or (full_w is not None and (offset_x + w) < full_w)
        tag = "yolo11n_onnx_tile" if is_tile else "yolo11n_onnx_full"
        seam_margin = 8
        for row, score in zip(filtered, filtered_scores):
            cx, cy, bw, bh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            lx1 = float(np.clip((cx - bw / 2.0 - left) / scale, 0.0, float(w)))
            ly1 = float(np.clip((cy - bh / 2.0 - top) / scale, 0.0, float(h)))
            lx2 = float(np.clip((cx + bw / 2.0 - left) / scale, 0.0, float(w)))
            ly2 = float(np.clip((cy + bh / 2.0 - top) / scale, 0.0, float(h)))

            # Discard truncated half-plates touching internal tile cut seams (never real image borders)
            if is_tile:
                if offset_x > 0 and lx1 <= seam_margin:
                    continue
                if full_w is not None and (offset_x + w) < full_w and lx2 >= (w - seam_margin):
                    continue

            x1 = int(round(lx1)) + offset_x
            y1 = int(round(ly1)) + offset_y
            x2 = int(round(lx2)) + offset_x
            y2 = int(round(ly2)) + offset_y
            if x2 > x1 + 12 and y2 > y1 + 6:
                results.append((x1, y1, x2, y2, float(score), tag))
        return results

    def detect(
        self,
        image_bgr: np.ndarray,
        exif_transposed: bool = False,
        max_plates: int = 8,
    ) -> DetectionResult:
        pre = preprocess_vehicle_image(image_bgr, exif_transposed=exif_transposed, max_working_dim=1440)
        orig_h, orig_w = pre.original_bgr.shape[:2]

        # Run global inference across full image at tuned confidence threshold
        raw_detections = self._infer_tile(pre.original_bgr, 0, 0, self.conf_threshold, full_w=orig_w)

        # Horizontal zoomed tiles ONLY for wide landscape multi-vehicle scenes (w / h >= 1.45)
        # Uses 56% width tiles with internal seam-clipping guard so small side plates gain zoom while central plates stay intact in full pass
        if self.enable_tiling and (orig_w / float(max(1, orig_h)) >= 1.45 and orig_w >= 480):
            tile_w = int(round(orig_w * 0.56))
            y_start = int(round(orig_h * 0.08))
            left_tile = pre.original_bgr[y_start:, 0:tile_w]
            right_x = orig_w - tile_w
            right_tile = pre.original_bgr[y_start:, right_x:orig_w]
            raw_detections.extend(self._infer_tile(left_tile, 0, y_start, self.conf_threshold, full_w=orig_w))
            raw_detections.extend(self._infer_tile(right_tile, right_x, y_start, self.conf_threshold, full_w=orig_w))

        # Validate geometry + visual plate texture before global NMS
        validated: List[Tuple[Tuple[int, int, int, int], float, str, Dict]] = []
        img_area = float(max(1, orig_w * orig_h))

        for x1, y1, x2, y2, score, strategy in raw_detections:
            bw = x2 - x1
            bh = y2 - y1
            if bw < 12 or bh < 6 or score < self.conf_threshold:
                continue
            ar = bw / float(max(1, bh))
            area_ratio = (bw * bh) / img_area
            if not (0.72 <= ar <= 6.8) or not (0.00015 <= area_ratio <= 0.55):
                continue

            crop_preview = pre.original_bgr[max(0, y1) : min(orig_h, y2), max(0, x1) : min(orig_w, x2)]
            tex = evaluate_plate_candidate_texture(crop_preview)

            # Reject red taillights and blank uniform bodywork ONLY when model confidence is low/uncertain
            if tex["is_likely_taillight"] and score < 0.55:
                continue
            if tex["is_likely_uniform_bodywork"] and score < 0.52:
                continue

            validated.append(((x1, y1, x2, y2), float(score), strategy, tex))

        # Sort by raw YOLO confidence descending before NMS + containment suppression
        validated.sort(key=lambda item: item[1], reverse=True)
        kept: List[Tuple[Tuple[int, int, int, int], float, str, Dict]] = []

        for item in validated:
            box, score, strategy, tex = item
            is_dup = False
            for kbox, _, _, _ in kept:
                iou, contain = compute_overlap_or_containment(box, kbox)
                if iou > self.nms_iou_threshold or contain > 0.72:
                    is_dup = True
                    break
            if not is_dup:
                kept.append(item)
            if len(kept) >= max_plates:
                break

        # Consistent deterministic spatial sort: top-to-bottom row bands, left-to-right within each band
        band_h = max(36, int(round(orig_h * 0.14)))
        kept.sort(key=lambda item: (item[0][1] // band_h, item[0][0]))

        annotated = pre.original_bgr.copy()
        candidates: List[PlateCandidate] = []

        for idx, (box, score, strategy, tex) in enumerate(kept, start=1):
            x1, y1, x2, y2 = box
            orig_crop, final_crop, did_warp, polygon, exp_box = extract_controlled_plate_crop(
                pre.original_bgr,
                x1,
                y1,
                x2,
                y2,
                pad_x_ratio=0.06,
                pad_y_ratio=0.10,
            )
            ex1, ey1, ex2, ey2 = exp_box
            ew = max(1, ex2 - ex1)
            eh = max(1, ey2 - ey1)

            candidates.append(
                PlateCandidate(
                    plate_id=idx,
                    bbox=(ex1, ey1, ex2, ey2),
                    polygon=polygon,
                    confidence=round(min(0.999, max(0.01, score)), 4),
                    aspect_ratio=round(ew / float(eh), 3),
                    area_ratio=round((ew * eh) / img_area, 5),
                    edge_density=float(tex["edge_density"]),
                    character_component_count=int(tex["char_component_count"]),
                    strategy=strategy,
                    perspective_corrected=did_warp,
                    cropped_bgr=final_crop,
                    original_cropped_bgr=orig_crop,
                    score_breakdown={
                        "yolo_conf": round(float(score), 3),
                        "texture_score": round(float(tex["texture_score"]), 3),
                        "edge_density": round(float(tex["edge_density"]), 3),
                        "red_dominance": round(float(tex["red_dominance_ratio"]), 3),
                    },
                )
            )

            cv2.rectangle(annotated, (ex1, ey1), (ex2, ey2), (16, 185, 129), 2)
            label = f"#{idx} YOLO {score * 100:.0f}%"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
            ly1 = max(0, ey1 - th - 10)
            cv2.rectangle(annotated, (ex1, ly1), (min(orig_w, ex1 + tw + 10), ey1), (16, 185, 129), -1)
            cv2.putText(
                annotated,
                label,
                (ex1 + 5, max(th + 2, ey1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (8, 22, 16),
                2,
                cv2.LINE_AA,
            )

        return DetectionResult(
            detector_name=self.name,
            candidates=candidates,
            annotated_bgr=annotated,
            preprocessed=pre,
        )

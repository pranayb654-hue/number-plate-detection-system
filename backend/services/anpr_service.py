from __future__ import annotations

import logging
import re
import threading
import time
from typing import Any, Dict, List, Optional

from backend.config import settings
from backend.detection.registry import get_detector
from backend.models.schemas import (
    BatchDetectResponseSchema,
    BatchItemResultSchema,
    CompareDetectorsResponseSchema,
    DetectResponseSchema,
    DetectedPlateSchema,
    DirectOCRResponseSchema,
    ImageQualitySchema,
    OCRVariantCandidateSchema,
    PlateValidationSchema,
    PreprocessingPreviewsSchema,
    PreprocessWorkspaceResponseSchema,
    SessionStatsSchema,
    UncertainCharacterSchema,
)
from backend.ocr.tesseract_ocr import PlateOCRResult, recognize_plate_text
from backend.preprocessing.pipeline import (
    InvalidImageError,
    encode_image_base64,
    load_image_from_bytes,
    preprocess_vehicle_image,
    resize_aspect_ratio,
)
from backend.validation.indian_plates import PlateValidationResult


logger = logging.getLogger("anpr.service")


class SessionTelemetry:
    """Thread-safe in-memory session metrics (no images or plate strings stored)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self.images_processed: int = 0
            self.plates_detected: int = 0
            self.successful_ocr_extractions: int = 0
            self.uncertain_ocr_extractions: int = 0
            self.ocr_failure_count: int = 0
            self.no_plate_detected_count: int = 0
            self.invalid_upload_count: int = 0
            self.total_time_ms: float = 0.0
            self.confidences: List[float] = []
            self.recent_latency: List[Dict[str, Any]] = []

    def record_invalid(self) -> None:
        with self._lock:
            self.invalid_upload_count += 1

    def record_result(self, response: DetectResponseSchema) -> None:
        with self._lock:
            self.images_processed += 1
            self.plates_detected += response.num_plates_detected
            self.total_time_ms += response.processing_time_ms

            if response.detection_status == "no_plate_detected":
                self.no_plate_detected_count += 1
            elif response.detection_status == "detected":
                self.successful_ocr_extractions += 1
            elif response.detection_status == "detected_ocr_uncertain":
                self.uncertain_ocr_extractions += 1
            elif response.detection_status == "ocr_failed":
                self.ocr_failure_count += 1

            for plate in response.plates:
                if plate.ocr_confidence > 0:
                    self.confidences.append(plate.ocr_confidence)

            self.recent_latency.append(
                {
                    "index": self.images_processed,
                    "latency_ms": round(response.processing_time_ms, 2),
                    "plates": response.num_plates_detected,
                    "status": response.detection_status,
                }
            )
            if len(self.recent_latency) > 30:
                self.recent_latency = self.recent_latency[-30:]

    def snapshot(self) -> SessionStatsSchema:
        with self._lock:
            avg_ms = (
                round(self.total_time_ms / self.images_processed, 2)
                if self.images_processed > 0
                else 0.0
            )
            buckets = [
                {"range": "0-25%", "count": 0},
                {"range": "25-50%", "count": 0},
                {"range": "50-75%", "count": 0},
                {"range": "75-90%", "count": 0},
                {"range": "90-100%", "count": 0},
            ]
            for c in self.confidences:
                if c < 25:
                    buckets[0]["count"] += 1
                elif c < 50:
                    buckets[1]["count"] += 1
                elif c < 75:
                    buckets[2]["count"] += 1
                elif c < 90:
                    buckets[3]["count"] += 1
                else:
                    buckets[4]["count"] += 1

            return SessionStatsSchema(
                images_processed=self.images_processed,
                plates_detected=self.plates_detected,
                successful_ocr_extractions=self.successful_ocr_extractions,
                uncertain_ocr_extractions=self.uncertain_ocr_extractions,
                ocr_failure_count=self.ocr_failure_count,
                no_plate_detected_count=self.no_plate_detected_count,
                invalid_upload_count=self.invalid_upload_count,
                average_processing_time_ms=avg_ms,
                outcome_breakdown={
                    "detected": self.successful_ocr_extractions,
                    "detected_ocr_uncertain": self.uncertain_ocr_extractions,
                    "ocr_failed": self.ocr_failure_count,
                    "no_plate_detected": self.no_plate_detected_count,
                },
                confidence_distribution=buckets,
                recent_latency_ms=list(self.recent_latency),
                privacy_notice=(
                    "Uploaded images are processed strictly in memory and never stored permanently. "
                    "Recognized plate text is not persisted or logged."
                ),
            )


telemetry = SessionTelemetry()


def _map_validation(val: PlateValidationResult) -> PlateValidationSchema:
    return PlateValidationSchema(
        cleaned_text=val.cleaned_text,
        is_format_match=val.is_format_match,
        matched_format=val.matched_format,
        state_code=val.state_code,
        state_name=val.state_name,
        is_known_state_code=val.is_known_state_code,
        formatted_display=val.formatted_display,
        uncertain_characters=[
            UncertainCharacterSchema(
                index=u.index,
                observed=u.observed,
                expected_type=u.expected_type,
                suggested_alternatives=u.suggested_alternatives,
                reason=u.reason,
            )
            for u in val.uncertain_characters
        ],
        alternative_candidates=val.alternative_candidates,
        manual_review_required=val.manual_review_required,
        warnings=val.warnings,
        disclaimer=val.disclaimer,
    )


def _map_previews(pre) -> PreprocessingPreviewsSchema:
    orig_preview, _ = resize_aspect_ratio(pre.original_bgr, max_dim=1024)
    return PreprocessingPreviewsSchema(
        original_image=encode_image_base64(orig_preview, ext=".jpg", quality=86),
        grayscale_image=encode_image_base64(pre.grayscale, ext=".jpg", quality=82),
        noise_reduced_image=encode_image_base64(pre.noise_reduced, ext=".jpg", quality=82),
        clahe_image=encode_image_base64(pre.clahe_enhanced, ext=".jpg", quality=82),
        edge_detected_image=encode_image_base64(pre.edges_canny, ext=".png"),
        otsu_threshold_image=encode_image_base64(pre.otsu_threshold, ext=".png"),
        adaptive_threshold_image=encode_image_base64(pre.adaptive_threshold, ext=".png"),
        morphological_image=encode_image_base64(pre.morphological_closed, ext=".png"),
    )


def _map_quality(q) -> ImageQualitySchema:
    return ImageQualitySchema(
        width=q.width,
        height=q.height,
        mean_brightness=q.mean_brightness,
        contrast_std=q.contrast_std,
        laplacian_sharpness=q.laplacian_sharpness,
        is_dark=q.is_dark,
        is_bright=q.is_bright,
        is_low_contrast=q.is_low_contrast,
        is_blurry=q.is_blurry,
        exif_transposed=q.exif_transposed,
        adaptive_decisions=q.adaptive_decisions,
    )


def run_detection_pipeline(
    image_bytes: bytes,
    filename: str = "upload.jpg",
    detector_name: str = "yolo_plate",
    max_plates: int = 8,
    record_stats: bool = True,
) -> DetectResponseSchema:
    start = time.perf_counter()
    try:
        image_bgr, exif_transposed, _fmt = load_image_from_bytes(image_bytes)
    except InvalidImageError:
        if record_stats:
            telemetry.record_invalid()
        raise

    detector = get_detector(detector_name)
    det_res = detector.detect(image_bgr, exif_transposed=exif_transposed, max_plates=max_plates)
    method_label = (
        "Fine-Tuned YOLO11n (ONNX Runtime CPU)"
        if detector_name == "yolo_plate"
        else "OpenCV Multi-Cue Contour Heuristic"
    )

    plates_out: List[DetectedPlateSchema] = []
    for cand in det_res.candidates:
        ocr_res: PlateOCRResult = recognize_plate_text(
            cand.cropped_bgr,
            aspect_ratio=cand.aspect_ratio,
        )
        variants = ocr_res.processed_variants or {}
        gray_plate = (
            variants["original_grayscale"]
            if "original_grayscale" in variants
            else variants.get("grayscale_upscaled")
        )
        thresh_plate = (
            variants["otsu_threshold"]
            if "otsu_threshold" in variants
            else variants.get("otsu_binary")
        )
        best_base_key = re.sub(r"(_wl|_L\d+)$", "", ocr_res.best_variant or "")
        final_ocr_img = variants.get(best_base_key)
        if final_ocr_img is None:
            final_ocr_img = thresh_plate

        raw_crop = cand.original_cropped_bgr if cand.original_cropped_bgr is not None else cand.cropped_bgr
        ocr_variant_b64 = {
            vname: encode_image_base64(vimg, ext=".png")
            for vname, vimg in variants.items()
        }

        plates_out.append(
            DetectedPlateSchema(
                plate_id=cand.plate_id,
                bbox=list(cand.bbox),
                polygon=cand.polygon,
                detection_confidence=round(cand.confidence * 100.0, 2),
                aspect_ratio=cand.aspect_ratio,
                area_ratio=cand.area_ratio,
                edge_density=cand.edge_density,
                character_component_count=cand.character_component_count,
                strategy=cand.strategy,
                detector_method=method_label,
                perspective_corrected=cand.perspective_corrected,
                score_breakdown=cand.score_breakdown,
                original_crop_image=encode_image_base64(raw_crop, ext=".png"),
                cropped_plate_image=encode_image_base64(cand.cropped_bgr, ext=".png"),
                grayscale_plate_image=encode_image_base64(gray_plate, ext=".png") if gray_plate is not None else "",
                threshold_plate_image=encode_image_base64(thresh_plate, ext=".png") if thresh_plate is not None else "",
                final_ocr_input_image=encode_image_base64(final_ocr_img, ext=".png") if final_ocr_img is not None else "",
                ocr_variants_images=ocr_variant_b64,
                ocr_status=ocr_res.status,
                raw_ocr_output=ocr_res.raw_text,
                normalized_ocr_output=ocr_res.normalized_text,
                ocr_confidence=ocr_res.confidence,
                word_confidences=ocr_res.word_confidences,
                char_confidences=ocr_res.char_confidences,
                best_variant=ocr_res.best_variant,
                best_psm=ocr_res.best_psm,
                ocr_engine=ocr_res.engine_info,
                ocr_candidates=[
                    OCRVariantCandidateSchema(
                        variant_name=c.variant_name,
                        psm=c.psm,
                        raw_text=c.raw_text,
                        normalized_text=c.normalized_text,
                        confidence=c.confidence,
                        composite_score=c.composite_score,
                        is_indian_format_match=c.is_indian_format_match,
                    )
                    for c in ocr_res.candidates
                ],
                validation=_map_validation(ocr_res.validation),
                error_message=ocr_res.error_message,
            )
        )

    if not plates_out:
        det_status = "no_plate_detected"
        status_label = "No Plate Detected"
        err_msg = f"No reliable license plate region detected using {method_label}."
    else:
        statuses = {p.ocr_status for p in plates_out}
        if "success" in statuses:
            det_status = "detected"
            status_label = "Successfully Detected"
            err_msg = None
        elif "uncertain" in statuses:
            det_status = "detected_ocr_uncertain"
            status_label = "Plate Detected — OCR Uncertain"
            err_msg = None
        else:
            det_status = "ocr_failed"
            status_label = "Plate Detected — OCR Failed"
            err_msg = plates_out[0].error_message or "Plate region localized, but OCR could not extract readable characters."

    orig_preview, _ = resize_aspect_ratio(det_res.preprocessed.original_bgr, max_dim=1280)
    annot_preview, _ = resize_aspect_ratio(det_res.annotated_bgr, max_dim=1280)
    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)

    response = DetectResponseSchema(
        filename=filename,
        detection_status=det_status,
        status_label=status_label,
        detector_used=det_res.detector_name,
        num_plates_detected=len(plates_out),
        processing_time_ms=elapsed_ms,
        image_quality=_map_quality(det_res.preprocessed.quality),
        original_image=encode_image_base64(orig_preview, ext=".jpg", quality=86),
        annotated_image=encode_image_base64(annot_preview, ext=".jpg", quality=88),
        preprocessing_previews=_map_previews(det_res.preprocessed),
        plates=plates_out,
        error_message=err_msg,
    )

    if record_stats:
        telemetry.record_result(response)

    if settings.LOG_PLATE_TEXT:
        logger.info("Processed %s -> %s (%d plates)", filename, det_status, len(plates_out))

    return response


def run_batch_pipeline(
    files: List[tuple[str, bytes]],
    detector_name: str = "yolo_plate",
) -> BatchDetectResponseSchema:
    batch_start = time.perf_counter()
    items: List[BatchItemResultSchema] = []
    processed_ok = 0
    failed_files = 0
    total_plates = 0

    for filename, payload in files:
        item_start = time.perf_counter()
        try:
            res = run_detection_pipeline(payload, filename=filename, detector_name=detector_name, record_stats=True)
            processed_ok += 1
            total_plates += res.num_plates_detected
            primary = (
                max(
                    res.plates,
                    key=lambda p: (
                        int(p.validation.is_format_match),
                        len(p.normalized_ocr_output) >= 8,
                        p.ocr_confidence,
                        p.detection_confidence,
                    ),
                )
                if res.plates
                else None
            )
            items.append(
                BatchItemResultSchema(
                    filename=filename,
                    detection_status=res.detection_status,
                    status_label=res.status_label,
                    num_plates_detected=res.num_plates_detected,
                    primary_plate_text=primary.normalized_ocr_output if primary else "",
                    ocr_confidence=primary.ocr_confidence if primary else 0.0,
                    detection_confidence=primary.detection_confidence if primary else 0.0,
                    is_indian_format_match=primary.validation.is_format_match if primary else False,
                    state_code=primary.validation.state_code if primary else None,
                    processing_time_ms=res.processing_time_ms,
                    error_message=res.error_message,
                    plates=res.plates,
                    annotated_image=res.annotated_image,
                )
            )
        except InvalidImageError as exc:
            failed_files += 1
            items.append(
                BatchItemResultSchema(
                    filename=filename,
                    detection_status="invalid_image",
                    status_label="Invalid Image",
                    num_plates_detected=0,
                    primary_plate_text="",
                    ocr_confidence=0.0,
                    detection_confidence=0.0,
                    is_indian_format_match=False,
                    state_code=None,
                    processing_time_ms=round((time.perf_counter() - item_start) * 1000.0, 2),
                    error_message=str(exc),
                )
            )

    total_ms = round((time.perf_counter() - batch_start) * 1000.0, 2)
    return BatchDetectResponseSchema(
        total_files=len(files),
        processed_files=processed_ok,
        failed_files=failed_files,
        total_plates_detected=total_plates,
        total_processing_time_ms=total_ms,
        items=items,
    )


def run_preprocess_workspace(image_bytes: bytes, filename: str = "upload.jpg") -> PreprocessWorkspaceResponseSchema:
    start = time.perf_counter()
    image_bgr, exif_transposed, _ = load_image_from_bytes(image_bytes)
    pre = preprocess_vehicle_image(image_bgr, exif_transposed=exif_transposed)
    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
    return PreprocessWorkspaceResponseSchema(
        filename=filename,
        processing_time_ms=elapsed_ms,
        contour_count=len(pre.contours),
        image_quality=_map_quality(pre.quality),
        previews=_map_previews(pre),
    )


def run_direct_ocr(image_bytes: bytes, filename: str = "plate.png") -> DirectOCRResponseSchema:
    start = time.perf_counter()
    image_bgr, _, _ = load_image_from_bytes(image_bytes)
    ocr_res = recognize_plate_text(image_bgr)
    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)

    variant_images = {
        name: encode_image_base64(img, ext=".png")
        for name, img in (ocr_res.processed_variants or {}).items()
    }
    return DirectOCRResponseSchema(
        filename=filename,
        processing_time_ms=elapsed_ms,
        ocr_status=ocr_res.status,
        raw_ocr_output=ocr_res.raw_text,
        normalized_ocr_output=ocr_res.normalized_text,
        ocr_confidence=ocr_res.confidence,
        word_confidences=ocr_res.word_confidences,
        char_confidences=ocr_res.char_confidences,
        best_variant=ocr_res.best_variant,
        best_psm=ocr_res.best_psm,
        ocr_engine=ocr_res.engine_info,
        ocr_candidates=[
            OCRVariantCandidateSchema(
                variant_name=c.variant_name,
                psm=c.psm,
                raw_text=c.raw_text,
                normalized_text=c.normalized_text,
                confidence=c.confidence,
                composite_score=c.composite_score,
                is_indian_format_match=c.is_indian_format_match,
            )
            for c in ocr_res.candidates
        ],
        validation=_map_validation(ocr_res.validation),
        variant_images=variant_images,
        error_message=ocr_res.error_message,
    )


def run_detector_comparison(
    image_bytes: bytes,
    filename: str = "upload.jpg",
    max_plates: int = 8,
) -> CompareDetectorsResponseSchema:
    """Compare Fine-Tuned YOLO11n ONNX vs OpenCV Contour detection side-by-side on the same image."""
    yolo_res = run_detection_pipeline(
        image_bytes,
        filename=filename,
        detector_name="yolo_plate",
        max_plates=max_plates,
        record_stats=False,
    )
    opencv_res = run_detection_pipeline(
        image_bytes,
        filename=filename,
        detector_name="opencv_contour",
        max_plates=max_plates,
        record_stats=False,
    )
    return CompareDetectorsResponseSchema(
        filename=filename,
        yolo_result=yolo_res,
        opencv_result=opencv_res,
        comparison_summary={
            "yolo_plates_detected": yolo_res.num_plates_detected,
            "opencv_plates_detected": opencv_res.num_plates_detected,
            "yolo_processing_time_ms": yolo_res.processing_time_ms,
            "opencv_processing_time_ms": opencv_res.processing_time_ms,
            "yolo_reliable_ocr_count": sum(1 for p in yolo_res.plates if p.ocr_status == "success"),
            "opencv_reliable_ocr_count": sum(1 for p in opencv_res.plates if p.ocr_status == "success"),
        },
    )

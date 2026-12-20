from __future__ import annotations

import json
from pathlib import Path
from typing import List

from fastapi import APIRouter, File, HTTPException, Query, UploadFile, status

from backend.config import BASE_DIR, settings
from backend.detection.registry import list_detectors
from backend.models.schemas import (
    BatchDetectResponseSchema,
    CompareDetectorsResponseSchema,
    DetectResponseSchema,
    DirectOCRResponseSchema,
    PreprocessWorkspaceResponseSchema,
    SessionStatsSchema,
)
from backend.ocr.tesseract_ocr import configure_pytesseract
from backend.preprocessing.pipeline import InvalidImageError
from backend.services.anpr_service import (
    run_batch_pipeline,
    run_detection_pipeline,
    run_detector_comparison,
    run_direct_ocr,
    run_preprocess_workspace,
    telemetry,
)


ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

router = APIRouter()


async def _read_and_validate_upload(upload: UploadFile) -> bytes:
    filename = upload.filename or "upload"
    ext = Path(filename).suffix.lower()
    if ext and ext not in ALLOWED_EXTENSIONS:
        telemetry.record_invalid()
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported file extension '{ext}'. Allowed: JPG, JPEG, PNG, WEBP.",
        )

    content = await upload.read()
    if not content:
        telemetry.record_invalid()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )
    if len(content) > settings.max_upload_bytes:
        telemetry.record_invalid()
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"File '{filename}' exceeds maximum allowed size of {settings.MAX_UPLOAD_MB} MB.",
        )
    return content


@router.get("/health")
def health_check() -> dict:
    tesseract_cmd = configure_pytesseract()
    tesseract_ok = False
    tesseract_version = None
    if tesseract_cmd:
        try:
            import pytesseract

            tesseract_version = str(pytesseract.get_tesseract_version())
            tesseract_ok = True
        except Exception:
            tesseract_ok = False

    onnx_weights = BASE_DIR / "backend" / "weights" / "plate_detector.onnx"
    yolo_onnx_ok = onnx_weights.exists()
    ort_providers: List[str] = []
    if yolo_onnx_ok:
        try:
            import onnxruntime as ort

            ort_providers = [p for p in ort.get_available_providers() if "CPU" in p] or ort.get_available_providers()
        except Exception:
            yolo_onnx_ok = False

    return {
        "status": "healthy" if (tesseract_ok and yolo_onnx_ok) else "degraded",
        "api": "online",
        "tesseract_available": tesseract_ok,
        "tesseract_version": tesseract_version,
        "yolo_onnx_available": yolo_onnx_ok,
        "onnx_providers": ort_providers,
        "detectors": list_detectors(),
        "default_detector": "yolo_plate",
        "store_uploads": settings.STORE_UPLOADS,
        "log_plate_text": settings.LOG_PLATE_TEXT,
    }


@router.get("/api/info")
def api_info() -> dict:
    tesseract_cmd = configure_pytesseract()
    return {
        "name": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "supported_formats": ["JPG", "JPEG", "PNG", "WEBP"],
        "max_upload_mb": settings.MAX_UPLOAD_MB,
        "max_batch_files": settings.MAX_BATCH_FILES,
        "detectors": list_detectors(),
        "default_detector": "yolo_plate",
        "ocr_engine": "Tesseract 5 LSTM (--oem 1 · raw word confidence)",
        "tesseract_configured": tesseract_cmd is not None,
        "supported_plate_formats": [
            "Standard Indian State/UT (SS DD LL DDDD)",
            "Bharat Series (YY BH DDDD LL)",
            "Legacy Indian State (SS DD DDDD)",
            "Diplomatic / UN (DDD CD/CC/UN DDDD)",
        ],
        "privacy": {
            "permanent_storage": settings.STORE_UPLOADS,
            "plate_text_logging": settings.LOG_PLATE_TEXT,
        },
    }


@router.post("/api/detect", response_model=DetectResponseSchema)
async def detect_plate(
    file: UploadFile = File(...),
    detector: str = Query(default="yolo_plate"),
    max_plates: int = Query(default=8, ge=1, le=12),
) -> DetectResponseSchema:
    payload = await _read_and_validate_upload(file)
    try:
        return run_detection_pipeline(
            payload,
            filename=file.filename or "upload.jpg",
            detector_name=detector,
            max_plates=max_plates,
            record_stats=True,
        )
    except InvalidImageError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/api/detect/compare", response_model=CompareDetectorsResponseSchema)
async def compare_detectors(
    file: UploadFile = File(...),
    max_plates: int = Query(default=8, ge=1, le=12),
) -> CompareDetectorsResponseSchema:
    payload = await _read_and_validate_upload(file)
    try:
        return run_detector_comparison(
            payload,
            filename=file.filename or "upload.jpg",
            max_plates=max_plates,
        )
    except InvalidImageError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/api/detect/batch", response_model=BatchDetectResponseSchema)
async def detect_plates_batch(
    files: List[UploadFile] = File(...),
    detector: str = Query(default="yolo_plate"),
) -> BatchDetectResponseSchema:
    if not files:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No files provided.")
    if len(files) > settings.MAX_BATCH_FILES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Maximum {settings.MAX_BATCH_FILES} files allowed per batch.",
        )

    validated_files: List[tuple[str, bytes]] = []
    for upload in files:
        filename = upload.filename or "upload.jpg"
        ext = Path(filename).suffix.lower()
        content = await upload.read()
        if ext and ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail=f"Unsupported extension '{ext}' in batch file '{filename}'.",
            )
        if len(content) > settings.max_upload_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"File '{filename}' exceeds {settings.MAX_UPLOAD_MB} MB limit.",
            )
        validated_files.append((filename, content))

    try:
        return run_batch_pipeline(validated_files, detector_name=detector)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/api/preprocess", response_model=PreprocessWorkspaceResponseSchema)
async def preprocess_image(file: UploadFile = File(...)) -> PreprocessWorkspaceResponseSchema:
    payload = await _read_and_validate_upload(file)
    try:
        return run_preprocess_workspace(payload, filename=file.filename or "upload.jpg")
    except InvalidImageError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/api/ocr", response_model=DirectOCRResponseSchema)
async def ocr_plate_crop(file: UploadFile = File(...)) -> DirectOCRResponseSchema:
    payload = await _read_and_validate_upload(file)
    try:
        return run_direct_ocr(payload, filename=file.filename or "plate.png")
    except InvalidImageError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.get("/api/session/stats", response_model=SessionStatsSchema)
def get_session_stats() -> SessionStatsSchema:
    return telemetry.snapshot()


@router.post("/api/session/reset", response_model=SessionStatsSchema)
def reset_session_stats() -> SessionStatsSchema:
    telemetry.reset()
    return telemetry.snapshot()


@router.get("/api/evaluation/report")
def get_evaluation_report() -> dict:
    report_path = BASE_DIR / "data" / "processed" / "evaluation_report.json"
    if not report_path.exists():
        return {
            "available": False,
            "message": "Evaluation report has not been generated yet. Run backend/evaluation/evaluate.py to compute metrics from ground-truth annotations.",
        }
    with report_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return {"available": True, **data}

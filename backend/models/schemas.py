from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class UncertainCharacterSchema(BaseModel):
    index: int
    observed: str
    expected_type: str
    suggested_alternatives: List[str]
    reason: str


class PlateValidationSchema(BaseModel):
    cleaned_text: str
    is_format_match: bool
    matched_format: Optional[str] = None
    state_code: Optional[str] = None
    state_name: Optional[str] = None
    is_known_state_code: bool
    formatted_display: Optional[str] = None
    uncertain_characters: List[UncertainCharacterSchema] = Field(default_factory=list)
    alternative_candidates: List[str] = Field(default_factory=list)
    manual_review_required: bool
    warnings: List[str] = Field(default_factory=list)
    disclaimer: str


class OCRVariantCandidateSchema(BaseModel):
    variant_name: str
    psm: int
    raw_text: str
    normalized_text: str
    confidence: float
    composite_score: float
    is_indian_format_match: bool


class DetectedPlateSchema(BaseModel):
    plate_id: int
    bbox: List[int]
    polygon: List[List[int]]
    detection_confidence: float
    aspect_ratio: float
    area_ratio: float
    edge_density: float
    character_component_count: int
    strategy: str
    detector_method: str = "Fine-Tuned YOLO11n (ONNX CPU)"
    perspective_corrected: bool
    score_breakdown: Dict[str, float]
    original_crop_image: str = ""
    cropped_plate_image: str
    grayscale_plate_image: str
    threshold_plate_image: str
    final_ocr_input_image: str
    ocr_variants_images: Dict[str, str] = Field(default_factory=dict)
    ocr_status: str
    raw_ocr_output: str
    normalized_ocr_output: str
    ocr_confidence: float
    word_confidences: List[Dict[str, Any]] = Field(default_factory=list)
    char_confidences: List[float] = Field(default_factory=list)
    best_variant: Optional[str] = None
    best_psm: Optional[int] = None
    ocr_engine: str
    ocr_candidates: List[OCRVariantCandidateSchema] = Field(default_factory=list)
    validation: PlateValidationSchema
    error_message: Optional[str] = None


class ImageQualitySchema(BaseModel):
    width: int
    height: int
    mean_brightness: float
    contrast_std: float
    laplacian_sharpness: float
    is_dark: bool
    is_bright: bool
    is_low_contrast: bool
    is_blurry: bool
    exif_transposed: bool
    adaptive_decisions: List[str] = Field(default_factory=list)


class PreprocessingPreviewsSchema(BaseModel):
    original_image: str
    grayscale_image: str
    noise_reduced_image: str
    clahe_image: str
    edge_detected_image: str
    otsu_threshold_image: str
    adaptive_threshold_image: str
    morphological_image: str


class DetectResponseSchema(BaseModel):
    filename: str
    detection_status: str
    status_label: str
    detector_used: str
    num_plates_detected: int
    processing_time_ms: float
    image_quality: ImageQualitySchema
    original_image: str
    annotated_image: str
    preprocessing_previews: PreprocessingPreviewsSchema
    plates: List[DetectedPlateSchema] = Field(default_factory=list)
    error_message: Optional[str] = None


class BatchItemResultSchema(BaseModel):
    filename: str
    detection_status: str
    status_label: str
    num_plates_detected: int
    primary_plate_text: str
    ocr_confidence: float
    detection_confidence: float
    is_indian_format_match: bool
    state_code: Optional[str] = None
    processing_time_ms: float
    error_message: Optional[str] = None
    plates: List[DetectedPlateSchema] = Field(default_factory=list)
    annotated_image: Optional[str] = None


class BatchDetectResponseSchema(BaseModel):
    total_files: int
    processed_files: int
    failed_files: int
    total_plates_detected: int
    total_processing_time_ms: float
    items: List[BatchItemResultSchema]


class PreprocessWorkspaceResponseSchema(BaseModel):
    filename: str
    processing_time_ms: float
    contour_count: int
    image_quality: ImageQualitySchema
    previews: PreprocessingPreviewsSchema


class DirectOCRResponseSchema(BaseModel):
    filename: str
    processing_time_ms: float
    ocr_status: str
    raw_ocr_output: str
    normalized_ocr_output: str
    ocr_confidence: float
    word_confidences: List[Dict[str, Any]]
    char_confidences: List[float]
    best_variant: Optional[str] = None
    best_psm: Optional[int] = None
    ocr_engine: str
    ocr_candidates: List[OCRVariantCandidateSchema]
    validation: PlateValidationSchema
    variant_images: Dict[str, str]
    error_message: Optional[str] = None


class SessionStatsSchema(BaseModel):
    images_processed: int
    plates_detected: int
    successful_ocr_extractions: int
    uncertain_ocr_extractions: int
    ocr_failure_count: int
    no_plate_detected_count: int
    invalid_upload_count: int
    average_processing_time_ms: float
    outcome_breakdown: Dict[str, int]
    confidence_distribution: List[Dict[str, Any]]
    recent_latency_ms: List[Dict[str, Any]]
    privacy_notice: str


class CompareDetectorsResponseSchema(BaseModel):
    filename: str
    yolo_result: DetectResponseSchema
    opencv_result: DetectResponseSchema
    comparison_summary: Dict[str, Any]

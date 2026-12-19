export interface UncertainCharacter {
  index: number;
  observed: string;
  expected_type: string;
  suggested_alternatives: string[];
  reason: string;
}

export interface PlateValidation {
  cleaned_text: string;
  is_format_match: boolean;
  matched_format: string | null;
  state_code: string | null;
  state_name: string | null;
  is_known_state_code: boolean;
  formatted_display: string | null;
  uncertain_characters: UncertainCharacter[];
  alternative_candidates: string[];
  manual_review_required: boolean;
  warnings: string[];
  disclaimer: string;
}

export interface OCRVariantCandidate {
  variant_name: string;
  psm: number;
  raw_text: string;
  normalized_text: string;
  confidence: number;
  composite_score: number;
  is_indian_format_match: boolean;
}

export interface WordConfidence {
  text: string;
  raw: string;
  confidence: number;
}

export interface DetectedPlate {
  plate_id: number;
  bbox: number[];
  polygon: number[][];
  detection_confidence: number;
  aspect_ratio: number;
  area_ratio: number;
  edge_density: number;
  character_component_count: number;
  strategy: string;
  perspective_corrected: boolean;
  score_breakdown: Record<string, number>;
  cropped_plate_image: string;
  grayscale_plate_image: string;
  threshold_plate_image: string;
  final_ocr_input_image: string;
  ocr_status: "success" | "uncertain" | "failed";
  raw_ocr_output: string;
  normalized_ocr_output: string;
  ocr_confidence: number;
  word_confidences: WordConfidence[];
  char_confidences: number[];
  best_variant: string | null;
  best_psm: number | null;
  ocr_engine: string;
  ocr_candidates: OCRVariantCandidate[];
  validation: PlateValidation;
  error_message: string | null;
}

export interface ImageQuality {
  width: number;
  height: number;
  mean_brightness: number;
  contrast_std: number;
  laplacian_sharpness: number;
  is_dark: boolean;
  is_bright: boolean;
  is_low_contrast: boolean;
  is_blurry: boolean;
  exif_transposed: boolean;
  adaptive_decisions: string[];
}

export interface PreprocessingPreviews {
  original_image: string;
  grayscale_image: string;
  noise_reduced_image: string;
  clahe_image: string;
  edge_detected_image: string;
  otsu_threshold_image: string;
  adaptive_threshold_image: string;
  morphological_image: string;
}

export type DetectionStatus =
  | "detected"
  | "detected_ocr_uncertain"
  | "no_plate_detected"
  | "ocr_failed"
  | "invalid_image";

export interface DetectResponse {
  filename: string;
  detection_status: DetectionStatus;
  status_label: string;
  detector_used: string;
  num_plates_detected: number;
  processing_time_ms: number;
  image_quality: ImageQuality;
  original_image: string;
  annotated_image: string;
  preprocessing_previews: PreprocessingPreviews;
  plates: DetectedPlate[];
  error_message: string | null;
}

export interface BatchItemResult {
  filename: string;
  detection_status: DetectionStatus;
  status_label: string;
  num_plates_detected: number;
  primary_plate_text: string;
  ocr_confidence: number;
  detection_confidence: number;
  is_indian_format_match: boolean;
  state_code: string | null;
  processing_time_ms: number;
  error_message: string | null;
  plates: DetectedPlate[];
  annotated_image: string | null;
}

export interface BatchDetectResponse {
  total_files: number;
  processed_files: number;
  failed_files: number;
  total_plates_detected: number;
  total_processing_time_ms: number;
  items: BatchItemResult[];
}

export interface PreprocessWorkspaceResponse {
  filename: string;
  processing_time_ms: number;
  contour_count: number;
  image_quality: ImageQuality;
  previews: PreprocessingPreviews;
}

export interface DirectOCRResponse {
  filename: string;
  processing_time_ms: number;
  ocr_status: "success" | "uncertain" | "failed";
  raw_ocr_output: string;
  normalized_ocr_output: string;
  ocr_confidence: number;
  word_confidences: WordConfidence[];
  char_confidences: number[];
  best_variant: string | null;
  best_psm: number | null;
  ocr_engine: string;
  ocr_candidates: OCRVariantCandidate[];
  validation: PlateValidation;
  variant_images: Record<string, string>;
  error_message: string | null;
}

export interface SessionStats {
  images_processed: number;
  plates_detected: number;
  successful_ocr_extractions: number;
  uncertain_ocr_extractions: number;
  ocr_failure_count: number;
  no_plate_detected_count: number;
  invalid_upload_count: number;
  average_processing_time_ms: number;
  outcome_breakdown: Record<string, number>;
  confidence_distribution: Array<{ range: string; count: number }>;
  recent_latency_ms: Array<{
    index: number;
    latency_ms: number;
    plates: number;
    status: string;
  }>;
  privacy_notice: string;
}

export interface HealthStatus {
  status: string;
  api: string;
  tesseract_available: boolean;
  tesseract_version: string | null;
  detectors: string[];
  store_uploads: boolean;
  log_plate_text: boolean;
}

export interface EvaluationDatasetBlock {
  available: boolean;
  dataset_name?: string;
  source?: string;
  url?: string;
  license?: string;
  is_synthetic?: boolean;
  total_images_evaluated?: number;
  failed_images?: number;
  iou_threshold?: number;
  average_processing_time_ms?: number;
  average_ocr_time_ms?: number;
  detection_metrics?: {
    true_positives: number;
    false_positives: number;
    false_negatives: number;
    precision: number;
    recall: number;
    f1_score: number;
    mean_iou: number;
    detection_success_rate: number;
  };
  ocr_end_to_end_metrics?: Record<string, number>;
  ocr_gt_crop_metrics?: Record<string, number>;
  ocr_metrics?: Record<string, number>;
  sample_predictions?: Array<Record<string, unknown>>;
}

export interface EvaluationReport {
  available: boolean;
  generated_at?: string;
  methodology?: {
    detector: string;
    ocr: string;
    disclaimer: string;
  };
  real_world_vehicle_detection?: EvaluationDatasetBlock;
  real_world_cropped_ocr?: EvaluationDatasetBlock;
  synthetic_test_fixtures?: EvaluationDatasetBlock;
  message?: string;
}

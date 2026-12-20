from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pytesseract
from pytesseract import Output, TesseractError

from backend.config import settings
from backend.preprocessing.pipeline import generate_plate_ocr_variants
from backend.validation.indian_plates import (
    INDIAN_STATE_CODES,
    PlateValidationResult,
    normalize_plate_text,
    validate_indian_plate,
)


def configure_pytesseract() -> Optional[str]:
    """Configure pytesseract executable path and return resolved binary path."""
    cmd = settings.resolved_tesseract_cmd
    if cmd:
        pytesseract.pytesseract.tesseract_cmd = cmd
    if settings.TESSDATA_PREFIX:
        os.environ["TESSDATA_PREFIX"] = settings.TESSDATA_PREFIX
    return cmd


@dataclass
class OCRVariantCandidate:
    variant_name: str
    psm: int
    raw_text: str
    normalized_text: str
    confidence: float
    word_confidences: List[Dict[str, object]]
    composite_score: float
    is_indian_format_match: bool


@dataclass
class PlateOCRResult:
    status: str  # "success" | "uncertain" | "failed"
    raw_text: str
    normalized_text: str
    confidence: float
    word_confidences: List[Dict[str, object]]
    char_confidences: List[float]
    best_variant: Optional[str]
    best_psm: Optional[int]
    engine_info: str
    candidates: List[OCRVariantCandidate] = field(default_factory=list)
    validation: Optional[PlateValidationResult] = None
    processed_variants: Dict[str, np.ndarray] = field(default_factory=dict)
    error_message: Optional[str] = None


def _run_tesseract_single(
    image: np.ndarray,
    psm: int,
    oem: int = 1,
    lang: str = "eng",
    use_whitelist: bool = False,
) -> Tuple[str, float, List[Dict[str, object]], List[float]]:
    """
    Execute Tesseract LSTM OCR on a preprocessed grayscale/binary plate image
    and extract raw text, weighted confidence, word-level, and approximate char-level confidences.
    Note: Tesseract 5 LSTM suppresses word confidence to 0 when tessedit_char_whitelist is forced,
    so primary passes omit the whitelist (relying on clean post-filtering) to preserve real confidence.
    """
    whitelist_flag = (
        "-c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 "
        if use_whitelist
        else ""
    )
    config = (
        f"--oem {oem} --psm {psm} --dpi 300 "
        f"{whitelist_flag}"
        "-c load_system_dawg=0 -c load_freq_dawg=0"
    )
    data = pytesseract.image_to_data(
        image,
        lang=lang,
        config=config,
        output_type=Output.DICT,
    )

    words: List[str] = []
    word_confs: List[Dict[str, object]] = []
    char_confs: List[float] = []
    weighted_sum = 0.0
    total_chars = 0

    n = len(data.get("text", []))
    for i in range(n):
        token_raw = (data["text"][i] or "").strip()
        conf_raw = data["conf"][i]
        try:
            conf_val = float(conf_raw)
        except (TypeError, ValueError):
            conf_val = -1.0

        token_clean = normalize_plate_text(token_raw)
        if not token_clean:
            continue

        words.append(token_raw)
        effective_conf = max(0.0, min(100.0, conf_val)) if conf_val >= 0 else 0.0
        word_confs.append({"text": token_clean, "raw": token_raw, "confidence": round(effective_conf, 2)})

        if conf_val >= 0:
            weighted_sum += effective_conf * len(token_clean)
            total_chars += len(token_clean)
            char_confs.extend([round(effective_conf, 2)] * len(token_clean))
        else:
            char_confs.extend([0.0] * len(token_clean))

    raw_joined = " ".join(words).strip()
    if not raw_joined:
        fallback = pytesseract.image_to_string(image, lang=lang, config=config).strip()
        raw_joined = fallback

    mean_conf = (weighted_sum / total_chars) if total_chars > 0 else 0.0
    return raw_joined, round(mean_conf, 2), word_confs, char_confs


def recognize_plate_text(
    plate_bgr: np.ndarray,
    aspect_ratio: Optional[float] = None,
    lang: str = "eng",
) -> PlateOCRResult:
    """
    Generate multiple preprocessing variants of a cropped license plate,
    test targeted Tesseract LSTM OCR configurations, score candidates,
    and return the strongest candidate alongside validation and uncertainty info.
    """
    cmd = configure_pytesseract()
    if cmd is None:
        return PlateOCRResult(
            status="failed",
            raw_text="",
            normalized_text="",
            confidence=0.0,
            word_confidences=[],
            char_confidences=[],
            best_variant=None,
            best_psm=None,
            engine_info="Tesseract OCR executable not found",
            validation=validate_indian_plate(""),
            error_message="Tesseract OCR executable was not found on the system.",
        )

    variants = generate_plate_ocr_variants(plate_bgr)
    if not variants:
        return PlateOCRResult(
            status="failed",
            raw_text="",
            normalized_text="",
            confidence=0.0,
            word_confidences=[],
            char_confidences=[],
            best_variant=None,
            best_psm=None,
            engine_info=f"Tesseract ({cmd})",
            validation=validate_indian_plate(""),
            error_message="Empty plate region provided to OCR.",
        )

    from backend.preprocessing.pipeline import (
        build_two_line_stitched_plate,
        extract_frame_cleaned_variants,
        has_two_line_valley,
    )

    h, w = plate_bgr.shape[:2]
    ar = aspect_ratio if aspect_ratio is not None else (w / max(1.0, float(h)))

    # Merge optional frame/footer-cleaned variants cleanly for bordered & embossed plates
    extra_cleaned = extract_frame_cleaned_variants(plate_bgr)
    variants.update(extra_cleaned)

    otsu_v = variants.get("otsu_threshold")
    valley_split = has_two_line_valley(otsu_v) if otsu_v is not None else False
    # True two-line layout ONLY when aspect is genuinely compact (< 1.75) or clear tall two-row valley (< 2.05)
    is_strict_two_line = ar < 1.75 or (ar < 2.05 and valley_split)
    try_both_layouts = (1.70 <= ar <= 2.25) and not is_strict_two_line

    if is_strict_two_line:
        for base_k, stitch_k in (
            ("otsu_threshold", "two_line_stitched_otsu"),
            ("bilateral_filtered", "two_line_stitched_bilateral"),
        ):
            if base_k in variants:
                variants[stitch_k] = build_two_line_stitched_plate(variants[base_k])

        run_plan = [
            ("clahe_enhanced", 6, False),
            ("otsu_threshold", 6, False),
            ("two_line_stitched_otsu", 7, False),
            ("adaptive_threshold", 6, False),
            ("two_line_stitched_bilateral", 13, False),
            ("otsu_threshold", 11, False),
            ("otsu_threshold", 6, True),
        ]
    else:
        run_plan = []
        if "frame_cleaned_grayscale" in variants:
            run_plan.extend([
                ("frame_cleaned_grayscale", 7, False),
                ("frame_cleaned_binary", 7, False),
            ])
        run_plan.extend([
            ("clahe_enhanced", 7, False),
            ("otsu_threshold", 7, False),
            ("bilateral_filtered", 7, False),
            ("adaptive_threshold", 7, False),
            ("lightly_sharpened", 8, False),
            ("frame_cleaned_grayscale" if "frame_cleaned_grayscale" in variants else "morphologically_cleaned", 13, False),
            ("otsu_threshold", 7, True),
        ])
        if try_both_layouts:
            run_plan.append(("otsu_threshold", 6, False))

    raw_candidates: List[Tuple[OCRVariantCandidate, List[float]]] = []
    errors: List[str] = []

    def _register_candidate(variant_label: str, psm: int, use_wl: bool, raw_s: str, conf: float, word_confs: List[Dict], char_confs: List[float]) -> bool:
        norm_txt = normalize_plate_text(raw_s)
        if not norm_txt or len(norm_txt) < 2:
            return False

        val = validate_indian_plate(norm_txt, char_confidences=char_confs, overall_confidence=conf)
        effective_conf_score = conf if (not use_wl or conf > 0) else 42.0
        score = effective_conf_score

        # Length & character plausibility heuristics
        if 8 <= len(norm_txt) <= 10:
            score += 18.0
        elif len(norm_txt) in (6, 7, 11):
            score += 6.0
        elif len(norm_txt) < 5 or len(norm_txt) > 12:
            score -= 26.0
        if len(set(norm_txt)) <= 2:
            score -= 15.0

        # Penalize noisy multiline/symbol clutter relative to normalized alphanumeric core
        raw_non_ws = len("".join(raw_s.split()))
        if raw_non_ws > len(norm_txt) + 5:
            score -= 10.0

        if val.is_format_match:
            score += 26.0
        elif len(norm_txt) >= 2 and norm_txt[:2] in INDIAN_STATE_CODES:
            score += 10.0

        cand = OCRVariantCandidate(
            variant_name=f"{variant_label}{'_wl' if use_wl else ''}",
            psm=psm,
            raw_text=raw_s,
            normalized_text=norm_txt,
            confidence=conf,
            word_confidences=word_confs,
            composite_score=round(score, 2),
            is_indian_format_match=val.is_format_match,
        )
        raw_candidates.append((cand, char_confs))
        return not use_wl and conf >= 78.0 and val.is_format_match

    for variant_name, psm, use_wl in run_plan:
        img = variants.get(variant_name)
        if img is None:
            continue
        try:
            raw_txt, conf, word_confs, char_confs = _run_tesseract_single(
                img, psm=psm, oem=1, lang=lang, use_whitelist=use_wl
            )
        except TesseractError as exc:
            errors.append(str(exc))
            continue

        strong = _register_candidate(variant_name, psm, use_wl, raw_txt, conf, word_confs, char_confs)
        # If single-line crop returned multiline text (e.g. small dealer branding below plate), evaluate primary lines independently
        if not is_strict_two_line and "\n" in raw_txt:
            for li, line in enumerate(l.strip() for l in raw_txt.splitlines() if l.strip()):
                if len(normalize_plate_text(line)) >= 5:
                    _register_candidate(f"{variant_name}_L{li + 1}", psm, use_wl, line, conf, word_confs, char_confs)

        # Early exit after >= 2 independent variant passes agree on high-confidence Indian format match
        if strong and len(raw_candidates) >= 2:
            last_norm = raw_candidates[-1][0].normalized_text
            if sum(1 for c, _ in raw_candidates[:-1] if c.normalized_text == last_norm) >= 1:
                break

    # Safety fallback on original_grayscale if primary runs produced zero candidates or no Indian format match
    if not raw_candidates or not any(c.is_indian_format_match for c, _ in raw_candidates):
        orig_img = variants.get("original_grayscale")
        if orig_img is not None:
            try:
                raw_txt, conf, word_confs, char_confs = _run_tesseract_single(orig_img, psm=7, oem=1, lang=lang, use_whitelist=False)
                _register_candidate("original_grayscale", 7, False, raw_txt, conf, word_confs, char_confs)
            except TesseractError:
                pass

    if not raw_candidates:
        # Remove helper stitch keys before returning the 7 canonical visualization variants
        display_variants = {k: v for k, v in variants.items() if not k.startswith("two_line_stitched_")}
        return PlateOCRResult(
            status="failed",
            raw_text="",
            normalized_text="",
            confidence=0.0,
            word_confidences=[],
            char_confidences=[],
            best_variant=None,
            best_psm=None,
            engine_info="Tesseract 5 LSTM (--oem 1)",
            processed_variants=display_variants,
            validation=validate_indian_plate(""),
            error_message=errors[0] if errors else "Plate detected — OCR failed to extract readable characters. Manual review required.",
        )

    # Consensus bonus across preprocessing variants & PSMs
    counts: Dict[str, int] = {}
    for cand, _ in raw_candidates:
        counts[cand.normalized_text] = counts.get(cand.normalized_text, 0) + 1
    for cand, _ in raw_candidates:
        agreements = counts.get(cand.normalized_text, 1) - 1
        cand.composite_score = round(cand.composite_score + agreements * 7.5, 2)

    raw_candidates.sort(key=lambda pair: (pair[0].composite_score, pair[0].confidence), reverse=True)
    best_cand, best_char_confs = raw_candidates[0]

    seen_texts = set()
    unique_candidates: List[OCRVariantCandidate] = []
    for cand, _ in raw_candidates:
        if cand.normalized_text not in seen_texts:
            seen_texts.add(cand.normalized_text)
            unique_candidates.append(cand)

    final_validation = validate_indian_plate(
        best_cand.normalized_text,
        char_confidences=best_char_confs,
        overall_confidence=best_cand.confidence,
    )

    is_very_small_source = h < 18 and w < 38
    uncertainty_msg: Optional[str] = None
    if len(best_cand.normalized_text) < 4 or best_cand.confidence < 30.0:
        status = "uncertain" if best_cand.normalized_text else "failed"
        uncertainty_msg = (
            "Plate detected — OCR uncertain. Please review the extracted characters."
            if best_cand.normalized_text
            else "Plate detected — OCR failed to extract readable characters."
        )
    elif is_very_small_source or len(best_cand.normalized_text) < 6 or final_validation.manual_review_required or best_cand.confidence < 65.0:
        status = "uncertain"
        uncertainty_msg = "Plate detected — OCR uncertain. Please review the extracted characters."
    else:
        status = "success"

    display_variants = {k: v for k, v in variants.items() if not k.startswith("two_line_stitched_")}
    return PlateOCRResult(
        status=status,
        raw_text=best_cand.raw_text,
        normalized_text=best_cand.normalized_text,
        confidence=best_cand.confidence,
        word_confidences=best_cand.word_confidences,
        char_confidences=best_char_confs,
        best_variant=best_cand.variant_name,
        best_psm=best_cand.psm,
        engine_info="Tesseract 5 LSTM (--oem 1 · raw word confidence, uncalibrated)",
        candidates=unique_candidates[:5],
        validation=final_validation,
        processed_variants=display_variants,
        error_message=uncertainty_msg,
    )

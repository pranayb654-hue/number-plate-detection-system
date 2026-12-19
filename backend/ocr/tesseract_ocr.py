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

    h, w = plate_bgr.shape[:2]
    ar = aspect_ratio if aspect_ratio is not None else (w / max(1.0, float(h)))
    is_two_line = ar < 2.25

    if is_two_line:
        run_plan = [
            ("clahe_sharpened", 6, False),
            ("otsu_binary", 6, False),
            ("adaptive_binary", 6, False),
            ("otsu_binary", 11, True),
            ("grayscale_upscaled", 6, False),
        ]
    else:
        run_plan = [
            ("clahe_sharpened", 7, False),
            ("otsu_binary", 7, False),
            ("adaptive_binary", 7, False),
            ("grayscale_upscaled", 7, False),
            ("morph_cleaned", 7, False),
            ("otsu_binary", 7, True),
        ]

    raw_candidates: List[Tuple[OCRVariantCandidate, List[float]]] = []
    errors: List[str] = []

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

        norm_txt = normalize_plate_text(raw_txt)
        if not norm_txt or len(norm_txt) < 2:
            continue

        val = validate_indian_plate(norm_txt, char_confidences=char_confs, overall_confidence=conf)
        # Composite candidate ranking score
        # Note: non-whitelisted runs preserve real LSTM confidences; whitelisted runs may report 0.0
        effective_conf_score = conf if (not use_wl or conf > 0) else 45.0
        score = effective_conf_score
        if 8 <= len(norm_txt) <= 10:
            score += 18.0
        elif len(norm_txt) in (6, 7, 11):
            score += 7.0
        elif len(norm_txt) < 5 or len(norm_txt) > 12:
            score -= 25.0

        if val.is_format_match:
            score += 24.0
        elif len(norm_txt) >= 2 and norm_txt[:2] in INDIAN_STATE_CODES:
            score += 9.0

        cand = OCRVariantCandidate(
            variant_name=f"{variant_name}{'_wl' if use_wl else ''}",
            psm=psm,
            raw_text=raw_txt,
            normalized_text=norm_txt,
            confidence=conf,
            word_confidences=word_confs,
            composite_score=round(score, 2),
            is_indian_format_match=val.is_format_match,
        )
        raw_candidates.append((cand, char_confs))
        # Early exit when we already have high real confidence + valid Indian format agreement
        if not use_wl and conf >= 84.0 and val.is_format_match and len(raw_candidates) >= 2:
            if any(c.normalized_text == norm_txt for c, _ in raw_candidates[:-1]):
                break

    if not raw_candidates:
        return PlateOCRResult(
            status="failed",
            raw_text="",
            normalized_text="",
            confidence=0.0,
            word_confidences=[],
            char_confidences=[],
            best_variant=None,
            best_psm=None,
            engine_info="Tesseract LSTM (--oem 1)",
            processed_variants=variants,
            validation=validate_indian_plate(""),
            error_message=errors[0] if errors else "Tesseract could not recognize readable characters on the detected plate.",
        )

    # Add consensus bonus for variants agreeing on the same normalized text
    counts: Dict[str, int] = {}
    for cand, _ in raw_candidates:
        counts[cand.normalized_text] = counts.get(cand.normalized_text, 0) + 1
    for cand, _ in raw_candidates:
        agreements = counts.get(cand.normalized_text, 1) - 1
        cand.composite_score = round(cand.composite_score + agreements * 6.0, 2)

    raw_candidates.sort(key=lambda pair: (pair[0].composite_score, pair[0].confidence), reverse=True)
    best_cand, best_char_confs = raw_candidates[0]

    # Deduplicate alternative candidate strings for display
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

    if len(best_cand.normalized_text) < 4 or best_cand.confidence < 35.0:
        status = "uncertain" if best_cand.normalized_text else "failed"
    elif final_validation.manual_review_required or best_cand.confidence < 65.0:
        status = "uncertain"
    else:
        status = "success"

    return PlateOCRResult(
        status=status,
        raw_text=best_cand.raw_text,
        normalized_text=best_cand.normalized_text,
        confidence=best_cand.confidence,
        word_confidences=best_cand.word_confidences,
        char_confidences=best_char_confs,
        best_variant=best_cand.variant_name,
        best_psm=best_cand.psm,
        engine_info="Tesseract LSTM (--oem 1)",
        candidates=unique_candidates[:5],
        validation=final_validation,
        processed_variants=variants,
    )

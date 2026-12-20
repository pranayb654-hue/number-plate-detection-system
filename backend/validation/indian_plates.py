from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# Official Indian State & UT RTO 2-letter prefixes (including legacy OR/UA alongside OD/UK/TS/TG)
INDIAN_STATE_CODES: Dict[str, str] = {
    "AN": "Andaman and Nicobar Islands",
    "AP": "Andhra Pradesh",
    "AR": "Arunachal Pradesh",
    "AS": "Assam",
    "BR": "Bihar",
    "CG": "Chhattisgarh",
    "CH": "Chandigarh",
    "DD": "Dadra & Nagar Haveli and Daman & Diu",
    "DL": "Delhi",
    "DN": "Dadra & Nagar Haveli (Legacy)",
    "GA": "Goa",
    "GJ": "Gujarat",
    "HP": "Himachal Pradesh",
    "HR": "Haryana",
    "JH": "Jharkhand",
    "JK": "Jammu and Kashmir",
    "KA": "Karnataka",
    "KL": "Kerala",
    "LA": "Ladakh",
    "LD": "Lakshadweep",
    "MH": "Maharashtra",
    "ML": "Meghalaya",
    "MN": "Manipur",
    "MP": "Madhya Pradesh",
    "MZ": "Mizoram",
    "NL": "Nagaland",
    "OD": "Odisha",
    "OR": "Odisha (Legacy)",
    "PB": "Punjab",
    "PY": "Puducherry",
    "RJ": "Rajasthan",
    "SK": "Sikkim",
    "TG": "Telangana",
    "TN": "Tamil Nadu",
    "TR": "Tripura",
    "TS": "Telangana (Legacy)",
    "UA": "Uttarakhand (Legacy)",
    "UK": "Uttarakhand",
    "UP": "Uttar Pradesh",
    "WB": "West Bengal",
}

# Commonly confused OCR pairs (bidirectional)
CONFUSABLE_TO_DIGIT: Dict[str, str] = {
    "O": "0",
    "Q": "0",
    "D": "0",
    "I": "1",
    "L": "1",
    "Z": "2",
    "S": "5",
    "G": "6",
    "B": "8",
}

CONFUSABLE_TO_LETTER: Dict[str, str] = {
    "0": "O",
    "1": "I",
    "2": "Z",
    "5": "S",
    "6": "G",
    "8": "B",
}

# Pattern definitions
# 1. Standard State/UT Registration: SS DD(1-2 digits) L(0-3 letters) DDDD(1-4 digits, typically 4)
STANDARD_STATE_RE = re.compile(r"^([A-Z]{2})(\d{1,2})([A-Z]{1,3})(\d{1,4})$")
# 2. Bharat Series (BH): YY BH DDDD LL (e.g., 22BH1234AA)
BH_SERIES_RE = re.compile(r"^(\d{2})(BH)(\d{4})([A-Z]{1,2})$")
# 3. Legacy/No-series format: SS DD DDDD
LEGACY_STATE_RE = re.compile(r"^([A-Z]{2})(\d{1,2})(\d{4})$")
# 4. Diplomatic / Consular / UN plates (e.g., 123CD456, 45CC123, 10UN234)
DIPLOMATIC_RE = re.compile(r"^(\d{1,3})(CD|CC|UN)(\d{1,4})$")
# 5. Temporary Registration (e.g., TR / TEMP formats like MH01TR1234 or T0123MH1234A)
TEMP_SERIES_RE = re.compile(r"^(T\d{4}[A-Z]{2}\d{4}[A-Z]{1,2}|[A-Z]{2}\d{2}TR\d{3,4})$")


@dataclass
class UncertainCharacter:
    index: int
    observed: str
    expected_type: str  # "letter" | "digit" | "alphanumeric"
    suggested_alternatives: List[str]
    reason: str


@dataclass
class PlateValidationResult:
    cleaned_text: str
    is_format_match: bool
    matched_format: Optional[str]  # "standard_state" | "bh_series" | "legacy_state" | "diplomatic" | "temporary" | None
    state_code: Optional[str]
    state_name: Optional[str]
    is_known_state_code: bool
    formatted_display: Optional[str]
    uncertain_characters: List[UncertainCharacter] = field(default_factory=list)
    alternative_candidates: List[str] = field(default_factory=list)
    manual_review_required: bool = False
    warnings: List[str] = field(default_factory=list)
    disclaimer: str = (
        "Pattern matching checks adherence to documented Indian registration layouts only. "
        "It does NOT verify official RTO registration, ownership, or roadworthiness."
    )


def normalize_plate_text(text: str) -> str:
    """Strip whitespace/punctuation and uppercase to ASCII alphanumeric characters."""
    if not text:
        return ""
    cleaned = re.sub(r"[^A-Za-z0-9]", "", text.upper())
    # Strip leading 'IND' hologram artifact if Tesseract picks up the blue IND badge
    if cleaned.startswith("IND") and len(cleaned) >= 11:
        candidate = cleaned[3:]
        if (
            STANDARD_STATE_RE.match(candidate)
            or BH_SERIES_RE.match(candidate)
            or LEGACY_STATE_RE.match(candidate)
        ):
            cleaned = candidate
    return cleaned


def _format_standard(match: re.Match[str]) -> str:
    state, rto, series, number = match.groups()
    return f"{state} {rto.zfill(2) if len(rto) == 1 and state != 'DL' else rto} {series} {number}"


def _format_bh(match: re.Match[str]) -> str:
    year, bh, number, series = match.groups()
    return f"{year} {bh} {number} {series}"


def _analyze_position_confusions(
    text: str, char_confidences: Optional[List[float]] = None
) -> Tuple[List[UncertainCharacter], List[str]]:
    """
    Identify characters that commonly confuse OCR engines (O/0, I/1, S/5, B/8, Z/2)
    or violate expected positional character classes without silently mutating raw OCR output.
    """
    uncertain: List[UncertainCharacter] = []
    alt_variants: List[str] = []

    if not text:
        return uncertain, alt_variants

    # Check if text looks roughly like BH series (length 9-10 with BH near index 2..4)
    looks_bh = len(text) >= 9 and "BH" in text[1:5]

    # Expected positional template for standard Indian plate (most common 9-10 char structure)
    # Pos 0-1: State letters, Pos 2-3: RTO digits (or 1 digit for DL), Last 4: digits, Middle: letters
    if not looks_bh and 7 <= len(text) <= 11:
        chars = list(text)
        # Check prefix 0..1 expected letters
        for idx in range(min(2, len(chars))):
            ch = chars[idx]
            if ch in CONFUSABLE_TO_LETTER:
                alt = CONFUSABLE_TO_LETTER[ch]
                uncertain.append(
                    UncertainCharacter(
                        index=idx,
                        observed=ch,
                        expected_type="letter",
                        suggested_alternatives=[alt],
                        reason=f"Position {idx + 1} expects a state-code letter; '{ch}' is commonly confused with '{alt}'.",
                    )
                )

        # Check RTO digits at index 2..3 (index 2 is almost always digit; index 3 may be digit or letter for DL single-digit)
        if len(chars) >= 4:
            if chars[2] in CONFUSABLE_TO_DIGIT:
                alt = CONFUSABLE_TO_DIGIT[chars[2]]
                uncertain.append(
                    UncertainCharacter(
                        index=2,
                        observed=chars[2],
                        expected_type="digit",
                        suggested_alternatives=[alt],
                        reason=f"Position 3 expects an RTO district digit; '{chars[2]}' is commonly confused with '{alt}'.",
                    )
                )
            if chars[3] in CONFUSABLE_TO_DIGIT and len(chars) >= 9:
                alt = CONFUSABLE_TO_DIGIT[chars[3]]
                uncertain.append(
                    UncertainCharacter(
                        index=3,
                        observed=chars[3],
                        expected_type="digit",
                        suggested_alternatives=[alt],
                        reason=f"Position 4 expects an RTO district digit in 10-character plates; '{chars[3]}' is commonly confused with '{alt}'.",
                    )
                )

        # Last 4 positions are registration digits
        tail_start = max(4, len(chars) - 4)
        for idx in range(tail_start, len(chars)):
            ch = chars[idx]
            if ch in CONFUSABLE_TO_DIGIT:
                alt = CONFUSABLE_TO_DIGIT[ch]
                uncertain.append(
                    UncertainCharacter(
                        index=idx,
                        observed=ch,
                        expected_type="digit",
                        suggested_alternatives=[alt],
                        reason=f"Trailing registration number expects a digit at position {idx + 1}; '{ch}' is commonly confused with '{alt}'.",
                    )
                )

        # Middle series letters (between index 4 and tail_start)
        for idx in range(4, tail_start):
            ch = chars[idx]
            if ch in CONFUSABLE_TO_LETTER:
                alt = CONFUSABLE_TO_LETTER[ch]
                uncertain.append(
                    UncertainCharacter(
                        index=idx,
                        observed=ch,
                        expected_type="letter",
                        suggested_alternatives=[alt],
                        reason=f"Series code at position {idx + 1} expects a letter; '{ch}' is commonly confused with '{alt}'.",
                    )
                )

    elif looks_bh and 9 <= len(text) <= 10:
        chars = list(text)
        for idx in (0, 1, 4, 5, 6, 7):
            if idx < len(chars) and chars[idx] in CONFUSABLE_TO_DIGIT:
                alt = CONFUSABLE_TO_DIGIT[chars[idx]]
                uncertain.append(
                    UncertainCharacter(
                        index=idx,
                        observed=chars[idx],
                        expected_type="digit",
                        suggested_alternatives=[alt],
                        reason=f"BH-series position {idx + 1} expects a digit; '{chars[idx]}' may be '{alt}'.",
                    )
                )
        for idx in range(8, len(chars)):
            if chars[idx] in CONFUSABLE_TO_LETTER:
                alt = CONFUSABLE_TO_LETTER[chars[idx]]
                uncertain.append(
                    UncertainCharacter(
                        index=idx,
                        observed=chars[idx],
                        expected_type="letter",
                        suggested_alternatives=[alt],
                        reason=f"BH-series suffix at position {idx + 1} expects a letter; '{chars[idx]}' may be '{alt}'.",
                    )
                )

    # Also flag any character that has low OCR confidence OR belongs to high-confusion pairs (O/0, I/1, S/5, B/8, Z/2)
    existing_indices = {u.index for u in uncertain}
    high_risk_pairs = {
        "O": "0",
        "0": "O",
        "I": "1",
        "1": "I",
        "S": "5",
        "5": "S",
        "B": "8",
        "8": "B",
        "Z": "2",
        "2": "Z",
    }
    for idx, ch in enumerate(text):
        low_conf = (
            char_confidences is not None
            and idx < len(char_confidences)
            and char_confidences[idx] < 72.0
        )
        if idx not in existing_indices and low_conf and ch in high_risk_pairs:
            alt = high_risk_pairs[ch]
            uncertain.append(
                UncertainCharacter(
                    index=idx,
                    observed=ch,
                    expected_type="alphanumeric",
                    suggested_alternatives=[alt],
                    reason=f"Low OCR confidence ({char_confidences[idx]:.0f}%) on confusable character '{ch}' (could be '{alt}').",
                )
            )

    # Build concrete candidate strings if positional confusions suggest a cleaner Indian plate
    if uncertain:
        repaired = list(text)
        changed = False
        for u in uncertain:
            if u.expected_type in ("letter", "digit") and u.suggested_alternatives:
                repaired[u.index] = u.suggested_alternatives[0]
                changed = True
        if changed:
            candidate = "".join(repaired)
            if candidate != text:
                alt_variants.append(candidate)

    uncertain.sort(key=lambda u: u.index)
    return uncertain, alt_variants


def validate_indian_plate(
    raw_text: str,
    char_confidences: Optional[List[float]] = None,
    overall_confidence: Optional[float] = None,
) -> PlateValidationResult:
    """
    Validate normalized OCR text against documented Indian vehicle registration formats.
    Does not silently replace ambiguous characters; instead returns warnings and candidate alternatives.
    """
    cleaned = normalize_plate_text(raw_text)
    warnings: List[str] = []

    if not cleaned:
        return PlateValidationResult(
            cleaned_text="",
            is_format_match=False,
            matched_format=None,
            state_code=None,
            state_name=None,
            is_known_state_code=False,
            formatted_display=None,
            manual_review_required=True,
            warnings=["No alphanumeric registration text extracted."],
        )

    matched_format: Optional[str] = None
    state_code: Optional[str] = None
    state_name: Optional[str] = None
    is_known_state = False
    formatted_display: Optional[str] = None

    bh_match = BH_SERIES_RE.match(cleaned)
    std_match = STANDARD_STATE_RE.match(cleaned)
    leg_match = LEGACY_STATE_RE.match(cleaned)
    dip_match = DIPLOMATIC_RE.match(cleaned)
    tmp_match = TEMP_SERIES_RE.match(cleaned)

    if bh_match:
        matched_format = "bh_series"
        formatted_display = _format_bh(bh_match)
        year = int(bh_match.group(1))
        if year < 21 or year > 35:
            warnings.append(f"BH series registration year prefix '{year:02d}' is outside typical 21-35 range.")
    elif std_match:
        matched_format = "standard_state"
        state_code = std_match.group(1)
        state_name = INDIAN_STATE_CODES.get(state_code)
        is_known_state = state_code in INDIAN_STATE_CODES
        formatted_display = _format_standard(std_match)
        if not is_known_state:
            warnings.append(f"Prefix '{state_code}' does not match standard Indian State/UT RTO codes.")
    elif leg_match:
        matched_format = "legacy_state"
        state_code = leg_match.group(1)
        state_name = INDIAN_STATE_CODES.get(state_code)
        is_known_state = state_code in INDIAN_STATE_CODES
        formatted_display = f"{leg_match.group(1)} {leg_match.group(2)} {leg_match.group(3)}"
        if not is_known_state:
            warnings.append(f"Prefix '{state_code}' does not match standard Indian State/UT RTO codes.")
    elif dip_match:
        matched_format = "diplomatic"
        formatted_display = f"{dip_match.group(1)} {dip_match.group(2)} {dip_match.group(3)}"
    elif tmp_match:
        matched_format = "temporary"
        formatted_display = cleaned
    else:
        warnings.append(
            "Text does not strictly match standard Indian state (SS DD LL DDDD) or BH (YY BH DDDD LL) formats."
        )
        if len(cleaned) >= 2 and cleaned[:2] in INDIAN_STATE_CODES:
            state_code = cleaned[:2]
            state_name = INDIAN_STATE_CODES[state_code]
            is_known_state = True

    uncertain, alt_candidates = _analyze_position_confusions(cleaned, char_confidences)

    # Filter out alternatives that have the exact same text or add them for user review
    for cand in list(alt_candidates):
        if STANDARD_STATE_RE.match(cand) and cand[:2] in INDIAN_STATE_CODES:
            warnings.append(
                f"Positional correction candidate '{cand}' matches Indian state format ({INDIAN_STATE_CODES[cand[:2]]}); verify manually."
            )
        elif BH_SERIES_RE.match(cand):
            warnings.append(
                f"Positional correction candidate '{cand}' matches Bharat (BH) series format; verify manually."
            )

    if overall_confidence is not None and overall_confidence < 65.0:
        warnings.append(f"Overall OCR confidence is modest ({overall_confidence:.1f}%). Please verify characters.")

    if len(cleaned) < 6 or len(cleaned) > 12:
        warnings.append(f"Extracted length ({len(cleaned)} chars) is unusual for Indian vehicle plates (typically 8–10 chars).")

    is_format_match = matched_format is not None and (
        matched_format in ("bh_series", "diplomatic", "temporary") or is_known_state
    )
    manual_review_required = (
        not is_format_match
        or len(cleaned) < 6
        or len(uncertain) > 0
        or (overall_confidence is not None and overall_confidence < 70.0)
    )

    return PlateValidationResult(
        cleaned_text=cleaned,
        is_format_match=is_format_match,
        matched_format=matched_format,
        state_code=state_code,
        state_name=state_name,
        is_known_state_code=is_known_state,
        formatted_display=formatted_display,
        uncertain_characters=uncertain,
        alternative_candidates=alt_candidates,
        manual_review_required=manual_review_required,
        warnings=warnings,
    )

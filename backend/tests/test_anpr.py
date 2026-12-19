from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont

from backend.main import app
from backend.ocr.tesseract_ocr import recognize_plate_text
from backend.preprocessing.pipeline import (
    InvalidImageError,
    load_image_from_bytes,
    preprocess_vehicle_image,
)
from backend.validation.indian_plates import normalize_plate_text, validate_indian_plate


client = TestClient(app)


def _make_plate_vehicle_bytes(
    plates: list[str],
    fmt: str = "JPEG",
    exif_rotate: bool = False,
) -> bytes:
    w, h = 900, 600
    img = Image.new("RGB", (w, h), (132, 144, 158))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 310, w, h], fill=(74, 78, 84))
    draw.rounded_rectangle([110, 140, 790, 490], radius=28, fill=(58, 72, 94), outline=(25, 28, 34), width=3)

    try:
        font = ImageFont.truetype(r"C:\Windows\Fonts\arialbd.ttf", 38)
    except Exception:
        font = ImageFont.load_default()

    centers = [(450, 420)] if len(plates) == 1 else [(265, 420), (635, 420)]
    for text, (cx, cy) in zip(plates, centers):
        pw, ph = 290, 70
        x1, y1 = cx - pw // 2, cy - ph // 2
        draw.rectangle([x1, y1, x1 + pw, y1 + ph], fill=(244, 246, 248), outline=(28, 32, 38), width=3)
        draw.rectangle([x1 + 4, y1 + 4, x1 + 26, y1 + ph - 5], fill=(24, 72, 168))
        draw.text((x1 + 38, y1 + 14), text, fill=(16, 18, 22), font=font)

    buf = io.BytesIO()
    if exif_rotate:
        img = img.rotate(90, expand=True)
        exif = img.getexif()
        exif[274] = 6  # Rotate 90 CW on display
        img.save(buf, format="JPEG", exif=exif, quality=92)
    else:
        img.save(buf, format=fmt, quality=92)
    return buf.getvalue()


def _make_blank_landscape_bytes() -> bytes:
    img = Image.new("RGB", (800, 500), (140, 175, 210))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 280, 800, 500], fill=(75, 110, 72))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def test_health_and_info_endpoints():
    health = client.get("/health")
    assert health.status_code == 200
    hdata = health.json()
    assert hdata["api"] == "online"
    assert hdata["tesseract_available"] is True
    assert hdata["store_uploads"] is False
    assert hdata["log_plate_text"] is False

    info = client.get("/api/info")
    assert info.status_code == 200
    idata = info.json()
    assert idata["default_detector"] == "opencv_contour"
    assert "JPG" in idata["supported_formats"]


def test_preprocessing_and_exif_correction():
    rotated_bytes = _make_plate_vehicle_bytes(["MH12DE1433"], exif_rotate=True)
    bgr, exif_transposed, fmt = load_image_from_bytes(rotated_bytes)
    assert exif_transposed is True
    assert fmt == "JPEG"
    assert bgr.shape[1] > bgr.shape[0]  # Restored landscape orientation

    pre = preprocess_vehicle_image(bgr, exif_transposed=exif_transposed)
    assert pre.grayscale.ndim == 2
    assert pre.edges_canny.ndim == 2
    assert pre.otsu_threshold.ndim == 2
    assert pre.adaptive_threshold.ndim == 2
    assert len(pre.quality.adaptive_decisions) >= 2


def test_indian_plate_validation_formats_and_confusions():
    std = validate_indian_plate("MH 12 DE 1433")
    assert std.is_format_match is True
    assert std.matched_format == "standard_state"
    assert std.state_code == "MH"
    assert std.state_name == "Maharashtra"

    bh = validate_indian_plate("22BH4512AB")
    assert bh.is_format_match is True
    assert bh.matched_format == "bh_series"

    # Confused O/0 and I/1 must NOT be silently overwritten; must flag uncertain chars
    confused = validate_indian_plate("MH0IDE1433")
    assert confused.cleaned_text == "MH0IDE1433"
    assert len(confused.uncertain_characters) >= 1
    assert confused.manual_review_required is True
    assert "MH01DE1433" in confused.alternative_candidates


def test_detect_single_plate_and_ocr_recognition():
    payload = _make_plate_vehicle_bytes(["KA05MJ4821"], fmt="PNG")
    res = client.post("/api/detect", files={"file": ("car_ka.png", payload, "image/png")})
    assert res.status_code == 200
    data = res.json()
    assert data["num_plates_detected"] >= 1
    assert data["detection_status"] in ("detected", "detected_ocr_uncertain")
    plate = data["plates"][0]
    assert len(plate["bbox"]) == 4
    assert "KA" in plate["normalized_ocr_output"]
    assert "4821" in plate["normalized_ocr_output"]
    assert plate["cropped_plate_image"].startswith("data:image/png;base64,")
    assert data["annotated_image"].startswith("data:image/jpeg;base64,")


def test_detect_multiple_plates():
    payload = _make_plate_vehicle_bytes(["MH12DE1433", "DL1PA9021"], fmt="JPEG")
    res = client.post("/api/detect", files={"file": ("two_cars.jpg", payload, "image/jpeg")})
    assert res.status_code == 200
    data = res.json()
    assert data["num_plates_detected"] >= 2
    texts = " ".join(p["normalized_ocr_output"] for p in data["plates"])
    assert "MH" in texts or "1433" in texts
    assert "DL" in texts or "9021" in texts


def test_no_plate_image_returns_honest_empty_detection():
    payload = _make_blank_landscape_bytes()
    res = client.post("/api/detect", files={"file": ("sky.jpg", payload, "image/jpeg")})
    assert res.status_code == 200
    data = res.json()
    assert data["num_plates_detected"] == 0
    assert data["detection_status"] == "no_plate_detected"
    assert data["plates"] == []


def test_preprocess_and_direct_ocr_endpoints():
    payload = _make_plate_vehicle_bytes(["GJ01DY6855"], fmt="WEBP")
    pre_res = client.post("/api/preprocess", files={"file": ("plate.webp", payload, "image/webp")})
    assert pre_res.status_code == 200
    pdata = pre_res.json()
    assert pdata["previews"]["edge_detected_image"].startswith("data:image/png;base64,")

    # Direct cropped plate OCR (clean digits/letters + verification of confusion flagging)
    crop_img = Image.new("RGB", (340, 84), (245, 245, 245))
    d = ImageDraw.Draw(crop_img)
    try:
        font = ImageFont.truetype(r"C:\Windows\Fonts\arialbd.ttf", 44)
    except Exception:
        font = ImageFont.load_default()
    d.text((22, 16), "MH12DE1433", fill=(15, 15, 15), font=font)
    buf = io.BytesIO()
    crop_img.save(buf, format="PNG")
    ocr_res = client.post("/api/ocr", files={"file": ("crop.png", buf.getvalue(), "image/png")})
    assert ocr_res.status_code == 200
    odata = ocr_res.json()
    assert odata["normalized_ocr_output"] == "MH12DE1433"
    assert odata["ocr_confidence"] > 50.0
    assert odata["validation"]["is_format_match"] is True

    # Also test Arial 0/O ambiguity: Tesseract reads TNO9CK7734 and validation flags index 2 without silent mutation
    ambig_img = Image.new("RGB", (340, 84), (245, 245, 245))
    da = ImageDraw.Draw(ambig_img)
    da.text((22, 16), "TN09CK7734", fill=(15, 15, 15), font=font)
    buf2 = io.BytesIO()
    ambig_img.save(buf2, format="PNG")
    ocr_res2 = client.post("/api/ocr", files={"file": ("ambig.png", buf2.getvalue(), "image/png")})
    assert ocr_res2.status_code == 200
    odata2 = ocr_res2.json()
    assert odata2["normalized_ocr_output"] in ("TN09CK7734", "TNO9CK7734")
    if odata2["normalized_ocr_output"] == "TNO9CK7734":
        assert "TN09CK7734" in odata2["validation"]["alternative_candidates"]
        assert odata2["validation"]["manual_review_required"] is True


def test_batch_processing_and_session_stats():
    client.post("/api/session/reset")
    car = _make_plate_vehicle_bytes(["MH12DE1433"])
    blank = _make_blank_landscape_bytes()
    res = client.post(
        "/api/detect/batch",
        files=[
            ("files", ("car.jpg", car, "image/jpeg")),
            ("files", ("blank.jpg", blank, "image/jpeg")),
        ],
    )
    assert res.status_code == 200
    bdata = res.json()
    assert bdata["total_files"] == 2
    assert bdata["processed_files"] == 2
    assert bdata["items"][0]["num_plates_detected"] >= 1
    assert bdata["items"][1]["detection_status"] == "no_plate_detected"

    stats = client.get("/api/session/stats")
    assert stats.status_code == 200
    sdata = stats.json()
    assert sdata["images_processed"] >= 2


def test_invalid_uploads_rejected():
    # Unsupported extension
    bad_ext = client.post("/api/detect", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert bad_ext.status_code == 415

    # Corrupt image bytes with valid extension
    corrupt = client.post("/api/detect", files={"file": ("broken.jpg", b"not-an-image", "image/jpeg")})
    assert corrupt.status_code == 400

    # Empty file
    empty = client.post("/api/detect", files={"file": ("empty.jpg", b"", "image/jpeg")})
    assert empty.status_code == 400

    # Oversized (> 10MB)
    oversized = client.post("/api/detect", files={"file": ("huge.jpg", b"0" * (11 * 1024 * 1024), "image/jpeg")})
    assert oversized.status_code == 413

    # Missing file
    missing = client.post("/api/detect")
    assert missing.status_code == 422

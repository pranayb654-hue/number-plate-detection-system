# BharatANPR Architecture & Methodology

## System Pipeline

```text
User Upload (JPG/JPEG/PNG/WEBP)
  │
  ▼
FastAPI Validation & Pillow Decoding (EXIF Orientation Correction)
  │
  ▼
Image Quality Assessment (Brightness, Contrast, Laplacian Sharpness)
  │
  ▼
Primary Localization: Fine-Tuned YOLO11n (512px ONNX Runtime CPU)
  ├── Wide Landscape Tiling ([0..56%] & [44..100%] + 8px seam-clip guard)
  ├── Taillight & Uniform Chrome/Bodywork Suppression (plate_geometry.py)
  └── Secondary Comparison / Fallback: OpenCV Multi-Cue Contours
  │
  ▼
Controlled Padding Crop (Original Pixels Preserved) + Safe 4-Pt Perspective Warp
  │
  ▼
7 Canonical OCR Variants (+ Anti-Aliased Frame/Footer Cleaning)
  1. original_grayscale     5. adaptive_threshold
  2. clahe_enhanced         6. lightly_sharpened
  3. bilateral_filtered     7. morphologically_cleaned
  4. otsu_threshold         (+ frame_cleaned_grayscale / binary)
  │
  ▼
Tesseract 5 LSTM OCR (--oem 1, PSM 7/8/13 + 6/11 Two-Line Split) & Consensus Ranking
  │
  ▼
Indian Registration Validation & Uncertain Char Flagging (O/0, I/1, S/5, B/8, Z/2)
```

## Privacy & Security Safeguards

- Strict extension (`JPG`, `JPEG`, `PNG`, `WEBP`), magic-byte image decoding, and size validation (`<= 10 MB`).
- Zero permanent disk storage of uploaded images (`STORE_UPLOADS=false`); temporary files are never retained.
- Zero logging of extracted plate strings (`LOG_PLATE_TEXT=false`).
- Pattern matching checks documented Indian formats only; no RTO, owner, or surveillance database lookups.

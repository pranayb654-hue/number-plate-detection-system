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
Adaptive OpenCV Preprocessing (Resize, Bilateral/Gaussian, Conditional CLAHE)
  │
  ▼
Multi-Cue Contour Detection (Blackhat/Tophat + Sobel-X, Canny + approxPolyDP, Adaptive)
  │
  ▼
Candidate Scoring & IoU/Containment NMS + 4-Point Perspective Rectification
  │
  ▼
Plate Image Preprocessing (Upscale, Denoise, Unsharp, Core Polarity Otsu/Adaptive)
  │
  ▼
Tesseract 5 LSTM OCR (--oem 1, PSM 7/6/11/8) + Word/Char Confidence Extraction
  │
  ▼
Indian Registration Format Validation & Uncertainty Flagging (O/0, I/1, S/5, B/8, Z/2)
```

## Privacy & Security Safeguards

- Strict extension (`JPG`, `JPEG`, `PNG`, `WEBP`), magic-byte image decoding, and size validation (`<= 10 MB`).
- Zero permanent disk storage of uploaded images (`STORE_UPLOADS=false`).
- Zero logging of extracted plate strings (`LOG_PLATE_TEXT=false`).
- Pattern matching checks documented Indian formats only; no RTO, owner, or surveillance database lookups.
